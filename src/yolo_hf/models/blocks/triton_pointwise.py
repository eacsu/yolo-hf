"""channels-last 1×1 卷积与 SiLU 的实验性 Triton 实现。"""

import torch
from torch import Tensor, nn
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl

from .convolution import ConvNormAct


@triton.jit
def _pointwise_silu(
    image, weight, bias, output,
    PIXELS: tl.constexpr, IN_CHANNELS: tl.constexpr, OUT_CHANNELS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """以矩阵分块执行逐点卷积，每个程序写出一块像素和输出通道。"""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    channels = tl.arange(0, BK)
    result = tl.full((BM, BN), 0, tl.float32)
    for step in range(tl.cdiv(IN_CHANNELS, BK)):
        k = step * BK + channels
        pixels = tl.load(image + rows[:, None] * IN_CHANNELS + k[None, :],
                         (rows[:, None] < PIXELS) & (k[None, :] < IN_CHANNELS), 0)
        filters = tl.load(weight + k[:, None] * OUT_CHANNELS + columns[None, :],
                          (k[:, None] < IN_CHANNELS) & (columns[None, :] < OUT_CHANNELS), 0)
        result = tl.dot(pixels, filters, result)
    offset = tl.load(bias + columns, columns < OUT_CHANNELS, 0).to(tl.float32)
    # 保留折叠后 Torch 路径中卷积输出的 FP16 舍入边界。
    rounded = (result + offset[None, :]).to(tl.float16).to(tl.float32)
    activated = rounded * tl.sigmoid(rounded)
    tl.store(output + rows[:, None] * OUT_CHANNELS + columns[None, :], activated,
             (rows[:, None] < PIXELS) & (columns[None, :] < OUT_CHANNELS))


@triton_op("yolo_hf::pointwise_silu", mutates_args={})
def pointwise_silu(image: Tensor, weight: Tensor, bias: Tensor, bm: int, bn: int, bk: int) -> Tensor:
    """用 FP16 channels-last 输入和 `[C_in, C_out]` 权重执行融合算子。"""
    batch, in_channels, height, width = image.shape
    out_channels = bias.numel()
    pixels = batch * height * width
    output = torch.empty((batch, out_channels, height, width), dtype=image.dtype,
                         device=image.device, memory_format=torch.channels_last)
    grid = (triton.cdiv(pixels, bm), triton.cdiv(out_channels, bn))
    wrap_triton(_pointwise_silu)[grid](
        image, weight, bias, output, pixels, in_channels, out_channels,
        bm, bn, bk, num_warps=4,
    )
    return output


class TritonPointwise(nn.Module):
    """支持紧凑 channels-last 布局的折叠卷积与 SiLU 实验模块。"""

    def __init__(self, block: ConvNormAct, tiles: tuple[int, int, int]) -> None:
        """接收折叠后的卷积块与像素、输出通道、规约维的分块大小。"""
        super().__init__()
        conv = block.conv
        if (
            conv.kernel_size != (1, 1) or conv.stride != (1, 1) or conv.padding != (0, 0) or conv.groups != 1
            or conv.bias is None or not isinstance(block.norm, nn.Identity) or not isinstance(block.activation, nn.SiLU)
        ):
            raise ValueError("Triton pointwise requires a folded 1x1 convolution with stride 1 and SiLU")
        self.fallback = block
        self.tiles = tiles
        # 1×1 卷积可视为逐像素矩阵乘法，预先整理权重布局以供多次前向复用。
        self.register_buffer("packed_weight", conv.weight.flatten(1).T.contiguous())

    def forward(self, image: Tensor) -> Tensor:
        """对 CUDA FP16 channels-last 张量使用融合 kernel，其余输入由原块计算。"""
        if not image.is_cuda or image.dtype != torch.float16 or not image.is_contiguous(memory_format=torch.channels_last):
            return self.fallback(image)
        return pointwise_silu(image, self.packed_weight, self.fallback.conv.bias, *self.tiles)
