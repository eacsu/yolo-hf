"""以一个 CUDA kernel 生成 channels-last 模型输入。"""

import torch
from torch import Tensor
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .image import Letterbox, letterbox_layout


@triton.jit(do_not_specialize=[
    "input_width", "input_height", "scaled_width", "scaled_height", "left", "top", "scale_x", "scale_y",
])
def _letterbox_kernel(
    rgb, output, input_width, input_height, scaled_width, scaled_height,
    left, top, scale_x, scale_y, SIZE: tl.constexpr, TILE: tl.constexpr,
):
    # 输出的物理布局为 HWC，每个 lane 处理一个颜色分量。
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channel = index % 3
    out_x = index // 3 % SIZE
    out_y = index // (3 * SIZE)
    x, y = out_x - left, out_y - top
    inside = (x >= 0) & (x < scaled_width) & (y >= 0) & (y < scaled_height) & (out_y < SIZE)

    # PyTorch align_corners=False 的半像素坐标及边缘复制。
    source_x = tl.maximum((x.to(tl.float32) + 0.5) * scale_x - 0.5, 0.0)
    source_y = tl.maximum((y.to(tl.float32) + 0.5) * scale_y - 0.5, 0.0)
    x0 = tl.minimum(source_x.to(tl.int32), input_width - 1)
    y0 = tl.minimum(source_y.to(tl.int32), input_height - 1)
    x1 = tl.minimum(x0 + 1, input_width - 1)
    y1 = tl.minimum(y0 + 1, input_height - 1)
    fraction_x, fraction_y = source_x - x0, source_y - y0

    upper_left = tl.load(rgb + (y0 * input_width + x0) * 3 + channel, inside, 0).to(tl.float32)
    upper_right = tl.load(rgb + (y0 * input_width + x1) * 3 + channel, inside, 0).to(tl.float32)
    lower_left = tl.load(rgb + (y1 * input_width + x0) * 3 + channel, inside, 0).to(tl.float32)
    lower_right = tl.load(rgb + (y1 * input_width + x1) * 3 + channel, inside, 0).to(tl.float32)

    upper = upper_left * (1.0 - fraction_x) + upper_right * fraction_x
    lower = lower_left * (1.0 - fraction_x) + lower_right * fraction_x
    pixel = libdevice.rint(upper * (1.0 - fraction_y) + lower * fraction_y)
    normalized = tl.div_rn(tl.where(inside, pixel, 114.0), 255.0)
    tl.store(output + index, normalized, out_y < SIZE)


def letterbox_cuda(
    rgb: Tensor, size: int, device: torch.device, dtype: torch.dtype,
) -> tuple[Tensor, Letterbox]:
    height, width, _ = rgb.shape
    (scaled_height, scaled_width), transform = letterbox_layout(width, height, size)
    with torch.cuda.device(device):
        pixels = rgb.contiguous().to(device, non_blocking=True)
        output = torch.empty((1, 3, size, size), device=device, dtype=dtype, memory_format=torch.channels_last)
        tile = 256
        _letterbox_kernel[(triton.cdiv(3 * size * size, tile),)](
            pixels, output, width, height, scaled_width, scaled_height,
            transform.left, transform.top, width / scaled_width, height / scaled_height,
            SIZE=size, TILE=tile, enable_fp_fusion=False,
        )
    return output, transform
