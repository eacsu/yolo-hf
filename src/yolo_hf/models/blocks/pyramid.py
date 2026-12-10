"""空间金字塔池化与跨尺度特征融合。"""

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor, nn

from .convolution import ConvNormAct


class SpatialPyramidPooling(nn.Module):
    """用串联池化扩大空间感受野，并保留输入空间尺寸。"""

    def __init__(self, channels: int, *, shortcut: bool = False, activated_input: bool = True) -> None:
        """构建同尺寸池化，可分别选择输入投影激活与输出残差。"""
        super().__init__()
        self.reduce = ConvNormAct(channels, channels // 2, activation=activated_input)
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.merge = ConvNormAct(4 * (channels // 2), channels)
        self.shortcut = shortcut

    def forward(self, features: Tensor) -> Tensor:
        """将输入投影与三个池化尺度拼接，再恢复原通道数。"""
        reduced = self.reduce(features)
        pooled_once = self.pool(reduced)
        pooled_twice = self.pool(pooled_once)
        pooled_thrice = self.pool(pooled_twice)
        merged = self.merge(torch.cat((reduced, pooled_once, pooled_twice, pooled_thrice), dim=1))
        return features + merged if self.shortcut else merged


class PathAggregation(nn.Module):
    """先向高分辨率传递语义，再向低分辨率传递定位信息。"""

    def __init__(
        self, channels: tuple[int, int, int], small_channels: int,
        fusion: Callable[[int, int], nn.Module],
        final_fusion: Callable[[int, int], nn.Module],
        *, top_middle_fusion: Callable[[int, int], nn.Module] | None = None,
        bottom_middle_fusion: Callable[[int, int], nn.Module] | None = None,
        downsample_middle: Callable[[int, int], nn.Module] | None = None,
    ) -> None:
        """按 P3、P4、P5 的通道数构建双向融合路径。

        `small_channels` 是融合后 P3 的通道数。`fusion` 是默认融合构造器，
        P4 两个方向及末端 P5 可以使用不同的构造器。
        """
        super().__init__()
        high, middle, low = channels
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.top_middle = (top_middle_fusion or fusion)(low + middle, middle)
        self.top_high = fusion(middle + high, small_channels)
        self.down_high = ConvNormAct(small_channels, small_channels, 3, 2)
        self.bottom_middle = (bottom_middle_fusion or fusion)(small_channels + middle, middle)
        self.down_middle = (downsample_middle or partial(ConvNormAct, kernel=3, stride=2))(middle, middle)
        self.bottom_low = final_fusion(middle + low, low)

    def forward(self, pyramid: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """接收主干的 P3、P4、P5，按相同尺度顺序返回融合结果。"""
        p3, p4, p5 = pyramid
        top_p4 = self.top_middle(torch.cat((self.upsample(p5), p4), dim=1))
        out_p3 = self.top_high(torch.cat((self.upsample(top_p4), p3), dim=1))
        # 回传到 P4 时复用已聚合深层语义的特征，再继续融合到 P5。
        out_p4 = self.bottom_middle(torch.cat((self.down_high(out_p3), top_p4), dim=1))
        out_p5 = self.bottom_low(torch.cat((self.down_middle(out_p4), p5), dim=1))
        return out_p3, out_p4, out_p5
