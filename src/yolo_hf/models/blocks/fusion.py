"""单尺度特征的分支、变换与融合。"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from .convolution import Bottleneck, ConvNormAct


class C3k(nn.Module):
    """一路经过两个瓶颈，另一路直接进入融合。"""

    def __init__(self, channels: int) -> None:
        """创建两条半通道分支和恢复原通道数的融合卷积。"""
        super().__init__()
        hidden = channels // 2
        self.transform = ConvNormAct(channels, hidden)
        self.bypass = ConvNormAct(channels, hidden)
        self.blocks = nn.Sequential(
            Bottleneck(hidden, expansion=1.0), Bottleneck(hidden, expansion=1.0),
        )
        self.merge = ConvNormAct(2 * hidden, channels)

    def forward(self, features: Tensor) -> Tensor:
        """拼接瓶颈路径与旁路，并返回与输入形状相同的特征。"""
        transformed = self.blocks(self.transform(features))
        return self.merge(torch.cat((transformed, self.bypass(features)), dim=1))


class SplitFusion(nn.Module):
    """分出两路，保留每个逐级变换的输出并用 1×1 卷积融合。"""

    def __init__(
        self, in_channels: int, out_channels: int, repeats: int,
        block: Callable[[int], nn.Module], *, expansion: float = 0.5,
    ) -> None:
        """按输出通道和 `expansion` 计算分支宽度。

        `block` 接收分支通道数。`repeats` 决定串联多少个变换块，
        也决定最后一次拼接的通道数。
        """
        super().__init__()
        hidden = int(out_channels * expansion)
        self.split = ConvNormAct(in_channels, 2 * hidden)
        self.blocks = nn.ModuleList(block(hidden) for _ in range(repeats))
        self.merge = ConvNormAct((2 + repeats) * hidden, out_channels)

    def forward(self, features: Tensor) -> Tensor:
        """保留两个初始分支和每一步变换的输出，按通道拼接后融合。"""
        branches = list(self.split(features).chunk(2, dim=1))
        for block in self.blocks:
            branches.append(block(branches[-1]))
        return self.merge(torch.cat(branches, dim=1))
