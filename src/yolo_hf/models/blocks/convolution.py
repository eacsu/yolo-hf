"""卷积、归一化、激活与残差瓶颈。"""

from torch import Tensor, nn


class ConvNormAct(nn.Module):
    """各架构共用的卷积、归一化和可选 SiLU。"""

    def __init__(
        self, in_channels: int, out_channels: int, kernel: int = 1, stride: int = 1,
        *, groups: int = 1, activation: bool = True,
    ) -> None:
        """指定卷积通道、核大小、步长与分组，并按输出通道构造归一化。"""
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel, stride, kernel // 2, groups=groups, bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels, eps=1e-3)
        self.activation = nn.SiLU() if activation else nn.Identity()

    def forward(self, image: Tensor) -> Tensor:
        """按卷积、归一化、激活的顺序处理 BCHW 张量。"""
        return self.activation(self.norm(self.conv(image)))


class Bottleneck(nn.Module):
    """通过中间通道变换提取特征的可选残差块。"""

    def __init__(
        self, channels: int, *, shortcut: bool = True,
        expansion: float = 0.5,
    ) -> None:
        """用 `expansion` 决定中间通道数，使输出恢复到输入通道数。"""
        super().__init__()
        hidden = int(channels * expansion)
        self.reduce = ConvNormAct(channels, hidden, 3)
        self.expand = ConvNormAct(hidden, channels, 3)
        self.shortcut = shortcut

    def forward(self, features: Tensor) -> Tensor:
        """执行两层卷积，并按构造选项加入输入残差。"""
        transformed = self.expand(self.reduce(features))
        return features + transformed if self.shortcut else transformed
