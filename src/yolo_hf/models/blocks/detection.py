"""多尺度分类与边框回归检测头。"""

from torch import Tensor, nn

from .convolution import ConvNormAct


class DetectionHead(nn.Module):
    """为每个检测尺度分别构建边框分支与分类分支。"""

    def __init__(
        self, channels: tuple[int, int, int], classes: int, *,
        bins: int, depthwise: bool, class_hidden_width: int | None = None,
    ) -> None:
        """按 P3、P4、P5 通道构造三组独立分支。

        `bins` 为每条边的输出宽度，直接回归时取 1，分布式回归时取分箱数。
        `classes` 为分类分支的输出通道数，YOLOE-26 在这里使用视觉嵌入宽度。
        """
        super().__init__()
        box_width = max(16, channels[0] // 4, 4 * bins)
        class_width = class_hidden_width or max(channels[0], min(classes, 100))
        self.box_towers = nn.ModuleList(
            nn.Sequential(
                ConvNormAct(width, box_width, 3),
                ConvNormAct(box_width, box_width, 3),
                nn.Conv2d(box_width, 4 * bins, 1),
            )
            for width in channels
        )
        self.class_towers = nn.ModuleList(
            nn.Sequential(
                self._class_block(width, class_width, depthwise),
                self._class_block(class_width, class_width, depthwise),
                nn.Conv2d(class_width, classes, 1),
            )
            for width in channels
        )

    @staticmethod
    def _class_block(in_channels: int, out_channels: int, depthwise: bool) -> nn.Module:
        """构造分类分支中的普通卷积或深度可分离卷积。"""
        if depthwise:
            return nn.Sequential(
                ConvNormAct(in_channels, in_channels, 3, groups=in_channels),
                ConvNormAct(in_channels, out_channels),
            )
        return ConvNormAct(in_channels, out_channels, 3)

    def forward(self, pyramid: tuple[Tensor, Tensor, Tensor]) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """按尺度返回 `4 * bins` 通道的边框张量和分类分支的原始输出。"""
        boxes = tuple(tower(level) for tower, level in zip(self.box_towers, pyramid))
        scores = tuple(tower(level) for tower, level in zip(self.class_towers, pyramid))
        return boxes, scores
