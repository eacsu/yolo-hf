"""YOLO11 的 C3 特征金字塔与分布式边框回归。"""

from collections.abc import Callable
from functools import partial

from torch import Tensor, nn

from ..blocks import C3k, DetectionHead, PathAggregation, SplitFusion
from ..c3_backbone import C3PyramidBackbone


class Yolo11(nn.Module):
    """使用 C3 主干与三尺度分布式边框回归的 YOLO11。"""

    def __init__(
        self, classes: int, *, width: float, max_channels: int, repeats: int,
        shallow_block: Callable[[int], nn.Module],
    ) -> None:
        """构建指定宽度和深度的模型，`classes` 为分类输出数。

        `max_channels` 在乘以 `width` 前限制基准通道数。`repeats`
        控制融合块的深度，`shallow_block` 用于浅层主干和 Neck 的常规融合位置。
        """
        super().__init__()
        self.width = width
        self.max_channels = max_channels
        self.repeats = repeats
        self.shallow_block = shallow_block

        self.backbone = C3PyramidBackbone(
            width=self.width, max_channels=self.max_channels, repeats=self.repeats,
            shallow_block=self.shallow_block, pool_shortcut=False,
        )
        self.neck = PathAggregation(
            self.backbone.pyramid_channels,
            self.backbone.small_channels,
            partial(SplitFusion, repeats=self.repeats, block=self.shallow_block),
            partial(SplitFusion, repeats=self.repeats, block=C3k),
        )
        _, middle, deepest = self.backbone.pyramid_channels
        self.head = DetectionHead(
            (self.backbone.small_channels, middle, deepest), classes, bins=16, depthwise=True,
        )

    def forward(self, image: Tensor) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """返回 P3、P4、P5 的边距分布 logits 与类别 logits。"""
        pyramid = self.backbone(image)
        fused = self.neck(pyramid)
        return self.head(fused)
