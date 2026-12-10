"""YOLO26 的三尺度特征提取和 one-to-one 检测路径。"""

from collections.abc import Callable
from functools import partial

from torch import Tensor, nn

from ..blocks import (
    AttentionBlock, Bottleneck, C3k, DetectionHead, PathAggregation, SplitFusion,
)
from ..c3_backbone import C3PyramidBackbone


def _attention_bottleneck(channels: int) -> nn.Sequential:
    """构造 Neck 最深层融合分支中的瓶颈与空间注意力。"""
    return nn.Sequential(Bottleneck(channels), AttentionBlock(channels))


def yolo26_neck(backbone: C3PyramidBackbone, *, repeats: int) -> PathAggregation:
    """为 YOLO26 和 YOLOE-26 构建共用的三尺度 Neck。"""
    return PathAggregation(
        backbone.pyramid_channels,
        backbone.small_channels,
        partial(SplitFusion, repeats=repeats, block=C3k),
        partial(SplitFusion, repeats=1, block=_attention_bottleneck),
    )


class Yolo26(nn.Module):
    """使用直接边距回归和 one-to-one 检测头的 YOLO26。"""

    def __init__(
        self, classes: int, *, width: float, max_channels: int, repeats: int,
        shallow_block: Callable[[int], nn.Module],
    ) -> None:
        """构建指定类别数与结构的 YOLO26，可供自定义变体继承。

        `width` 和 `max_channels` 控制通道缩放，`repeats` 控制融合深度。
        `shallow_block` 是接收通道数并返回模块的构造器。
        """
        super().__init__()
        self.width = width
        self.max_channels = max_channels
        self.repeats = repeats
        self.shallow_block = shallow_block

        self.backbone = C3PyramidBackbone(
            width=self.width, max_channels=self.max_channels, repeats=self.repeats,
            shallow_block=self.shallow_block, pool_shortcut=True,
        )
        self.neck = yolo26_neck(self.backbone, repeats=self.repeats)
        _, middle, low = self.backbone.pyramid_channels
        channels = self.backbone.small_channels, middle, low
        self.head = DetectionHead(channels, classes, bins=1, depthwise=True)

    def forward(self, image: Tensor) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """返回 P3、P4、P5 上每个位置的四个原始边距与类别 logits。"""
        pyramid = self.backbone(image)
        fused = self.neck(pyramid)
        return self.head(fused)
