"""YOLOv10 官方变体。"""

from functools import partial

from ..blocks import Bottleneck
from .model import CompactInvertedBottleneck, YoloV10

_BACKBONE_BOTTLENECK = partial(Bottleneck, expansion=1.0)
_NECK_BOTTLENECK = partial(Bottleneck, shortcut=False, expansion=1.0)
_LARGE_KERNEL_BOTTLENECK = partial(CompactInvertedBottleneck, large_kernel=True)


class YoloV10N(YoloV10):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv10 n 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=0.25, max_channels=1024,
            shallow_repeats=1, stage_repeats=2,
            stage4_block=_BACKBONE_BOTTLENECK,
            stage5_block=_BACKBONE_BOTTLENECK,
            neck_top_middle_block=_NECK_BOTTLENECK,
            neck_bottom_middle_block=_NECK_BOTTLENECK,
            neck_deep_block=_LARGE_KERNEL_BOTTLENECK,
        )


class YoloV10S(YoloV10):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv10 s 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=0.50, max_channels=1024,
            shallow_repeats=1, stage_repeats=2,
            stage4_block=_BACKBONE_BOTTLENECK,
            stage5_block=_LARGE_KERNEL_BOTTLENECK,
            neck_top_middle_block=_NECK_BOTTLENECK,
            neck_bottom_middle_block=_NECK_BOTTLENECK,
            neck_deep_block=_LARGE_KERNEL_BOTTLENECK,
        )


class YoloV10M(YoloV10):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv10 m 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=0.75, max_channels=768,
            shallow_repeats=2, stage_repeats=4,
            stage4_block=_BACKBONE_BOTTLENECK,
            stage5_block=CompactInvertedBottleneck,
            neck_top_middle_block=_NECK_BOTTLENECK,
            neck_bottom_middle_block=CompactInvertedBottleneck,
            neck_deep_block=CompactInvertedBottleneck,
        )


class YoloV10B(YoloV10):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv10 b 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=1.00, max_channels=512,
            shallow_repeats=2, stage_repeats=4,
            stage4_block=_BACKBONE_BOTTLENECK,
            stage5_block=CompactInvertedBottleneck,
            neck_top_middle_block=CompactInvertedBottleneck,
            neck_bottom_middle_block=CompactInvertedBottleneck,
            neck_deep_block=CompactInvertedBottleneck,
        )


class YoloV10L(YoloV10):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv10 l 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=1.00, max_channels=512,
            shallow_repeats=3, stage_repeats=6,
            stage4_block=_BACKBONE_BOTTLENECK,
            stage5_block=CompactInvertedBottleneck,
            neck_top_middle_block=CompactInvertedBottleneck,
            neck_bottom_middle_block=CompactInvertedBottleneck,
            neck_deep_block=CompactInvertedBottleneck,
        )


class YoloV10X(YoloV10):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv10 x 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=1.25, max_channels=512,
            shallow_repeats=3, stage_repeats=6,
            stage4_block=CompactInvertedBottleneck,
            stage5_block=CompactInvertedBottleneck,
            neck_top_middle_block=CompactInvertedBottleneck,
            neck_bottom_middle_block=CompactInvertedBottleneck,
            neck_deep_block=CompactInvertedBottleneck,
        )
