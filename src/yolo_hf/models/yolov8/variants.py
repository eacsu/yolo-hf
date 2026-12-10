"""YOLOv8 官方变体。"""

from .model import YoloV8


class YoloV8N(YoloV8):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv8 n 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=0.25, max_channels=1024,
            shallow_repeats=1, stage_repeats=2,
        )


class YoloV8S(YoloV8):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv8 s 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=0.50, max_channels=1024,
            shallow_repeats=1, stage_repeats=2,
        )


class YoloV8M(YoloV8):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv8 m 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=0.75, max_channels=768,
            shallow_repeats=2, stage_repeats=4,
        )


class YoloV8L(YoloV8):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv8 l 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=1.00, max_channels=512,
            shallow_repeats=3, stage_repeats=6,
        )


class YoloV8X(YoloV8):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLOv8 x 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(
            classes=classes, width=1.25, max_channels=512,
            shallow_repeats=3, stage_repeats=6,
        )
