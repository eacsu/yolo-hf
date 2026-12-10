"""YOLO11 官方变体。"""

from ..blocks import Bottleneck, C3k
from .model import Yolo11


class Yolo11N(Yolo11):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO11 n 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=0.25, max_channels=1024, repeats=1, shallow_block=Bottleneck)


class Yolo11S(Yolo11):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO11 s 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=0.50, max_channels=1024, repeats=1, shallow_block=Bottleneck)


class Yolo11M(Yolo11):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO11 m 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=1.00, max_channels=512, repeats=1, shallow_block=C3k)


class Yolo11L(Yolo11):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO11 l 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=1.00, max_channels=512, repeats=2, shallow_block=C3k)


class Yolo11X(Yolo11):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO11 x 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=1.50, max_channels=512, repeats=2, shallow_block=C3k)
