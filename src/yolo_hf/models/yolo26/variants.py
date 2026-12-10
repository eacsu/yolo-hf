"""YOLO26 官方变体。"""

from ..blocks import Bottleneck, C3k
from .model import Yolo26


class Yolo26N(Yolo26):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO26 n 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=0.25, max_channels=1024, repeats=1, shallow_block=Bottleneck)


class Yolo26S(Yolo26):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO26 s 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=0.50, max_channels=1024, repeats=1, shallow_block=Bottleneck)


class Yolo26M(Yolo26):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO26 m 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=1.00, max_channels=512, repeats=1, shallow_block=C3k)


class Yolo26L(Yolo26):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO26 l 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=1.00, max_channels=512, repeats=2, shallow_block=C3k)


class Yolo26X(Yolo26):
    def __init__(self, classes: int = 80) -> None:
        """使用 YOLO26 x 型的固定网络结构，`classes` 指定检测类别数。"""
        super().__init__(classes=classes, width=1.50, max_channels=512, repeats=2, shallow_block=C3k)
