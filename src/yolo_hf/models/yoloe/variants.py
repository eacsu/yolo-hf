"""YOLOE-26 官方变体。"""

from ..blocks import Bottleneck, C3k
from .model import YoloE26


class YoloE26N(YoloE26):
    def __init__(self) -> None:
        """使用 YOLOE-26 n 型的固定视觉结构，类别由推理时的提示词确定。"""
        super().__init__(width=0.25, max_channels=1024, repeats=1, shallow_block=Bottleneck)


class YoloE26S(YoloE26):
    def __init__(self) -> None:
        """使用 YOLOE-26 s 型的固定视觉结构，类别由推理时的提示词确定。"""
        super().__init__(width=0.50, max_channels=1024, repeats=1, shallow_block=Bottleneck)


class YoloE26M(YoloE26):
    def __init__(self) -> None:
        """使用 YOLOE-26 m 型的固定视觉结构，类别由推理时的提示词确定。"""
        super().__init__(width=1.00, max_channels=512, repeats=1, shallow_block=C3k)


class YoloE26L(YoloE26):
    def __init__(self) -> None:
        """使用 YOLOE-26 l 型的固定视觉结构，类别由推理时的提示词确定。"""
        super().__init__(width=1.00, max_channels=512, repeats=2, shallow_block=C3k)


class YoloE26X(YoloE26):
    def __init__(self) -> None:
        """使用 YOLOE-26 x 型的固定视觉结构，类别由推理时的提示词确定。"""
        super().__init__(width=1.50, max_channels=512, repeats=2, shallow_block=C3k)
