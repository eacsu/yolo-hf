"""模型尺寸和通道数缩放规则。"""

import math


def scaled_channels(nominal: int, width: float, maximum: int) -> int:
    """限制基准通道数，乘以宽度系数后向上对齐到 8 的倍数。"""
    return math.ceil(min(nominal, maximum) * width / 8) * 8
