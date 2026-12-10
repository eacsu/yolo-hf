"""YOLO11 和 YOLO26 共用的分阶段 C3 特征金字塔。"""

from collections.abc import Callable
from functools import partial

from torch import Tensor, nn

from .blocks import (
    C3k, ConvNormAct, PartialAttention, SpatialPyramidPooling,
    SplitFusion, scaled_channels,
)


class C3PyramidBackbone(nn.Module):
    """通过逐级下采样和特征融合生成三个检测尺度。"""

    def __init__(
        self, *, width: float, max_channels: int, repeats: int,
        shallow_block: Callable[[int], nn.Module], pool_shortcut: bool,
    ) -> None:
        """按宽度系数和通道上限缩放各层通道。

        `repeats` 控制各融合块和末端注意力的重复次数。`shallow_block`
        用于 stem 与 P3，`pool_shortcut` 选择末端池化的残差形式。
        """
        super().__init__()
        channels = partial(scaled_channels, width=width, maximum=max_channels)
        stem_width, p2_width, p3_input, p3_width, p5_width = map(channels, (64, 128, 256, 512, 1024))

        self.stem = nn.Sequential(
            ConvNormAct(3, stem_width, 3, 2),
            ConvNormAct(stem_width, p2_width, 3, 2),
            SplitFusion(p2_width, p3_input, repeats, shallow_block, expansion=0.25),
        )
        self.stage3 = nn.Sequential(
            ConvNormAct(p3_input, p3_input, 3, 2),
            SplitFusion(p3_input, p3_width, repeats, shallow_block, expansion=0.25),
        )
        self.stage4 = nn.Sequential(
            ConvNormAct(p3_width, p3_width, 3, 2),
            SplitFusion(p3_width, p3_width, repeats, C3k),
        )
        self.stage5 = nn.Sequential(
            ConvNormAct(p3_width, p5_width, 3, 2),
            SplitFusion(p5_width, p5_width, repeats, C3k),
            # YOLO26 家族的池化残差与输入激活开关成对切换，以匹配各自的参考结构。
            SpatialPyramidPooling(p5_width, shortcut=pool_shortcut, activated_input=not pool_shortcut),
            PartialAttention(p5_width, repeats),
        )
        self.pyramid_channels = p3_width, p3_width, p5_width
        # Neck 融合后的 P3 使用较窄的通道数，供最高分辨率的检测分支使用。
        self.small_channels = p3_input

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """接收 BCHW 图像，返回步长为 8、16、32 的 P3、P4、P5。"""
        features = self.stem(image)
        p3 = self.stage3(features)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5
