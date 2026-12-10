"""YOLOv8 的 C2f 主干、双向特征融合和 DFL 检测头。"""

from functools import partial

from torch import Tensor, nn

from ..blocks import (
    Bottleneck, ConvNormAct, DetectionHead, PathAggregation, SpatialPyramidPooling,
    SplitFusion, scaled_channels,
)


class YoloV8Backbone(nn.Module):
    """以 C2f 融合块和末端空间金字塔池化提取特征。"""

    def __init__(self, *, width: float, max_channels: int, shallow_repeats: int, stage_repeats: int) -> None:
        """分别设置 stem 与三个检测尺度的融合重复次数。"""
        super().__init__()
        channels = partial(scaled_channels, width=width, maximum=max_channels)
        stem_width, p2, p3, p4, p5 = map(channels, (64, 128, 256, 512, 1024))
        bottleneck = partial(Bottleneck, expansion=1.0)

        self.stem = nn.Sequential(
            ConvNormAct(3, stem_width, 3, 2),
            ConvNormAct(stem_width, p2, 3, 2),
            SplitFusion(p2, p2, shallow_repeats, bottleneck),
        )
        self.stage3 = nn.Sequential(
            ConvNormAct(p2, p3, 3, 2),
            SplitFusion(p3, p3, stage_repeats, bottleneck),
        )
        self.stage4 = nn.Sequential(
            ConvNormAct(p3, p4, 3, 2),
            SplitFusion(p4, p4, stage_repeats, bottleneck),
        )
        self.stage5 = nn.Sequential(
            ConvNormAct(p4, p5, 3, 2),
            SplitFusion(p5, p5, shallow_repeats, bottleneck),
            SpatialPyramidPooling(p5),
        )
        self.pyramid_channels = p3, p4, p5

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """接收 BCHW 图像，返回步长为 8、16、32 的 P3、P4、P5。"""
        features = self.stem(image)
        p3 = self.stage3(features)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


class YoloV8(nn.Module):
    """使用 C2f 主干和分布式边框回归的 YOLOv8。"""

    def __init__(
        self, classes: int, *, width: float, max_channels: int, shallow_repeats: int, stage_repeats: int,
    ) -> None:
        """按类别数、通道缩放和融合重复次数构造模型。

        `shallow_repeats` 用于 stem 和 Neck。`stage_repeats` 用于
        P3、P4、P5 的主干融合块。
        """
        super().__init__()
        self.width = width
        self.max_channels = max_channels
        self.shallow_repeats = shallow_repeats
        self.stage_repeats = stage_repeats

        self.backbone = YoloV8Backbone(
            width=self.width, max_channels=self.max_channels, shallow_repeats=self.shallow_repeats,
            stage_repeats=self.stage_repeats,
        )
        channels = self.backbone.pyramid_channels
        fusion = partial(
            SplitFusion, repeats=self.shallow_repeats,
            block=partial(Bottleneck, shortcut=False, expansion=1.0),
        )
        self.neck = PathAggregation(channels, channels[0], fusion, fusion)
        self.head = DetectionHead(channels, classes, bins=16, depthwise=False)

    def forward(self, image: Tensor) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """返回三个尺度的边距分布 logits 与类别 logits，顺序为 P3、P4、P5。"""
        pyramid = self.backbone(image)
        fused = self.neck(pyramid)
        return self.head(fused)
