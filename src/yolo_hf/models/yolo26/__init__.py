"""YOLO26 的三尺度特征提取和 one-to-one 检测路径。"""

from functools import partial

from torch import Tensor, nn

from ..blocks import (
    AttentionBlock, Bottleneck, C3k, ConvNormAct, DetectionHead, PartialAttention,
    PathAggregation, SCALES, SpatialPyramidPooling, SplitFusion, scaled_channels,
)


class Yolo26Backbone(nn.Module):
    def __init__(self, variant: str) -> None:
        super().__init__()
        depth, width, maximum = SCALES[variant]
        channels = partial(scaled_channels, width=width, maximum=maximum)
        stem_width, p2, low, high, deepest = map(channels, (64, 128, 256, 512, 1024))
        repeats = round(2 * depth)
        shallow_block = C3k if variant in {"m", "l", "x"} else Bottleneck

        self.stem = nn.Sequential(
            ConvNormAct(3, stem_width, 3, 2),
            ConvNormAct(stem_width, p2, 3, 2),
            SplitFusion(p2, low, repeats, shallow_block, expansion=0.25),
        )
        self.stage3 = nn.Sequential(
            ConvNormAct(low, low, 3, 2),
            SplitFusion(low, high, repeats, shallow_block, expansion=0.25),
        )
        self.stage4 = nn.Sequential(
            ConvNormAct(high, high, 3, 2),
            SplitFusion(high, high, repeats, C3k),
        )
        self.stage5 = nn.Sequential(
            ConvNormAct(high, deepest, 3, 2),
            SplitFusion(deepest, deepest, repeats, C3k),
            SpatialPyramidPooling(deepest, shortcut=True, activated_input=False),
            PartialAttention(deepest, repeats),
        )
        self.pyramid_channels = high, high, deepest
        self.small_channels = low

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = self.stem(image)
        p3 = self.stage3(features)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


def _attention_bottleneck(channels: int) -> nn.Sequential:
    return nn.Sequential(Bottleneck(channels), AttentionBlock(channels))


def yolo26_neck(backbone: Yolo26Backbone, variant: str) -> PathAggregation:
    depth = SCALES[variant][0]
    return PathAggregation(
        backbone.pyramid_channels,
        backbone.small_channels,
        partial(SplitFusion, repeats=round(2 * depth), block=C3k),
        partial(SplitFusion, repeats=1, block=_attention_bottleneck),
    )


class Yolo26(nn.Module):
    def __init__(self, variant: str, classes: int) -> None:
        super().__init__()
        self.backbone = Yolo26Backbone(variant)
        self.neck = yolo26_neck(self.backbone, variant)
        _, middle, low = self.backbone.pyramid_channels
        channels = self.backbone.small_channels, middle, low
        self.head = DetectionHead(channels, classes, bins=1, depthwise=True)

    def forward(self, image: Tensor) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        pyramid = self.backbone(image)
        fused = self.neck(pyramid)
        return self.head(fused)
