"""YOLOv10 的可分离下采样、紧凑倒置瓶颈和 one-to-one 检测头。"""

from collections.abc import Callable
from functools import partial

from torch import Tensor, nn

from ..blocks import (
    Bottleneck, ConvNormAct, DetectionHead, PartialAttention, PathAggregation,
    SpatialPyramidPooling, SplitFusion, scaled_channels,
)


class SeparableDownsample(nn.Module):
    """将通道投影与空间下采样分开的卷积块。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """先用逐点卷积调整通道，再用步长为 2 的深度卷积下采样。"""
        super().__init__()
        self.project = ConvNormAct(in_channels, out_channels)
        self.downsample = ConvNormAct(out_channels, out_channels, 3, 2, groups=out_channels, activation=False)

    def forward(self, features: Tensor) -> Tensor:
        """返回投影到目标通道数的下采样特征。"""
        return self.downsample(self.project(features))


class MultiKernelDepthwise(nn.Module):
    """并行使用 7×7 和 3×3 深度卷积提取空间特征。"""

    def __init__(self, channels: int) -> None:
        """创建保持空间尺寸和通道数的两条卷积分支。"""
        super().__init__()
        self.large = ConvNormAct(channels, channels, 7, groups=channels, activation=False)
        self.small = ConvNormAct(channels, channels, 3, groups=channels, activation=False)
        self.activation = nn.SiLU()

    def forward(self, features: Tensor) -> Tensor:
        """将两条分支逐元素相加，再统一应用 SiLU。"""
        return self.activation(self.large(features) + self.small(features))


class CompactInvertedBottleneck(nn.Module):
    """在扩展通道的中间层做深度卷积，并保留输入残差。"""

    def __init__(self, channels: int, *, large_kernel: bool = False) -> None:
        """用 `large_kernel` 选择中间层的双核卷积或单个 3×3 卷积。"""
        super().__init__()
        expanded = 2 * channels
        spatial = MultiKernelDepthwise(expanded) if large_kernel else ConvNormAct(
            expanded, expanded, 3, groups=expanded,
        )
        self.transform = nn.Sequential(
            ConvNormAct(channels, channels, 3, groups=channels),
            ConvNormAct(channels, expanded),
            spatial,
            ConvNormAct(expanded, channels),
            ConvNormAct(channels, channels, 3, groups=channels),
        )

    def forward(self, features: Tensor) -> Tensor:
        """返回卷积变换结果与输入相加后的特征。"""
        return features + self.transform(features)


class YoloV10Backbone(nn.Module):
    """使用可分离下采样和可替换瓶颈的 YOLOv10 主干。"""

    def __init__(
        self, *, width: float, max_channels: int, shallow_repeats: int, stage_repeats: int,
        stage4_block: Callable[[int], nn.Module], stage5_block: Callable[[int], nn.Module],
    ) -> None:
        """按通道缩放构造主干，并指定 P4、P5 的融合模块。

        `shallow_repeats` 用于 stem 和 P5，`stage_repeats` 用于 P3 和 P4。
        """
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
            SeparableDownsample(p3, p4),
            SplitFusion(p4, p4, stage_repeats, stage4_block),
        )
        self.stage5 = nn.Sequential(
            SeparableDownsample(p4, p5),
            SplitFusion(p5, p5, shallow_repeats, stage5_block),
            SpatialPyramidPooling(p5),
            PartialAttention(p5, repeats=1),
        )
        self.pyramid_channels = p3, p4, p5

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """接收 BCHW 图像，返回步长为 8、16、32 的 P3、P4、P5。"""
        features = self.stem(image)
        p3 = self.stage3(features)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


class YoloV10(nn.Module):
    """使用紧凑瓶颈和 one-to-one 检测头的 YOLOv10。"""

    def __init__(
        self, classes: int, *, width: float, max_channels: int, shallow_repeats: int, stage_repeats: int,
        stage4_block: Callable[[int], nn.Module], stage5_block: Callable[[int], nn.Module],
        neck_top_middle_block: Callable[[int], nn.Module], neck_bottom_middle_block: Callable[[int], nn.Module],
        neck_deep_block: Callable[[int], nn.Module],
    ) -> None:
        """按类别数和显式的主干、Neck 结构参数构造模型。

        `stage4_block` 和 `stage5_block` 分别用于主干 P4、P5。
        Neck 支持指定自顶向下 P4、自底向上 P4 和末端 P5 的模块构造器。
        """
        super().__init__()
        self.width = width
        self.max_channels = max_channels
        self.shallow_repeats = shallow_repeats
        self.stage_repeats = stage_repeats
        self.stage4_block = stage4_block
        self.stage5_block = stage5_block
        self.neck_top_middle_block = neck_top_middle_block
        self.neck_bottom_middle_block = neck_bottom_middle_block
        self.neck_deep_block = neck_deep_block

        self.backbone = YoloV10Backbone(
            width=self.width, max_channels=self.max_channels, shallow_repeats=self.shallow_repeats,
            stage_repeats=self.stage_repeats, stage4_block=self.stage4_block, stage5_block=self.stage5_block,
        )
        channels = self.backbone.pyramid_channels
        fusion = partial(SplitFusion, repeats=self.shallow_repeats)
        self.neck = PathAggregation(
            channels, channels[0],
            partial(fusion, block=partial(Bottleneck, shortcut=False, expansion=1.0)),
            partial(fusion, block=self.neck_deep_block),
            top_middle_fusion=partial(fusion, block=self.neck_top_middle_block),
            bottom_middle_fusion=partial(fusion, block=self.neck_bottom_middle_block),
            downsample_middle=SeparableDownsample,
        )
        self.head = DetectionHead(channels, classes, bins=16, depthwise=True)

    def forward(self, image: Tensor) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """返回 one-to-one 检测头在三个尺度上的边距分布 logits 与类别 logits。"""
        pyramid = self.backbone(image)
        fused = self.neck(pyramid)
        return self.head(fused)
