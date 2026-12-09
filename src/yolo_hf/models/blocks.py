"""各家族共享的 PyTorch 卷积与特征融合模块。"""

from collections.abc import Callable
import math

from einops import rearrange
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ConvNormAct(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel: int = 1, stride: int = 1,
        *, groups: int = 1, activation: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel, stride, kernel // 2, groups=groups, bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels, eps=1e-3)
        self.activation = nn.SiLU() if activation else nn.Identity()

    def forward(self, image: Tensor) -> Tensor:
        return self.activation(self.norm(self.conv(image)))


class Bottleneck(nn.Module):
    def __init__(
        self, channels: int, *, shortcut: bool = True,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(channels * expansion)
        self.reduce = ConvNormAct(channels, hidden, 3)
        self.expand = ConvNormAct(hidden, channels, 3)
        self.shortcut = shortcut

    def forward(self, features: Tensor) -> Tensor:
        transformed = self.expand(self.reduce(features))
        return features + transformed if self.shortcut else transformed


class C3k(nn.Module):
    """一路经过两个瓶颈，另一路直接进入融合。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels // 2
        self.transform = ConvNormAct(channels, hidden)
        self.bypass = ConvNormAct(channels, hidden)
        self.blocks = nn.Sequential(
            Bottleneck(hidden, expansion=1.0), Bottleneck(hidden, expansion=1.0),
        )
        self.merge = ConvNormAct(2 * hidden, channels)

    def forward(self, features: Tensor) -> Tensor:
        transformed = self.blocks(self.transform(features))
        return self.merge(torch.cat((transformed, self.bypass(features)), dim=1))


class SplitFusion(nn.Module):
    """分出两路，保留每个逐级变换的输出并用 1×1 卷积融合。"""

    def __init__(
        self, in_channels: int, out_channels: int, repeats: int,
        block: Callable[[int], nn.Module], *, expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(out_channels * expansion)
        self.split = ConvNormAct(in_channels, 2 * hidden)
        self.blocks = nn.ModuleList(block(hidden) for _ in range(repeats))
        self.merge = ConvNormAct((2 + repeats) * hidden, out_channels)

    def forward(self, features: Tensor) -> Tensor:
        branches = list(self.split(features).chunk(2, dim=1))
        for block in self.blocks:
            branches.append(block(branches[-1]))
        return self.merge(torch.cat(branches, dim=1))


class SpatialPyramidPooling(nn.Module):
    def __init__(self, channels: int, *, shortcut: bool = False, activated_input: bool = True) -> None:
        super().__init__()
        self.reduce = ConvNormAct(channels, channels // 2, activation=activated_input)
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.merge = ConvNormAct(4 * (channels // 2), channels)
        self.shortcut = shortcut

    def forward(self, features: Tensor) -> Tensor:
        reduced = self.reduce(features)
        pooled_once = self.pool(reduced)
        pooled_twice = self.pool(pooled_once)
        pooled_thrice = self.pool(pooled_twice)
        merged = self.merge(torch.cat((reduced, pooled_once, pooled_twice, pooled_thrice), dim=1))
        return features + merged if self.shortcut else merged


class SpatialAttention(nn.Module):
    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.value_width = channels // heads
        self.key_width = self.value_width // 2
        projection_width = heads * (2 * self.key_width + self.value_width)
        self.qkv = ConvNormAct(channels, projection_width, activation=False)
        self.position = ConvNormAct(channels, channels, 3, groups=channels, activation=False)
        self.project = ConvNormAct(channels, channels, activation=False)

    def forward(self, features: Tensor) -> Tensor:
        height, width = features.shape[-2:]
        # 每个空间位置作为一个 token，注意力在同一张特征图内进行。
        tokens = rearrange(
            self.qkv(features), "batch (heads channels) height width -> batch heads (height width) channels",
            heads=self.heads,
        )
        query, key, value = tokens.split((self.key_width, self.key_width, self.value_width), dim=-1)
        attended = F.scaled_dot_product_attention(query, key, value)
        spatial = "batch heads (height width) channels -> batch (heads channels) height width"
        attended_map = rearrange(attended, spatial, height=height, width=width)
        value_map = rearrange(value, spatial, height=height, width=width)
        return self.project(attended_map + self.position(value_map))


class AttentionBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.attention = SpatialAttention(channels, heads=max(channels // 64, 1))
        self.feed_forward = nn.Sequential(
            ConvNormAct(channels, 2 * channels),
            ConvNormAct(2 * channels, channels, activation=False),
        )

    def forward(self, features: Tensor) -> Tensor:
        features = features + self.attention(features)
        return features + self.feed_forward(features)


class PartialAttention(nn.Module):
    def __init__(self, channels: int, repeats: int) -> None:
        super().__init__()
        self.split = ConvNormAct(channels, channels)
        self.blocks = nn.Sequential(*(AttentionBlock(channels // 2) for _ in range(repeats)))
        self.merge = ConvNormAct(channels, channels)

    def forward(self, features: Tensor) -> Tensor:
        bypass, transformed = self.split(features).chunk(2, dim=1)
        return self.merge(torch.cat((bypass, self.blocks(transformed)), dim=1))


class PathAggregation(nn.Module):
    """先向高分辨率传递语义，再向低分辨率传递定位信息。"""

    def __init__(
        self, channels: tuple[int, int, int], small_channels: int,
        fusion: Callable[[int, int], nn.Module],
        final_fusion: Callable[[int, int], nn.Module],
    ) -> None:
        super().__init__()
        high, middle, low = channels
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.top_middle = fusion(low + middle, middle)
        self.top_high = fusion(middle + high, small_channels)
        self.down_high = ConvNormAct(small_channels, small_channels, 3, 2)
        self.bottom_middle = fusion(small_channels + middle, middle)
        self.down_middle = ConvNormAct(middle, middle, 3, 2)
        self.bottom_low = final_fusion(middle + low, low)

    def forward(self, pyramid: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        p3, p4, p5 = pyramid
        top_p4 = self.top_middle(torch.cat((self.upsample(p5), p4), dim=1))
        out_p3 = self.top_high(torch.cat((self.upsample(top_p4), p3), dim=1))
        out_p4 = self.bottom_middle(torch.cat((self.down_high(out_p3), top_p4), dim=1))
        out_p5 = self.bottom_low(torch.cat((self.down_middle(out_p4), p5), dim=1))
        return out_p3, out_p4, out_p5


class DetectionHead(nn.Module):
    def __init__(
        self, channels: tuple[int, int, int], classes: int, *,
        bins: int, depthwise: bool, classification_width: int | None = None,
    ) -> None:
        super().__init__()
        box_width = max(16, channels[0] // 4, 4 * bins)
        class_width = classification_width or max(channels[0], min(classes, 100))
        self.box_towers = nn.ModuleList(
            nn.Sequential(
                ConvNormAct(width, box_width, 3),
                ConvNormAct(box_width, box_width, 3),
                nn.Conv2d(box_width, 4 * bins, 1),
            )
            for width in channels
        )
        self.class_towers = nn.ModuleList(
            nn.Sequential(
                self._class_block(width, class_width, depthwise),
                self._class_block(class_width, class_width, depthwise),
                nn.Conv2d(class_width, classes, 1),
            )
            for width in channels
        )

    @staticmethod
    def _class_block(in_channels: int, out_channels: int, depthwise: bool) -> nn.Module:
        if depthwise:
            return nn.Sequential(
                ConvNormAct(in_channels, in_channels, 3, groups=in_channels),
                ConvNormAct(in_channels, out_channels),
            )
        return ConvNormAct(in_channels, out_channels, 3)

    def forward(self, pyramid: tuple[Tensor, Tensor, Tensor]) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        boxes = tuple(tower(level) for tower, level in zip(self.box_towers, pyramid))
        scores = tuple(tower(level) for tower, level in zip(self.class_towers, pyramid))
        return boxes, scores


SCALES = {
    "n": (0.50, 0.25, 1024),
    "s": (0.50, 0.50, 1024),
    "m": (0.50, 1.00, 512),
    "l": (1.00, 1.00, 512),
    "x": (1.00, 1.50, 512),
}


def scaled_channels(nominal: int, width: float, maximum: int) -> int:
    return math.ceil(min(nominal, maximum) * width / 8) * 8
