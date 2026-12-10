"""空间注意力及其残差与分支结构。"""

from einops import rearrange
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .convolution import ConvNormAct


class SpatialAttention(nn.Module):
    """在每张特征图的空间位置之间计算多头自注意力。"""

    def __init__(self, channels: int, heads: int) -> None:
        """按头数拆分通道，Q 和 K 的每头宽度为 V 的一半。"""
        super().__init__()
        self.heads = heads
        self.value_width = channels // heads
        self.key_width = self.value_width // 2
        projection_width = heads * (2 * self.key_width + self.value_width)
        self.qkv = ConvNormAct(channels, projection_width, activation=False)
        self.position = ConvNormAct(channels, channels, 3, groups=channels, activation=False)
        self.project = ConvNormAct(channels, channels, activation=False)

    def forward(self, features: Tensor) -> Tensor:
        """在展平的空间位置间计算注意力，再还原为 BCHW 特征。"""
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
        # 位置分支对 V 的二维特征做深度卷积，在输出投影前补回局部信息。
        return self.project(attended_map + self.position(value_map))


class AttentionBlock(nn.Module):
    """带独立残差连接的空间注意力和卷积前馈块。"""

    def __init__(self, channels: int) -> None:
        """按通道数分配注意力头，并构造通道先扩张再还原的前馈分支。"""
        super().__init__()
        self.attention = SpatialAttention(channels, heads=max(channels // 64, 1))
        self.feed_forward = nn.Sequential(
            ConvNormAct(channels, 2 * channels),
            ConvNormAct(2 * channels, channels, activation=False),
        )

    def forward(self, features: Tensor) -> Tensor:
        """依次应用注意力残差与前馈残差。"""
        features = features + self.attention(features)
        return features + self.feed_forward(features)


class PartialAttention(nn.Module):
    """只对一半通道堆叠注意力，保留其余通道的旁路。"""

    def __init__(self, channels: int, repeats: int) -> None:
        """创建等宽分支，按 `repeats` 个块处理其中一路。"""
        super().__init__()
        self.split = ConvNormAct(channels, channels)
        self.blocks = nn.Sequential(*(AttentionBlock(channels // 2) for _ in range(repeats)))
        self.merge = ConvNormAct(channels, channels)

    def forward(self, features: Tensor) -> Tensor:
        """拼接旁路和注意力分支，再投影到原通道数。"""
        bypass, transformed = self.split(features).chunk(2, dim=1)
        return self.merge(torch.cat((bypass, self.blocks(transformed)), dim=1))
