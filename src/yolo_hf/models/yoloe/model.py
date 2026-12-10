"""YOLOE-26 的文本提示与视觉检测头。"""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..blocks import DetectionHead
from ..c3_backbone import C3PyramidBackbone
from ..yolo26 import yolo26_neck
from .text import EMBEDDING_WIDTH


class TextPromptProjection(nn.Module):
    """把文本塔输出适配到视觉检测头使用的嵌入空间。"""

    def __init__(self) -> None:
        """构造门控层与输出投影，适配前后的嵌入宽度相同。"""
        super().__init__()
        width = EMBEDDING_WIDTH
        self.gate = nn.Linear(width, 4 * width)
        self.project = nn.Linear(2 * width, width)

    def forward(self, embeddings: Tensor) -> Tensor:
        """接收形状为 `[P, 512]` 的文本向量，返回归一化后的提示词向量。"""
        gate, content = self.gate(embeddings).chunk(2, dim=-1)
        adapted = embeddings + self.project(F.silu(gate) * content)
        return F.normalize(adapted, dim=-1)


class ImageTextSimilarity(nn.Module):
    """将单个视觉尺度上的位置特征与所有提示词逐一比较。"""

    def __init__(self) -> None:
        """为该尺度创建视觉归一化层与可学习的分数缩放和偏置。"""
        super().__init__()
        self.norm = nn.BatchNorm2d(EMBEDDING_WIDTH, eps=1e-3)
        self.logit_scale = nn.Parameter(torch.empty(()))
        self.bias = nn.Parameter(torch.empty(1))

    def forward(self, image_features: Tensor, prompt_vectors: Tensor) -> Tensor:
        """将 `[B, 512, H, W]` 视觉特征和 `[P, 512]` 提示词转换为 `[B, P, H, W]` logits。"""
        # 每个词向量作为 1×1 卷积核，在特征图每个位置计算相似度。
        filters = prompt_vectors[:, :, None, None]
        return F.conv2d(self.norm(image_features), filters) * self.logit_scale.exp() + self.bias


class YoloE26(nn.Module):
    """以文本提示指定类别的开放词表检测模型。"""

    def __init__(
        self, *, width: float, max_channels: int, repeats: int,
        shallow_block: Callable[[int], nn.Module],
    ) -> None:
        """使用指定通道缩放和融合深度构造视觉网络及提示词投影。

        `shallow_block` 用于主干浅层融合。`repeats` 控制主干和 Neck
        的融合深度。每个检测尺度都有独立的图文相似度模块。
        """
        super().__init__()
        self.width = width
        self.max_channels = max_channels
        self.repeats = repeats
        self.shallow_block = shallow_block

        self.backbone = C3PyramidBackbone(
            width=self.width, max_channels=self.max_channels, repeats=self.repeats,
            shallow_block=self.shallow_block, pool_shortcut=True,
        )
        self.neck = yolo26_neck(self.backbone, repeats=self.repeats)
        _, middle, low = self.backbone.pyramid_channels
        channels = self.backbone.small_channels, middle, low
        # 分类分支输出每个位置的视觉嵌入，提示词数量在打分时才确定。
        self.head = DetectionHead(
            channels, EMBEDDING_WIDTH, bins=1, depthwise=True,
            class_hidden_width=max(channels[0], 80),
        )
        self.similarity = nn.ModuleList(ImageTextSimilarity() for _ in channels)
        self.prompt_projection = TextPromptProjection()

    def forward(self, image: Tensor) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """按 P3、P4、P5 返回边距和视觉嵌入，供 `score_prompts` 复用。"""
        pyramid = self.backbone(image)
        fused = self.neck(pyramid)
        return self.head(fused)

    def score_prompts(
        self, predictions: tuple[tuple[Tensor, ...], tuple[Tensor, ...]], prompt_vectors: Tensor,
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """用 `[P, 512]` 的提示词向量评分，返回原边距与 `P` 通道的分类 logits。"""
        boxes, image_features = predictions
        vectors = F.normalize(prompt_vectors, dim=-1)
        scores = tuple(score(level, vectors) for score, level in zip(self.similarity, image_features))
        return boxes, scores
