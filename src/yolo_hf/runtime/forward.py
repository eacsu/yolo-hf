"""用于推理的权重折叠和经过实测的算子替换。"""

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import logging

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from ..models.blocks import ConvNormAct

logger = logging.getLogger(__name__)


class ForwardOptimization(str, Enum):
    OFF = "off"
    FOLD_BN = "fold-bn"


# 对应 docs/forward-optimization.md 中同时通过性能和 COCO 门槛的模型。
FOLD_BN_MODELS = frozenset({("yolo11", "n"), ("yolo26", "n"), ("yoloe-26", "n"), ("yolov10", "n")})


@dataclass(frozen=True)
class ForwardPlan:
    """有优化计划时执行 BN 折叠，并可按层替换 1×1 卷积。"""

    pointwise: dict[str, tuple[int, int, int]] = field(default_factory=dict)


def fold_conv_norm(block: ConvNormAct) -> None:
    """模型仍为 FP32 时将 eval 模式的 BN 参数合入卷积。"""
    block.conv = fuse_conv_bn_eval(block.conv, block.norm)
    block.norm = nn.Identity()


@torch.no_grad()
def prepare_forward_model(model: nn.Module, plan: ForwardPlan) -> nn.Module:
    optimized = deepcopy(model).eval()
    blocks = {name: layer for name, layer in optimized.named_modules() if isinstance(layer, ConvNormAct)}
    for block in blocks.values():
        fold_conv_norm(block)
    if plan.pointwise:
        from ..models.blocks.triton_pointwise import TritonPointwise

        for name, tiles in plan.pointwise.items():
            optimized.set_submodule(name, TritonPointwise(blocks[name], tiles))
    logger.info("Forward optimization: folded batch norms=%d Triton pointwise layers=%d",
                len(blocks), len(plan.pointwise))
    return optimized
