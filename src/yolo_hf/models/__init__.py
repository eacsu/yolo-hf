"""模型架构注册及检测头语义。"""

from dataclasses import dataclass

from torch import nn

from .yolo26 import Yolo26


@dataclass(frozen=True)
class Architecture:
    model: type[nn.Module]
    variants: str
    bins: int
    one_to_one: bool
    text_prompts: bool = False


ARCHITECTURES = {
    "yolo26": Architecture(Yolo26, "nsmlx", bins=1, one_to_one=True),
}
