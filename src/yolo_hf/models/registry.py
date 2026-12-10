"""模型架构注册及检测头语义。"""

from collections.abc import Mapping
from dataclasses import dataclass

from torch import nn

from .yolo11 import Yolo11, Yolo11L, Yolo11M, Yolo11N, Yolo11S, Yolo11X
from .yolo26 import Yolo26, Yolo26L, Yolo26M, Yolo26N, Yolo26S, Yolo26X
from .yoloe import YoloE26, YoloE26L, YoloE26M, YoloE26N, YoloE26S, YoloE26X
from .yolov8 import YoloV8, YoloV8L, YoloV8M, YoloV8N, YoloV8S, YoloV8X
from .yolov10 import YoloV10, YoloV10B, YoloV10L, YoloV10M, YoloV10N, YoloV10S, YoloV10X


@dataclass(frozen=True)
class Architecture:
    """家族的模型类型、官方变体及后处理所需的检测头语义。"""

    base_model: type[nn.Module]
    variants: Mapping[str, type[nn.Module]]
    bins: int
    one_to_one: bool
    text_prompts: bool = False

    def instantiate(self, model_class: type[nn.Module], *, classes: int) -> nn.Module:
        """实例化已选定的模型类。文本提示模型在推理时确定类别。"""
        return model_class() if self.text_prompts else model_class(classes=classes)


ARCHITECTURES = {
    "yolov8": Architecture(
        YoloV8, {"n": YoloV8N, "s": YoloV8S, "m": YoloV8M, "l": YoloV8L, "x": YoloV8X},
        bins=16, one_to_one=False,
    ),
    "yolo11": Architecture(
        Yolo11, {"n": Yolo11N, "s": Yolo11S, "m": Yolo11M, "l": Yolo11L, "x": Yolo11X},
        bins=16, one_to_one=False,
    ),
    "yolov10": Architecture(
        YoloV10, {"n": YoloV10N, "s": YoloV10S, "m": YoloV10M, "b": YoloV10B, "l": YoloV10L, "x": YoloV10X},
        bins=16, one_to_one=True,
    ),
    "yoloe-26": Architecture(
        YoloE26, {"n": YoloE26N, "s": YoloE26S, "m": YoloE26M, "l": YoloE26L, "x": YoloE26X},
        bins=1, one_to_one=True, text_prompts=True,
    ),
    "yolo26": Architecture(
        Yolo26, {"n": Yolo26N, "s": Yolo26S, "m": Yolo26M, "l": Yolo26L, "x": Yolo26X},
        bins=1, one_to_one=True,
    ),
}
