"""单图目标检测接口。"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .processing import decode_predictions, letterbox, select_detections, validate_size
from .runtime import Runtime, RuntimeConfig
from .weights import ModelConfig, load_model, resolve_bundle


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    score: float
    class_id: int
    label: str


@dataclass(frozen=True)
class DetectionOptions:
    confidence: float = 0.25
    classes: tuple[str, ...] = ()
    prompts: tuple[str, ...] = ()


class Detector:
    def __init__(self, config: ModelConfig, runtime: Runtime, image_size: int) -> None:
        self.config = config
        self.runtime = runtime
        self.image_size = image_size

    @classmethod
    def from_pretrained(
        cls, source: str | Path, *, revision: str | None = None, local_files_only: bool = False,
        device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32, image_size: int = 640,
    ) -> "Detector":
        validate_size(image_size)
        runtime_config = RuntimeConfig(torch.device(device), dtype)
        runtime_config.validate()
        directory = resolve_bundle(source, revision=revision, local_files_only=local_files_only)
        config = ModelConfig.load(directory)
        return cls(config, Runtime(load_model(directory, config), runtime_config), image_size)

    def prepare_options(self, options: DetectionOptions) -> tuple[int, ...]:
        if not 0 <= options.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if options.prompts:
            raise ValueError("This model does not accept text prompts")
        try:
            return tuple(self.config.labels.index(name) for name in options.classes)
        except ValueError as exc:
            raise ValueError(f"Unknown class selection: {options.classes!r}") from exc

    @torch.inference_mode()
    def predict(
        self, image: Image.Image | np.ndarray, *, confidence: float = 0.25,
        classes: Sequence[str] = (), prompts: Sequence[str] = (),
    ) -> list[Detection]:
        options = DetectionOptions(confidence, tuple(classes), tuple(prompts))
        return self.predict_prepared(image, options, self.prepare_options(options))

    @torch.inference_mode()
    def predict_prepared(
        self, image: Image.Image | np.ndarray, options: DetectionOptions, class_ids: tuple[int, ...],
    ) -> list[Detection]:
        pixels, transform = letterbox(image, self.image_size)
        predictions = self.runtime.forward(self.runtime.prepare(pixels))
        specification = self.config.specification
        boxes, scores = decode_predictions(predictions, bins=specification.bins)
        boxes, values, indices = select_detections(
            boxes[0], scores[0], one_to_one=specification.one_to_one,
            confidence=options.confidence, class_ids=class_ids,
        )
        rows = torch.cat((transform.restore(boxes), values[:, None], indices[:, None]), dim=1).tolist()
        return [
            Detection((x1, y1, x2, y2), score, int(index), self.config.labels[int(index)])
            for x1, y1, x2, y2, score, index in rows
        ]
