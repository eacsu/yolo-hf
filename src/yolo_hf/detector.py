"""单图目标检测接口。"""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image
import torch
from torch import Tensor

from .processing import decode_predictions, select_detections, validate_size
from .runtime import ForwardOptimization, PreprocessMode, RunnerMode, Runtime, RuntimeConfig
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


@dataclass(frozen=True)
class PreparedOptions:
    confidence: float
    labels: tuple[str, ...]
    class_ids: tuple[int, ...] = ()
    vectors: Tensor | None = None


class Detector:
    def __init__(self, config: ModelConfig, runtime: Runtime, image_size: int) -> None:
        self.config = config
        self.runtime = runtime
        self.image_size = image_size
        # CUDA Graph 重放会复用输出。直到后处理完成，其他调用不能启动下一次重放。
        self._prediction_scope = Lock() if runtime.runner.mode is RunnerMode.REDUCE_OVERHEAD else nullcontext()

    @classmethod
    def from_pretrained(
        cls, source: str | Path, *, revision: str | None = None, local_files_only: bool = False,
        trust_remote_code: bool = False,
        device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32, image_size: int = 640,
        runner: str | RunnerMode = RunnerMode.EAGER, preprocess: str | PreprocessMode = PreprocessMode.TORCH,
        forward_optimization: str | ForwardOptimization = ForwardOptimization.OFF,
    ) -> "Detector":
        validate_size(image_size)
        optimization = ForwardOptimization(forward_optimization)
        runtime_config = RuntimeConfig(torch.device(device), dtype, RunnerMode(runner), PreprocessMode(preprocess))
        runtime_config.validate()
        directory = resolve_bundle(
            source, revision=revision, local_files_only=local_files_only, trust_remote_code=trust_remote_code,
        )
        config = ModelConfig.load(directory)
        forward_plan = runtime_config.forward_plan_for(config, image_size, optimization)
        model = load_model(directory, config, trust_remote_code=trust_remote_code)
        runtime = Runtime(model, runtime_config, directory, image_size, forward_plan=forward_plan)
        return cls(config, runtime, image_size)

    @torch.inference_mode()
    def prepare_options(self, options: DetectionOptions) -> PreparedOptions:
        if not 0 <= options.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.config.specification.text_prompts:
            if options.classes:
                raise ValueError("Use prompts for open-vocabulary models")
            prompts = tuple(prompt.strip() for prompt in options.prompts)
            if not 1 <= len(prompts) <= 64 or any(not prompt or len(prompt) > 256 for prompt in prompts):
                raise ValueError("Expected 1–64 prompts of 1–256 characters each")
            if len(set(prompts)) != len(prompts):
                raise ValueError("Prompts must be unique")
            return PreparedOptions(options.confidence, prompts, vectors=self.runtime.encode_prompts(prompts))
        if options.prompts:
            raise ValueError("This model does not accept text prompts")
        try:
            class_ids = tuple(self.config.labels.index(name) for name in options.classes)
        except ValueError as exc:
            raise ValueError(f"Unknown class selection: {options.classes!r}") from exc
        return PreparedOptions(options.confidence, self.config.labels, class_ids)

    @torch.inference_mode()
    def predict(
        self, image: Image.Image | np.ndarray, *, confidence: float = 0.25,
        classes: Sequence[str] = (), prompts: Sequence[str] = (),
    ) -> list[Detection]:
        options = DetectionOptions(confidence, tuple(classes), tuple(prompts))
        return self.predict_prepared(image, self.prepare_options(options))

    @torch.inference_mode()
    def predict_prepared(self, image: Image.Image | np.ndarray, options: PreparedOptions) -> list[Detection]:
        with self._prediction_scope:
            pixels, transform = self.runtime.prepare_image(image, self.image_size)
            predictions = self.runtime.forward(pixels, options.vectors)
            specification = self.config.specification
            boxes, scores = decode_predictions(predictions, bins=specification.bins)
            boxes, values, indices = select_detections(
                boxes[0], scores[0], one_to_one=specification.one_to_one,
                confidence=options.confidence, class_ids=options.class_ids,
            )
            rows = torch.cat((transform.restore(boxes), values[:, None], indices[:, None]), dim=1).tolist()
            return [
                Detection((x1, y1, x2, y2), score, int(index), options.labels[int(index)])
                for x1, y1, x2, y2, score, index in rows
            ]
