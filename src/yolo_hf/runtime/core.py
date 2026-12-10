"""模型与设备的执行边界。"""

from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch import Tensor, nn

from ..models.yoloe import YoloE26
from ..models.yoloe.text import ClipTokenizer, MobileClipTextEncoder
from ..weights import ModelConfig
from .forward import FOLD_BN_MODELS, ForwardOptimization, ForwardPlan, prepare_forward_model
from .image import Letterbox, PreprocessMode, letterbox, rgb_tensor
from .runner import Predictions, Runner, RunnerMode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RuntimeConfig:
    device: torch.device = torch.device("cpu")
    dtype: torch.dtype = torch.float32
    runner: RunnerMode = RunnerMode.EAGER
    preprocess: PreprocessMode = PreprocessMode.TORCH

    def validate(self) -> None:
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {self.device}")
        if self.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
            raise ValueError(f"Unsupported dtype: {self.dtype}")
        if self.device.type == "cpu" and self.dtype != torch.float32:
            raise ValueError("CPU requires float32")
        if self.runner is RunnerMode.REDUCE_OVERHEAD and self.device.type != "cuda":
            raise ValueError("reduce-overhead requires CUDA")
        if self.preprocess is PreprocessMode.TRITON and (self.device.type != "cuda" or torch.version.cuda is None):
            raise ValueError("Triton preprocessing requires CUDA")
        if self.device.type == "cuda":
            index = self.device.index
            if not torch.cuda.is_available() or index is not None and index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device is unavailable: {self.device}")
            if self.dtype == torch.bfloat16:
                with torch.cuda.device(self.device):
                    if not torch.cuda.is_bf16_supported(including_emulation=False):
                        raise ValueError(f"CUDA device does not support native bfloat16: {self.device}")
            if self.preprocess is PreprocessMode.TRITON and torch.cuda.get_device_capability(self.device)[0] < 8:
                raise ValueError("Triton preprocessing requires an NVIDIA GPU with compute capability >= 8.0")

    def forward_plan_for(
        self, model: ModelConfig, image_size: int, optimization: ForwardOptimization,
    ) -> ForwardPlan | None:
        if optimization is ForwardOptimization.OFF:
            return None
        if model.remote_model is not None:
            raise ValueError("fold-bn has no validated profile for a custom model bundle")
        if (
            self.device.type != "cuda" or self.dtype != torch.float16 or image_size != 640
            or self.runner is not RunnerMode.REDUCE_OVERHEAD or self.preprocess is not PreprocessMode.TRITON
            or torch.cuda.get_device_name(self.device) != "NVIDIA A100-PCIE-40GB"
        ):
            raise ValueError("fold-bn requires A100 PCIe 40 GB, CUDA FP16, 640, reduce-overhead and Triton preprocessing")
        if (model.architecture, model.variant) not in FOLD_BN_MODELS or (
            not model.specification.text_prompts and len(model.labels) != 80
        ):
            raise ValueError(f"fold-bn has no validated profile for {model.architecture} variant {model.variant}")
        return ForwardPlan()


class Runtime:
    def __init__(
        self, model: nn.Module, config: RuntimeConfig, directory: Path, image_size: int,
        *, forward_plan: ForwardPlan | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self._triton_letterbox = None
        if config.preprocess is PreprocessMode.TRITON:
            try:
                from .triton_letterbox import letterbox_cuda
            except ModuleNotFoundError as exc:
                if exc.name != "triton":
                    raise
                raise RuntimeError("Triton preprocessing requires the Triton package") from exc
            self._triton_letterbox = letterbox_cuda
        self.memory_format = torch.channels_last if config.device.type == "cuda" else torch.contiguous_format
        optimized = prepare_forward_model(model, forward_plan) if forward_plan is not None else None
        self.model = model.to(device=config.device, dtype=config.dtype, memory_format=self.memory_format).eval()
        example = None
        if config.runner is not RunnerMode.EAGER:
            example = self.prepare(torch.zeros((1, 3, image_size, image_size)))
        if optimized is not None:
            optimized.to(device=config.device, dtype=config.dtype, memory_format=self.memory_format)
        self.runner = Runner(
            self.model if optimized is None else optimized, config.runner, example,
            fallback_model=self.model,
        )
        if self._triton_letterbox is not None:
            logger.info("Triton letterbox selected device=%s dtype=%s output_size=%d", config.device, config.dtype, image_size)
        self.text_encoder = None
        self.tokenizer = None
        if isinstance(model, YoloE26):
            encoder = MobileClipTextEncoder()
            encoder.load_state_dict(load_file(directory / "text_encoder.safetensors"), strict=True)
            self.text_encoder = encoder.to(config.device).eval()
            self.tokenizer = ClipTokenizer(directory)

    def prepare(self, image: Tensor) -> Tensor:
        return image.to(
            device=self.config.device, dtype=self.config.dtype, memory_format=self.memory_format,
        ).contiguous(memory_format=self.memory_format)

    def prepare_image(
        self, image: Image.Image | np.ndarray, size: int,
    ) -> tuple[Tensor, Letterbox]:
        if self._triton_letterbox is not None:
            return self._triton_letterbox(rgb_tensor(image), size, self.config.device, self.config.dtype)
        pixels, transform = letterbox(image, size)
        return self.prepare(pixels), transform

    def encode_prompts(self, prompts: tuple[str, ...]) -> Tensor:
        assert self.tokenizer is not None and self.text_encoder is not None
        assert isinstance(self.model, YoloE26)
        tokens = self.tokenizer(prompts).to(self.config.device)
        embeddings = self.text_encoder(tokens).to(self.config.dtype)
        return self.model.prompt_projection(embeddings)

    def forward(
        self, image: Tensor, vectors: Tensor | None = None,
    ) -> Predictions:
        predictions = self.runner(image)
        if vectors is not None:
            assert isinstance(self.model, YoloE26)
            predictions = self.model.score_prompts(predictions, vectors)
        return predictions
