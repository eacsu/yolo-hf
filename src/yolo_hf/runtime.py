"""模型与设备的执行边界。"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class RuntimeConfig:
    device: torch.device = torch.device("cpu")
    dtype: torch.dtype = torch.float32

    def validate(self) -> None:
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {self.device}")
        if self.dtype not in {torch.float32, torch.float16}:
            raise ValueError(f"Unsupported dtype: {self.dtype}")
        if self.device.type == "cpu" and self.dtype != torch.float32:
            raise ValueError("CPU requires float32")
        if self.device.type == "cuda":
            index = self.device.index
            if not torch.cuda.is_available() or index is not None and index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device is unavailable: {self.device}")


class Runtime:
    def __init__(self, model: nn.Module, config: RuntimeConfig) -> None:
        config.validate()
        self.config = config
        self.model = model.to(device=config.device, dtype=config.dtype).eval()

    def prepare(self, image: Tensor) -> Tensor:
        return image.to(device=self.config.device, dtype=self.config.dtype)

    def forward(self, image: Tensor) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        return self.model(image)
