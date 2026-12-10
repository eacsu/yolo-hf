"""Eager 执行及静态形状的 Torch Inductor 执行。"""

from enum import Enum
import logging
from time import perf_counter

import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)

Predictions = tuple[tuple[Tensor, ...], tuple[Tensor, ...]]


class RunnerMode(str, Enum):
    EAGER = "eager"
    COMPILE = "compile"
    REDUCE_OVERHEAD = "reduce-overhead"


class Runner:
    def __init__(
        self, model: nn.Module, mode: RunnerMode, profile: Tensor | None, *, fallback_model: nn.Module | None = None,
    ) -> None:
        self.model = model
        self.fallback_model = fallback_model if fallback_model is not None else model
        self.mode = mode
        self.profile = None if profile is None else (profile.shape, profile.stride(), profile.dtype, profile.device)
        self.compiled = None
        self.compile_ms: float | None = None
        self.hits = 0
        self.fallbacks = 0

        if profile is not None:
            self._warm_up(profile)

    @torch.inference_mode()
    def _warm_up(self, example: Tensor) -> None:
        mode = "reduce-overhead" if self.mode is RunnerMode.REDUCE_OVERHEAD else "default"
        started = perf_counter()
        self.compiled = torch.compile(self.model, backend="inductor", mode=mode, fullgraph=True, dynamic=False)
        for _ in range(3):
            self._run_compiled(example)
        if example.is_cuda:
            torch.cuda.synchronize(example.device)
        self.compile_ms = (perf_counter() - started) * 1000
        logger.info(
            "Runner ready mode=%s shape=%s dtype=%s device=%s compile_and_warmup_ms=%.1f",
            self.mode.value, tuple(example.shape), example.dtype, example.device, self.compile_ms,
        )

    def _run_compiled(self, image: Tensor) -> Predictions:
        assert self.compiled is not None
        if self.mode is RunnerMode.REDUCE_OVERHEAD:
            torch.compiler.cudagraph_mark_step_begin()
        return self.compiled(image)

    def __call__(self, image: Tensor) -> Predictions:
        if self.compiled is not None:
            signature = (image.shape, image.stride(), image.dtype, image.device)
            if signature == self.profile:
                self.hits += 1
                return self._run_compiled(image)
            if self.fallbacks == 0:
                logger.info("Using eager outside the compiled profile. expected=%s actual=%s", self.profile, signature)
            self.fallbacks += 1
        return self.fallback_model(image)
