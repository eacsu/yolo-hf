"""服务 Worker 启动时在设备所有者线程内加载及预热模型。"""

from pathlib import Path

import numpy as np
import torch

from yolo_hf import Detector, ForwardOptimization, PreprocessMode, RunnerMode


def load_and_warm_up(
    source: str | Path, *, device: str, dtype: torch.dtype, image_size: int, cpu_threads: int,
    revision: str | None = None, trust_remote_code: bool = False,
    runner: RunnerMode = RunnerMode.EAGER,
    preprocess: PreprocessMode = PreprocessMode.TORCH,
    forward_optimization: ForwardOptimization = ForwardOptimization.OFF,
) -> Detector:
    torch.set_num_threads(cpu_threads)
    detector = Detector.from_pretrained(
        source, revision=revision, trust_remote_code=trust_remote_code,
        device=device, dtype=dtype, image_size=image_size, runner=runner, preprocess=preprocess,
        forward_optimization=forward_optimization,
    )
    prompts = ("person",) if detector.config.specification.text_prompts else ()
    detector.predict(np.zeros((image_size, image_size, 3), dtype=np.uint8), prompts=prompts)
    return detector
