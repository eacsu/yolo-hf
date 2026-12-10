"""在独立进程对比指定模型的 eager、Inductor 和 CUDA Graph 运行。"""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from typing import Annotated

import numpy as np
from PIL import Image
import torch
import typer

from validate_official import match_rows
from yolo_hf import Detector, PreprocessMode, RunnerMode
from yolo_hf.commands.app import parse_dtype
from yolo_hf.detector import DetectionOptions

app = typer.Typer()


def summarize(samples: list[float]) -> dict:
    p50, p95, p99 = np.percentile(samples, [50, 95, 99])
    return {
        "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
        "fps": float(1000 / np.mean(samples)), "std_ms": float(np.std(samples)),
    }


def detection_rows(detector, image, options) -> torch.Tensor:
    values = detector.predict_prepared(image, options)
    return torch.tensor([(*item.xyxy, item.score, item.class_id) for item in values]).reshape(-1, 6)


def graph_events(detector, example, vectors) -> list[str]:
    if not example.is_cuda or detector.runtime.runner.mode is not RunnerMode.REDUCE_OVERHEAD:
        return []
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as profiler:
        detector.runtime.forward(example, vectors)
        torch.cuda.synchronize(example.device)
    return sorted({event.key for event in profiler.key_averages() if "cudagraphlaunch" in event.key.lower()})


@app.command()
def benchmark(
    model: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    runner: Annotated[RunnerMode, typer.Option()],
    output: Annotated[Path, typer.Option()],
    images: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False)],
    device: Annotated[str, typer.Option()] = "cuda:0",
    precision: Annotated[str, typer.Option()] = "float32",
    size: Annotated[int, typer.Option()] = 640,
    frames: Annotated[int, typer.Option(min=1)] = 300,
    warmup: Annotated[int, typer.Option(min=1)] = 50,
    preprocess: Annotated[PreprocessMode, typer.Option()] = PreprocessMode.TORCH,
    strict_parity: Annotated[bool, typer.Option("--strict-parity/--report-parity")] = True,
    cudnn_tf32: Annotated[bool, typer.Option(help="Allow TF32 in cuDNN convolutions.")] = False,
) -> None:
    dtype = parse_dtype(precision)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = cudnn_tf32
    target = torch.device(device)
    pictures = []
    for image in images:
        with Image.open(image) as photograph:
            pictures.append(np.array(photograph.convert("RGB")))
    pictures.append(np.zeros((433, 271, 3), dtype=np.uint8))
    prompts = ("person", "bus") if model.name.startswith("yoloe-") else ()
    options = DetectionOptions(prompts=prompts)

    started = perf_counter()
    detector = Detector.from_pretrained(
        model, device=target, dtype=dtype, image_size=size, runner=runner, preprocess=preprocess,
    )
    load_ms = (perf_counter() - started) * 1000
    prepared = detector.prepare_options(options)

    started = perf_counter()
    detector.predict_prepared(pictures[0], prepared)
    first_predict_ms = (perf_counter() - started) * 1000
    parity_errors = []
    if runner is not RunnerMode.EAGER or preprocess is not PreprocessMode.TORCH:
        eager = Detector.from_pretrained(model, device=target, dtype=dtype, image_size=size)
        eager_options = eager.prepare_options(options)
        for index, image in enumerate(pictures):
            try:
                match_rows(detection_rows(detector, image, prepared), detection_rows(eager, image, eager_options))
            except AssertionError as exc:
                if strict_parity:
                    raise
                parity_errors.append({"image_index": index, "detail": str(exc)})
        if parity_errors:
            typer.echo(f"Eager parity failed on {len(parity_errors)} of {len(pictures)} images", err=True)
        del eager_options, eager
        if target.type == "cuda":
            torch.cuda.empty_cache()

    with torch.inference_mode():
        inputs = [detector.runtime.prepare_image(image, size)[0] for image in pictures]
        for iteration in range(warmup):
            detector.predict_prepared(pictures[iteration % len(pictures)], prepared)
        cuda = target.type == "cuda"
        if cuda:
            torch.cuda.synchronize(target)
            torch.cuda.reset_peak_memory_stats(target)
            stream = torch.cuda.current_stream(target)
            before = torch.cuda.Event(enable_timing=True)
            after = torch.cuda.Event(enable_timing=True)

        preprocess_samples = []
        for iteration in range(frames):
            image = pictures[iteration % len(pictures)]
            started = perf_counter()
            detector.runtime.prepare_image(image, size)
            if cuda:
                stream.synchronize()
            preprocess_samples.append((perf_counter() - started) * 1000)

        forward_samples = []
        for iteration in range(frames):
            pixels = inputs[iteration % len(inputs)]
            if cuda:
                before.record(stream)
            started = perf_counter()
            detector.runtime.forward(pixels, prepared.vectors)
            if cuda:
                after.record(stream)
                after.synchronize()
                forward_samples.append(before.elapsed_time(after))
            else:
                forward_samples.append((perf_counter() - started) * 1000)

        predict_samples = []
        for iteration in range(frames):
            image = pictures[iteration % len(pictures)]
            started = perf_counter()
            detector.predict_prepared(image, prepared)
            predict_samples.append((perf_counter() - started) * 1000)

        peak = torch.cuda.max_memory_allocated(target) / 2**20 if cuda else None
        peak_reserved = torch.cuda.max_memory_reserved(target) / 2**20 if cuda else None
        observed_graphs = graph_events(detector, inputs[0], prepared.vectors)

    digest = hashlib.sha256()
    with (model / "model.safetensors").open("rb") as weights:
        for chunk in iter(lambda: weights.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    state = detector.runtime.runner
    report = {
        "model": model.name,
        "runner": runner.value,
        "preprocess_backend": preprocess.value,
        "parity_errors": parity_errors,
        "package_source": json.loads((model / "config.json").read_text())["source"],
        "weight_sha256": digest.hexdigest(),
        "environment": {
            "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
            "device": torch.cuda.get_device_name(target) if cuda else platform.processor(),
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "runner_sha256": hashlib.sha256(Path("src/yolo_hf/runtime/runner.py").read_bytes()).hexdigest(),
            "triton": version("triton") if preprocess is PreprocessMode.TRITON else None,
            "dtype": precision, "tf32": cudnn_tf32, "cpu_threads": torch.get_num_threads(),
            "layout": "channels_last" if cuda else "contiguous",
        },
        "profile": [1, 3, size, size],
        "warmup_frames": warmup,
        "images": [str(path) for path in images] + ["black 433 × 271"],
        "prompts": list(prompts),
        "load_ms": load_ms,
        "compile_warmup_ms": state.compile_ms,
        "first_predict_ms": first_predict_ms,
        "graph_launch_events": observed_graphs,
        "compiled_hits": state.hits,
        "shape_fallbacks": state.fallbacks,
        "peak_allocated_mib": peak,
        "peak_reserved_mib": peak_reserved,
        "preprocess": summarize(preprocess_samples),
        "forward": summarize(forward_samples),
        "predict": summarize(predict_samples),
        "samples_ms": {"preprocess": preprocess_samples, "forward": forward_samples, "predict": predict_samples},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    typer.echo(f"{model.name} {runner.value}: model {report['forward']['p50_ms']:.3f} ms, "
               f"detect {report['predict']['p50_ms']:.3f} ms")


if __name__ == "__main__":
    app()
