"""测量同一权重的原始前向、BN 折叠和手写 Triton 前向。"""

from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Annotated

import numpy as np
from PIL import Image
import torch
from torch.profiler import ProfilerActivity, profile
import typer

from benchmark import summarize
from profile_forward import convolution_profiles, kernel_family
from yolo_hf import Detector, PreprocessMode, RunnerMode
from yolo_hf.detector import Detection, DetectionOptions
from yolo_hf.runtime import Runtime, RuntimeConfig
from yolo_hf.runtime.forward import ForwardPlan, fold_conv_norm
from yolo_hf.weights import ModelConfig, load_model

app = typer.Typer()
TILE_OPTIONS = ((32, 32, 32), (64, 32, 32), (64, 64, 32))


def build_detector(bundle: Path, device: torch.device, plan: ForwardPlan | None) -> Detector:
    model_config = ModelConfig.load(bundle)
    runtime_config = RuntimeConfig(device, torch.float16, RunnerMode.REDUCE_OVERHEAD, PreprocessMode.TRITON)
    runtime = Runtime(load_model(bundle, model_config), runtime_config, bundle, 640, forward_plan=plan)
    return Detector(model_config, runtime, 640)


def get_prompts(detector: Detector) -> tuple[str, ...]:
    return ("person", "bus") if detector.config.specification.text_prompts else ()


def graph_time(operation) -> float:
    for _ in range(5):
        operation()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(24):
            operation()
    timings = []
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    for _ in range(7):
        events[0].record()
        for _ in range(5):
            graph.replay()
        events[1].record()
        events[1].synchronize()
        timings.append(events[0].elapsed_time(events[1]) / 120 * 1000)
    return median(timings)


@torch.inference_mode()
def select_pointwise(bundle: Path, device: torch.device) -> tuple[ForwardPlan, list[dict]]:
    from yolo_hf.models.blocks.triton_pointwise import TritonPointwise

    model = load_model(bundle, ModelConfig.load(bundle)).to(device=device, memory_format=torch.channels_last)
    pixels = torch.zeros((1, 3, 640, 640), device=device).contiguous(memory_format=torch.channels_last)
    profiles = [item for item in convolution_profiles(model, pixels)
                if item["kernel"] == [1, 1] and item["stride"] == [1, 1] and item["groups"] == 1
                and item["silu"] and item["shape"][-1] >= 80 and item["channels_last"]]
    names_by_shape = defaultdict(list)
    for layer in profiles:
        shape = (*layer["shape"], layer["output_channels"])
        names_by_shape[shape].append(layer["name"])
    selected = {}
    reports = []
    generator = torch.Generator(device=device).manual_seed(0)
    for shape, layer_names in names_by_shape.items():
        blocks = [model.get_submodule(name) for name in layer_names]
        example = torch.randn(shape[:-1], device=device, dtype=torch.float16, generator=generator)
        example = example.contiguous(memory_format=torch.channels_last)
        for block in blocks:
            fold_conv_norm(block)
            block.half()
        references = [block(example) for block in blocks]
        baseline = graph_time(lambda: blocks[0](example))
        candidates = []
        for tiles in TILE_OPTIONS:
            custom_blocks = [TritonPointwise(block, tiles) for block in blocks]
            matching_layers = [
                name for name, custom, reference in zip(layer_names, custom_blocks, references, strict=True)
                if torch.allclose(custom(example), reference, atol=0.004, rtol=0.002)
            ]
            candidates.append({
                "tiles": tiles, "microseconds": graph_time(lambda: custom_blocks[0](example)),
                "matching_layers": matching_layers,
            })
        for candidate in sorted(candidates, key=lambda item: item["microseconds"]):
            if candidate["microseconds"] <= baseline * 0.95:
                for name in candidate["matching_layers"]:
                    selected.setdefault(name, candidate["tiles"])
        reports.append({
            "shape": shape, "names": layer_names, "repetitions": len(layer_names),
            "torch_us": baseline, "candidates": candidates,
            "selected": {name: selected[name] for name in layer_names if name in selected},
        })
    return ForwardPlan(selected), reports


@torch.inference_mode()
def measure(detector: Detector, pictures: list[np.ndarray], frames: int) -> dict:
    prepared = detector.prepare_options(DetectionOptions(prompts=get_prompts(detector)))
    runtime = detector.runtime
    pixels = [runtime.prepare_image(picture, 640)[0] for picture in pictures]
    device = pixels[0].device
    with torch.cuda.device(device):
        for index in range(50):
            detector.predict_prepared(pictures[index % len(pictures)], prepared)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        forward = []
        predict = []
        for index in range(frames):
            before.record()
            runtime.forward(pixels[index % len(pictures)], prepared.vectors)
            after.record()
            after.synchronize()
            forward.append(before.elapsed_time(after))
        for index in range(frames):
            started = perf_counter()
            detector.predict_prepared(pictures[index % len(pictures)], prepared)
            predict.append((perf_counter() - started) * 1000)
        peak = torch.cuda.max_memory_allocated(device)
    return {"forward_ms": forward, "predict_ms": predict, "peak_allocated_bytes": peak}


@torch.inference_mode()
def profile_replay(detector: Detector, picture: np.ndarray) -> dict:
    runtime = detector.runtime
    pixels, _ = runtime.prepare_image(picture, 640)
    options = detector.prepare_options(DetectionOptions(prompts=get_prompts(detector)))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(12):
            runtime.forward(pixels, options.vectors)
        torch.cuda.synchronize(pixels.device)
    durations = defaultdict(float)
    graph_launches = 0
    custom_calls = 0
    for item in trace.events():
        if "cudagraphlaunch" in item.name.lower():
            graph_launches += 1
        if item.device_type == torch.autograd.DeviceType.CUDA:
            durations[kernel_family(item.name)] += item.time_range.elapsed_us() / 12
            if "_pointwise_silu" in item.name:
                custom_calls += 1
    return {
        "graph_launches": graph_launches, "pointwise_kernels_per_frame": custom_calls / 12,
        "kernel_microseconds_per_frame": dict(durations),
    }


def load_pictures(paths: list[Path]) -> list[np.ndarray]:
    pictures = []
    for path in paths:
        with Image.open(path) as image:
            pictures.append(np.array(image.convert("RGB")))
    return pictures + [np.zeros((433, 271, 3), dtype=np.uint8)]


def overlap(first: Detection, second: Detection) -> float:
    left, top, right, bottom = first.xyxy
    other_left, other_top, other_right, other_bottom = second.xyxy
    intersection = max(0, min(right, other_right) - max(left, other_left)) * max(
        0, min(bottom, other_bottom) - max(top, other_top),
    )
    if intersection == 0:
        return 0.0
    union = (right - left) * (bottom - top) + (other_right - other_left) * (other_bottom - other_top) - intersection
    return intersection / union


def detection_drift(reference: list[list[Detection]], candidate: list[list[Detection]]) -> dict:
    box_errors = []
    score_errors = []
    unmatched_reference = unmatched_candidate = 0
    for baseline_rows, candidate_rows in zip(reference, candidate, strict=True):
        remaining = list(candidate_rows)
        for baseline in baseline_rows:
            best = max(
                ((overlap(baseline, row), index) for index, row in enumerate(remaining)
                 if row.class_id == baseline.class_id),
                default=(0.0, -1),
            )
            if best[0] < 0.5:
                unmatched_reference += 1
                continue
            row = remaining.pop(best[1])
            box_errors.append(max(abs(left - right) for left, right in zip(row.xyxy, baseline.xyxy, strict=True)))
            score_errors.append(abs(row.score - baseline.score))
        unmatched_candidate += len(remaining)
    return {
        "matched": len(box_errors), "unmatched_reference": unmatched_reference,
        "unmatched_candidate": unmatched_candidate, "max_box_error_px": max(box_errors, default=None),
        "max_score_error": max(score_errors, default=None),
    }


def configure() -> None:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@app.command()
def benchmark_forward(
    bundle: Annotated[Path, typer.Argument()],
    images: Annotated[list[Path], typer.Argument()],
    output: Annotated[Path, typer.Option()],
    device: Annotated[str, typer.Option()] = "cuda:0",
    frames: Annotated[int, typer.Option(min=1)] = 300,
    pointwise_plan: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
):
    configure()
    device = torch.device(device)
    output.mkdir(parents=True, exist_ok=True)
    if pointwise_plan is None:
        with torch.cuda.device(device):
            plan, micro = select_pointwise(bundle, device)
        (output / f"{bundle.name}-micro.json").write_text(json.dumps(micro, indent=2) + "\n")
    else:
        data = json.loads(pointwise_plan.read_text(encoding="utf-8"))
        plan = ForwardPlan({name: tuple(tiles) for name, tiles in data["pointwise"].items()})
    (output / f"{bundle.name}-plan.json").write_text(json.dumps(asdict(plan), indent=2) + "\n")
    plans = {"off": None, "fold-bn": ForwardPlan()}
    if plan.pointwise:
        plans["triton"] = plan

    pictures = load_pictures(images)
    results = {name: [] for name in plans}
    detectors = {name: build_detector(bundle, device, configured) for name, configured in plans.items()}
    # 每轮旋转执行顺序，减少顺序与显卡频率对比较的影响。
    names = tuple(detectors)
    for index in range(3):
        for name in (*names[index % len(names):], *names[:index % len(names)]):
            results[name].append(measure(detectors[name], pictures, frames))
    predictions = {
        name: [detector.predict(picture, prompts=get_prompts(detector)) for picture in pictures]
        for name, detector in detectors.items()
    }
    summary = {}
    for name, runs in results.items():
        runner = detectors[name].runtime.runner
        summary[name] = {
            "forward": summarize([value for run in runs for value in run["forward_ms"]]),
            "predict": summarize([value for run in runs for value in run["predict_ms"]]),
            "corresident_peak_mib": max(run["peak_allocated_bytes"] for run in runs) / 2**20,
            "compile_ms": runner.compile_ms, "hits": runner.hits, "fallbacks": runner.fallbacks,
            "replay": profile_replay(detectors[name], pictures[0]),
            "sample_drift": detection_drift(predictions["off"], predictions[name]),
        }
    (output / f"{bundle.name}-perf.json").write_text(json.dumps({
        "model": bundle.name, "frames": frames, "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "summary": summary, "rounds": results,
    }, indent=2) + "\n")
    typer.echo(f"{bundle.name}: {summary}")


if __name__ == "__main__":
    app()
