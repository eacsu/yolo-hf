"""用项目的推理入口比较 YOLO 检测精度对 COCO bbox AP 的影响。"""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
from typing import Annotated

import numpy as np
from PIL import Image
import torch
import typer

from yolo_hf import Detector, PreprocessMode, RunnerMode
from yolo_hf.commands.app import parse_dtype
from yolo_hf.detector import DetectionOptions
from yolo_hf.runtime.forward import ForwardPlan

app = typer.Typer()


@app.command()
def evaluate(
    model: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    images: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    annotations: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    precision: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
    device: Annotated[str, typer.Option()] = "cuda:0",
    runner: Annotated[RunnerMode, typer.Option()] = RunnerMode.REDUCE_OVERHEAD,
    preprocess: Annotated[PreprocessMode, typer.Option()] = PreprocessMode.TRITON,
    forward_plan: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """评估 COCO 实例标注对应的全部图片。"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    dtype = parse_dtype(precision)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ground_truth = COCO(str(annotations))
    image_ids = sorted(ground_truth.getImgIds())
    category_by_name = {item["name"]: item["id"] for item in ground_truth.loadCats(ground_truth.getCatIds())}
    if forward_plan is None:
        detector = Detector.from_pretrained(model, device=device, dtype=dtype, runner=runner, preprocess=preprocess)
    else:
        from benchmark_forward import build_detector

        if dtype != torch.float16 or runner is not RunnerMode.REDUCE_OVERHEAD or preprocess is not PreprocessMode.TRITON:
            raise typer.BadParameter("Forward experiment requires float16, reduce-overhead and triton preprocessing")
        data = json.loads(forward_plan.read_text(encoding="utf-8"))
        detector = build_detector(
            model, torch.device(device), ForwardPlan({key: tuple(value) for key, value in data["pointwise"].items()}),
        )
    prompts = ("person", "bus") if detector.config.specification.text_prompts else ()
    if not prompts and set(detector.config.labels) != category_by_name.keys():
        raise ValueError("Expected a model bundle with the COCO detection vocabulary")

    options = detector.prepare_options(DetectionOptions(confidence=0.001, prompts=prompts))
    predictions = []
    image_counts = {}
    target = torch.device(device)
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)
    started = perf_counter()
    for image in ground_truth.loadImgs(image_ids):
        with Image.open(images / image["file_name"]) as photograph:
            rows = detector.predict_prepared(photograph, options)
        image_id = image["id"]
        for result in rows:
            left, top, right, bottom = result.xyxy
            if right > left and bottom > top:
                predictions.append((
                    image_id, left, top, right - left, bottom - top,
                    result.score, category_by_name[result.label],
                ))
        image_counts[image_id] = [
            sum(result.score > 0.25 for result in rows),
            sum(result.score > 0.25 and result.label == "person" for result in rows),
        ]
    inference_seconds = perf_counter() - started
    peak_mib = torch.cuda.max_memory_allocated(target) / 2**20 if target.type == "cuda" else None

    evaluation = COCOeval(ground_truth, ground_truth.loadRes(np.array(predictions, dtype=np.float64)), "bbox")
    evaluation.params.imgIds = image_ids
    if prompts:
        evaluation.params.catIds = [category_by_name[label] for label in prompts]
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    names = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large")
    metrics = {name: float(value * 100) for name, value in zip(names, evaluation.stats[:6], strict=True)}
    person_index = evaluation.params.catIds.index(category_by_name["person"])
    person_precision = evaluation.eval["precision"][:, :, person_index, 0, -1]
    metrics["person_ap"] = float(person_precision[person_precision >= 0].mean() * 100)

    report = {
        "precision": precision, "images": len(image_ids), "model": model.name,
        "device": torch.cuda.get_device_name(torch.device(device)) if torch.device(device).type == "cuda" else "cpu",
        "runner": runner.value, "preprocess": preprocess.value, "input_size": 640, "tf32": False,
        "torch": torch.__version__, "pycocotools": version("pycocotools"),
        "annotation_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
        "prediction_count": len(predictions), "inference_seconds": inference_seconds,
        "prompts": list(prompts), "peak_allocated_mib": peak_mib,
        "compile_ms": detector.runtime.runner.compile_ms,
        "metrics": metrics, "counts_at_025": image_counts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    app()
