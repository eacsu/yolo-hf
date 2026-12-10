"""使用官方 eager 路径验证已转换的模型包。"""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
from PIL import Image
import torch
import typer

from convert_official import MANIFEST, checked_asset, get_official_checkpoint, load_reference
from yolo_hf.models.yoloe.text import ClipTokenizer
from yolo_hf import Detector
from yolo_hf.models import ARCHITECTURES
from yolo_hf.processing import letterbox

app = typer.Typer()
PROMPT_SETS = (("person",), ("bus", "person"), ("tie", "person", "traffic light"))


def match_rows(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """同分候选允许顺序不同，逐个匹配同类检测框。"""
    assert len(actual) == len(expected), (actual.tolist(), expected.tolist())
    remaining = list(actual.unbind())
    for row in expected:
        candidates = [i for i, result in enumerate(remaining) if result[-1] == row[-1]]
        assert candidates, f"No matching class for {row.tolist()}"
        index = min(candidates, key=lambda i: (remaining[i][:4] - row[:4]).abs().max().item())
        match = remaining.pop(index)
        torch.testing.assert_close(match[:4], row[:4], rtol=0, atol=0.5)
        torch.testing.assert_close(match[4], row[4], rtol=0, atol=0.002)


def official_boxes(reference, image, size: int, device, one_to_one: bool) -> torch.Tensor:
    from ultralytics.utils.nms import non_max_suppression

    pixels, transform = letterbox(image, size)
    output = reference(pixels.to(device))[0]
    if one_to_one:
        rows = output[0][output[0, :, 4] > 0.25]
    else:
        rows = non_max_suppression(output, conf_thres=0.25, iou_thres=0.7, max_det=300)[0]
    return torch.cat((transform.restore(rows[:, :4]), rows[:, 4:6]), dim=1).cpu()


@app.command()
def validate(
    architecture: Annotated[str, typer.Argument()],
    variant: Annotated[str, typer.Argument()],
    images: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False)],
    cache: Annotated[Path, typer.Option()] = Path("data-bin/checkpoints"),
    bundles: Annotated[Path, typer.Option()] = Path("data-bin/models"),
    device: Annotated[str, typer.Option()] = "cpu",
) -> None:
    specification = ARCHITECTURES[architecture]
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        pixels = []
        for path in images:
            with Image.open(path) as picture:
                pixels.append(np.array(picture.convert("RGB")))
        pixels.append(np.zeros((433, 271, 3), dtype=np.uint8))
        if specification.text_prompts:
            weights = json.loads(MANIFEST.read_text(encoding="utf-8"))
            text_path, _ = checked_asset(weights["yoloe-26"], "mobileclip2_b.ts", cache)
            text_reference = torch.jit.load(str(text_path), map_location="cpu").eval()
        else:
            text_reference = None
        for scale in specification.variants if variant == "all" else (variant,):
            checkpoint, _ = get_official_checkpoint(architecture, scale, cache)
            reference = load_reference(checkpoint).to(device)
            if specification.text_prompts:
                reference.model[-1].export = True
            if specification.one_to_one:
                reference.model[-1].end2end = True
            name = checkpoint.stem.removesuffix("-seg")
            prompt_sets = PROMPT_SETS if specification.text_prompts else ((),)
            for size in (640, 320):
                detector = Detector.from_pretrained(bundles / name, device=device, image_size=size)
                for prompts in prompt_sets:
                    if text_reference is not None:
                        tokenizer = ClipTokenizer(bundles / name)
                        tokens = tokenizer(prompts)
                        embeddings = text_reference(tokens).to(device)
                        adapted = reference.model[-1].get_tpe(embeddings.unsqueeze(0))
                        reference.set_classes(list(prompts), adapted)
                    for index, image in enumerate(pixels):
                        expected = official_boxes(reference, image, size, device, specification.one_to_one)
                        detections = detector.predict(image, prompts=prompts)
                        if name == "yolo26n" and size == 640 and index == 0 and images[0].name == "bus.jpg":
                            assert any(row.label == "person" for row in detections)
                        actual = torch.tensor(
                            [(*row.xyxy, row.score, row.class_id) for row in detections],
                        ).reshape(-1, 6)
                        try:
                            match_rows(actual, expected)
                        except AssertionError as exc:
                            raise AssertionError(f"{name} size={size} image={index} prompts={prompts}") from exc
                typer.echo(f"{name} {size} FP32: {len(pixels)} images × {len(prompt_sets)} vocabularies aligned")


if __name__ == "__main__":
    app()
