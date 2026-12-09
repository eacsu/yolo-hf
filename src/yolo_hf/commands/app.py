"""YOLO-HF 命令入口。"""

from dataclasses import asdict
import json
import logging
from pathlib import Path
from typing import Annotated

from PIL import Image
import torch
import typer

from yolo_hf import Detector

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """YOLO-HF 目标检测工具。"""


@app.command()
def predict(
    source: Annotated[str, typer.Argument(help="模型目录或 Hugging Face 仓库 ID。")],
    image: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    device: Annotated[str, typer.Option(envvar="YOLO_DEVICE")] = "cpu",
    precision: Annotated[str, typer.Option(envvar="YOLO_PRECISION")] = "float32",
    image_size: Annotated[int, typer.Option(envvar="YOLO_IMAGE_SIZE")] = 640,
    confidence: Annotated[float, typer.Option(min=0, max=1)] = 0.25,
    classes: Annotated[list[str] | None, typer.Option("--class")] = None,
    prompts: Annotated[list[str] | None, typer.Option("--prompt")] = None,
) -> None:
    """检测单张图片并输出 JSON。"""
    detector = Detector.from_pretrained(source, device=device, dtype=parse_dtype(precision), image_size=image_size)
    with Image.open(image) as pixels:
        results = detector.predict(pixels, confidence=confidence, classes=classes or (), prompts=prompts or ())
    typer.echo(json.dumps([asdict(detection) for detection in results], ensure_ascii=False))


def parse_dtype(value: str) -> torch.dtype:
    if value == "float32":
        return torch.float32
    if value == "float16":
        return torch.float16
    raise typer.BadParameter("Expected float32 or float16.", param_hint="precision")


if __name__ == "__main__":
    app()
