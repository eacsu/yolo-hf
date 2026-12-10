"""YOLO-HF 命令入口。"""

import asyncio
from dataclasses import asdict
from functools import partial
import json
import logging
from pathlib import Path
import signal
from typing import Annotated

from PIL import Image
import torch
import typer

from yolo_hf import Detector, ForwardOptimization, PreprocessMode, RunnerMode

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """YOLO-HF 目标检测工具。"""


@app.command()
def predict(
    source: Annotated[str, typer.Argument(help="模型目录或 Hugging Face 仓库 ID。")],
    image: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    revision: Annotated[str | None, typer.Option(envvar="YOLO_REVISION")] = None,
    trust_remote_code: Annotated[bool, typer.Option("--trust-remote-code", envvar="YOLO_TRUST_REMOTE_CODE")] = False,
    device: Annotated[str, typer.Option(envvar="YOLO_DEVICE")] = "cpu",
    precision: Annotated[str, typer.Option(envvar="YOLO_PRECISION")] = "float32",
    image_size: Annotated[int, typer.Option(envvar="YOLO_IMAGE_SIZE")] = 640,
    runner: Annotated[RunnerMode, typer.Option(envvar="YOLO_RUNNER")] = RunnerMode.EAGER,
    preprocess: Annotated[PreprocessMode, typer.Option(envvar="YOLO_PREPROCESS")] = PreprocessMode.TORCH,
    forward_optimization: Annotated[
        ForwardOptimization, typer.Option(envvar="YOLO_FORWARD_OPTIMIZATION"),
    ] = ForwardOptimization.OFF,
    cpu_threads: Annotated[int, typer.Option(min=1, envvar="YOLO_CPU_THREADS")] = 4,
    confidence: Annotated[float, typer.Option(min=0, max=1)] = 0.25,
    classes: Annotated[list[str] | None, typer.Option("--class")] = None,
    prompts: Annotated[list[str] | None, typer.Option("--prompt")] = None,
) -> None:
    """检测单张图片并输出 JSON。"""
    torch.set_num_threads(cpu_threads)
    detector = Detector.from_pretrained(
        source, revision=revision, trust_remote_code=trust_remote_code, device=device, dtype=parse_dtype(precision),
        image_size=image_size, runner=runner, preprocess=preprocess,
        forward_optimization=forward_optimization,
    )
    with Image.open(image) as pixels:
        results = detector.predict(pixels, confidence=confidence, classes=classes or (), prompts=prompts or ())
    typer.echo(json.dumps([asdict(detection) for detection in results], ensure_ascii=False))



@app.command()
def serve(
    source: Annotated[str, typer.Argument()],
    cert: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    key: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    revision: Annotated[str | None, typer.Option(envvar="YOLO_REVISION")] = None,
    trust_remote_code: Annotated[bool, typer.Option("--trust-remote-code", envvar="YOLO_TRUST_REMOTE_CODE")] = False,
    bind: Annotated[str, typer.Option(envvar="YOLO_GRPC_BIND")] = "127.0.0.1:50051",
    device: Annotated[str, typer.Option(envvar="YOLO_DEVICE")] = "cpu",
    precision: Annotated[str, typer.Option(envvar="YOLO_PRECISION")] = "float32",
    image_size: Annotated[int, typer.Option(envvar="YOLO_IMAGE_SIZE")] = 640,
    runner: Annotated[RunnerMode, typer.Option(envvar="YOLO_RUNNER")] = RunnerMode.EAGER,
    preprocess: Annotated[PreprocessMode, typer.Option(envvar="YOLO_PREPROCESS")] = PreprocessMode.TORCH,
    forward_optimization: Annotated[
        ForwardOptimization, typer.Option(envvar="YOLO_FORWARD_OPTIMIZATION"),
    ] = ForwardOptimization.OFF,
    cpu_threads: Annotated[int, typer.Option(min=1, envvar="YOLO_CPU_THREADS")] = 4,
) -> None:
    """运行带 TLS 的目标检测 gRPC 服务。"""
    try:
        from yolo_hf.serving.grpc_service import inference_server
    except ModuleNotFoundError as exc:
        if exc.name in {"grpc", "google"}:
            raise typer.BadParameter("Run poetry install --extras grpc first.") from exc
        raise
    from yolo_hf.serving.loader import load_and_warm_up

    loader = partial(
        load_and_warm_up, source, revision=revision, trust_remote_code=trust_remote_code,
        device=device, dtype=parse_dtype(precision),
        image_size=image_size, cpu_threads=cpu_threads, runner=runner, preprocess=preprocess,
        forward_optimization=forward_optimization,
    )

    async def run() -> None:
        stopping = asyncio.Event()
        loop = asyncio.get_running_loop()
        registered = []
        for name in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(name, stopping.set)
            except NotImplementedError:
                break
            registered.append(name)
        try:
            async with inference_server(loader, bind=bind, cert=cert, key=key):
                await stopping.wait()
        finally:
            for name in registered:
                loop.remove_signal_handler(name)

    asyncio.run(run())


def parse_dtype(value: str) -> torch.dtype:
    if value == "float32":
        return torch.float32
    if value == "float16":
        return torch.float16
    if value == "bfloat16":
        return torch.bfloat16
    raise typer.BadParameter("Expected float32, float16 or bfloat16.", param_hint="precision")


if __name__ == "__main__":
    app()
