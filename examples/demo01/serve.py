"""启动 HTTPS 摄像头页面及其本地 YOLO gRPC 服务。"""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import logging
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from gateway import WEB_DIST, create_app
from yolo_hf import ForwardOptimization, PreprocessMode, RunnerMode
from yolo_hf.commands.app import parse_dtype
from yolo_hf.proto import detection_pb2_grpc as rpc
from yolo_hf.serving.grpc_service import MAX_FRAME_BYTES, inference_server, secure_channel
from yolo_hf.serving.loader import load_and_warm_up

app = typer.Typer(add_completion=False)


@app.command()
def serve(
    source: Annotated[str, typer.Argument()] = "./data-bin/models/yolo26n",
    revision: Annotated[str | None, typer.Option(envvar="YOLO_REVISION")] = None,
    trust_remote_code: Annotated[bool, typer.Option("--trust-remote-code", envvar="YOLO_TRUST_REMOTE_CODE")] = False,
    host: Annotated[str, typer.Option(envvar="YOLO_DEMO_HOST")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8443,
    grpc_port: Annotated[int, typer.Option(min=0, max=65535)] = 50051,
    tls: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path("data-bin/demo01/tls"),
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
    """启动单模型摄像头演示。"""
    if not (WEB_DIST / "index.html").is_file():
        raise typer.BadParameter("Run pnpm --dir examples/demo01/web run build first.")
    cert, key, ca = (tls / name for name in ("server.crt", "server.key", "ca.crt"))
    for path in (cert, key, ca):
        if not path.is_file():
            raise typer.BadParameter(f"Missing certificate file: {path}", param_hint="--tls")

    loader = partial(
        load_and_warm_up, source, revision=revision, trust_remote_code=trust_remote_code,
        device=device, dtype=parse_dtype(precision),
        image_size=image_size, cpu_threads=cpu_threads, runner=runner, preprocess=preprocess,
        forward_optimization=forward_optimization,
    )

    @asynccontextmanager
    async def lifespan(_app):
        async with inference_server(loader, bind=f"127.0.0.1:{grpc_port}", cert=cert, key=key) as bound:
            async with secure_channel(f"127.0.0.1:{bound}", ca) as channel:
                yield {"detection": rpc.DetectionServiceStub(channel)}

    web = uvicorn.Server(uvicorn.Config(
        create_app(lifespan), host=host, port=port,
        ssl_certfile=str(cert), ssl_keyfile=str(key),
        ws="websockets", ws_max_size=MAX_FRAME_BYTES, ws_max_queue=1,
        timeout_graceful_shutdown=3, access_log=False,
    ))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    asyncio.run(web.serve())


if __name__ == "__main__":
    app()
