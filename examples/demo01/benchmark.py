"""在同一台服务主机上测量 YOLO26n 的 TLS gRPC 和浏览器完整链路。"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
from time import monotonic, perf_counter, sleep
from urllib.error import URLError
from urllib.request import urlopen

import grpc
import numpy as np
from playwright.sync_api import sync_playwright

from verify import leaf_key_pin
from yolo_hf.proto import detection_pb2 as pb
from yolo_hf.proto import detection_pb2_grpc as rpc
from yolo_hf.serving.grpc_service import secure_channel

BROWSER_PROBE = """
    window.yoloMeasurements = { captured: 0, frames: [] };
    const draw = CanvasRenderingContext2D.prototype.drawImage;
    CanvasRenderingContext2D.prototype.drawImage = function(source, ...args) {
        if (source instanceof HTMLVideoElement) window.yoloMeasurements.captured = performance.now();
        return draw.call(this, source, ...args);
    };
    const send = WebSocket.prototype.send;
    WebSocket.prototype.send = function(...args) {
        if (!this.yoloMeasured) {
            this.yoloMeasured = true;
            this.addEventListener("message", ({data}) => {
                const message = JSON.parse(data);
                if (message.type !== "frame") return;
                const now = performance.now();
                window.yoloMeasurements.frames.push({
                    latency: now - window.yoloMeasurements.captured,
                    processing: message.processingMs,
                    queue: message.queueMs,
                    timestamp: now,
                });
            });
        }
        return send.apply(this, args);
    };
"""


def summarize(samples: list[float]) -> dict:
    return dict(zip(("p50_ms", "p95_ms", "p99_ms"), map(float, np.percentile(samples, (50, 95, 99)))))


async def grpc_round(target: str, ca: Path, jpeg: bytes, frames: int, warmup: int) -> list[dict]:
    async with secure_channel(target, ca) as channel:
        call = rpc.DetectionServiceStub(channel).StreamDetect(timeout=60)
        await call.write(pb.StreamRequest(options=pb.DetectionOptions(classes=["person"])))
        rows = []
        for frame_id in range(1, frames + warmup + 1):
            started = perf_counter()
            await call.write(pb.StreamRequest(frame=pb.Frame(frame_id=frame_id, jpeg=jpeg)))
            message = await call.read()
            ended = perf_counter()
            if message is grpc.aio.EOF or message.frame_id != frame_id or not message.detections:
                raise RuntimeError(f"Unexpected gRPC result for frame {frame_id}")
            if frame_id > warmup:
                rows.append({"latency": (ended - started) * 1000, "processing": message.processing_ms,
                             "queue": message.queue_ms, "timestamp": ended * 1000})
        await call.done_writing()
        if await call.read() is not grpc.aio.EOF:
            raise RuntimeError("Unexpected response after client half-close")
        return rows


def browser_round(
    url: str, certificate: Path, fixture: Path, frames: int, warmup: int, chromium: str,
) -> list[dict]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chromium, args=[
            "--no-proxy-server", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-video-capture={fixture.resolve()}",
            f"--ignore-certificate-errors-spki-list={leaf_key_pin(certificate)}",
        ])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.add_init_script(BROWSER_PROBE)
        page.goto(url)
        page.get_by_role("button", name="启动摄像头").click()
        page.wait_for_function(
            "count => window.yoloMeasurements.frames.length >= count",
            arg=frames + warmup, timeout=max(30_000, 300 * (frames + warmup)),
        )
        rows = page.evaluate(
            "([start, count]) => window.yoloMeasurements.frames.slice(start, start + count)", [warmup, frames],
        )
        page.get_by_role("button", name="停止摄像头").click()
        browser.close()
        return rows


def wait_for_server(server: subprocess.Popen, url: str, ca: Path) -> None:
    context = ssl.create_default_context(cafile=str(ca))
    deadline = monotonic() + 180
    while monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Demo exited with code {server.returncode}")
        try:
            with urlopen(f"{url}/api/ready", context=context, timeout=1) as response:
                if json.load(response).get("ready"):
                    return
        except (URLError, TimeoutError):
            sleep(0.25)
    raise TimeoutError("Demo startup exceeded 180 seconds")


def write_round(output: Path, rows: list[dict]) -> None:
    duration = rows[-1]["timestamp"] - rows[0]["timestamp"]
    report = {
        "latency": summarize([row["latency"] for row in rows]),
        "grpc_processing": summarize([row["processing"] for row in rows]),
        "grpc_queue": summarize([row["queue"] for row in rows]),
        "fps": (len(rows) - 1) * 1000 / duration if duration > 0 else 0,
        "samples_ms": rows,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{output.stem}: {report['latency']['p50_ms']:.2f} ms, {report['fps']:.1f} FPS", flush=True)


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    url = f"https://127.0.0.1:{args.port}"
    target = f"127.0.0.1:{args.grpc_port}"
    ca = args.tls / "ca.crt"
    jpeg = args.jpeg.read_bytes()
    for mode in args.modes:
        cache = args.output.resolve() / "inductor" / mode
        environment = {
            **os.environ, "OMP_NUM_THREADS": "4", "TORCHINDUCTOR_COMPILE_THREADS": "4",
            "TORCHINDUCTOR_CACHE_DIR": str(cache),
        }
        with (args.output / f"{mode}-server.log").open("w") as log:
            server = subprocess.Popen([
                sys.executable, "examples/demo01/serve.py", "./data-bin/models/yolo26n",
                "--host", "127.0.0.1", "--port", str(args.port), "--grpc-port", str(args.grpc_port),
                "--tls", str(args.tls), "--device", args.device, "--runner", mode,
            ], env=environment, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_for_server(server, url, ca)
                for round_number in range(1, args.rounds + 1):
                    rpc_rows = asyncio.run(grpc_round(target, ca, jpeg, args.frames, 20))
                    write_round(args.output / f"{mode}-grpc-{round_number}.json", rpc_rows)
                    browser_rows = browser_round(
                        url, args.tls / "server.crt", args.video, args.frames, 20, args.chromium,
                    )
                    write_round(args.output / f"{mode}-browser-{round_number}.json", browser_rows)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
                        raise RuntimeError(f"Demo did not shut down after {mode} benchmark")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--jpeg", type=Path, default=Path("data-bin/checkpoints/bus.jpg"))
    parser.add_argument("--tls", type=Path, default=Path("data-bin/demo01/tls"))
    parser.add_argument("--output", type=Path, default=Path("outputs/bench/transport"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chromium", default="/usr/bin/chromium")
    parser.add_argument("--port", type=int, default=18443)
    parser.add_argument("--grpc-port", type=int, default=15051)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--modes", nargs="+", choices=("eager", "compile", "reduce-overhead"),
                        default=("eager", "compile", "reduce-overhead"))
    run(parser.parse_args())
