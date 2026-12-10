"""浏览器摄像头与原生 gRPC 双向流之间的同源网关。"""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.types import Lifespan
import grpc

from yolo_hf.proto import detection_pb2 as pb
from yolo_hf.proto import detection_pb2_grpc as rpc
from yolo_hf.serving.grpc_service import MAX_FRAME_BYTES, MAX_STREAMS

logger = logging.getLogger(__name__)
WEB_DIST = Path(__file__).with_name("web") / "dist"

_GRPC_ERRORS = {
    grpc.StatusCode.DEADLINE_EXCEEDED: "推理超时，请重试。",
    grpc.StatusCode.RESOURCE_EXHAUSTED: "服务繁忙，请稍后重试。",
    grpc.StatusCode.UNAVAILABLE: "检测服务不可用，请重试。",
    grpc.StatusCode.INVALID_ARGUMENT: "检测服务拒绝了该帧。",
}


def create_app(lifespan: Lifespan[FastAPI]) -> FastAPI:
    if not (WEB_DIST / "index.html").is_file():
        raise RuntimeError("Run pnpm --dir examples/demo01/web run build first.")
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    sessions = 0

    @app.get("/api/ready")
    async def ready(request: Request) -> dict:
        stub: rpc.DetectionServiceStub = request.state.detection
        try:
            status = await stub.Ready(pb.ReadyRequest(), timeout=2)
        except grpc.aio.AioRpcError as exc:
            raise HTTPException(503, "Detection service unavailable") from exc
        if not status.ready:
            raise HTTPException(503, "Detection service warming up")
        return {"ready": True, "model": status.model}

    @app.websocket("/ws")
    async def stream(websocket: WebSocket) -> None:
        nonlocal sessions
        stub: rpc.DetectionServiceStub = websocket.state.detection
        origin = websocket.headers.get("origin")
        host = websocket.headers.get("host")
        if not host or origin != f"https://{host}":
            await websocket.close(code=1008)
            return
        if sessions >= MAX_STREAMS:
            await websocket.accept()
            await websocket.send_json({"type": "error", "message": "摄像头会话已满，请稍后重试。"})
            await websocket.close(code=1013)
            return

        sessions += 1
        call = None
        try:
            await websocket.accept()
            status = await stub.Ready(pb.ReadyRequest(), timeout=2)
            if not status.ready:
                await websocket.send_json({"type": "error", "message": "检测服务正在预热，请重试。"})
                await websocket.close(code=1013)
                return
            call = stub.StreamDetect()
            options = (
                pb.DetectionOptions(prompts=["person"]) if status.model.startswith("yoloe-26")
                else pb.DetectionOptions(classes=["person"])
            )
            await call.write(pb.StreamRequest(options=options))
            await websocket.send_json({"type": "ready", "model": status.model})
            frame_id = 0
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                jpeg = message.get("bytes")
                if not jpeg or len(jpeg) > MAX_FRAME_BYTES:
                    await websocket.send_json({"type": "error", "message": "画面必须是 2 MiB 以内的 JPEG。"})
                    await websocket.close(code=1009)
                    return
                frame_id += 1
                await call.write(pb.StreamRequest(frame=pb.Frame(frame_id=frame_id, jpeg=jpeg)))
                result = await call.read()
                if result is grpc.aio.EOF:
                    await websocket.send_json({"type": "error", "message": "检测流已结束，请重试。"})
                    await websocket.close(code=1011)
                    return
                await websocket.send_json({
                    "type": "frame",
                    "frameId": result.frame_id,
                    "width": result.width,
                    "height": result.height,
                    "processingMs": result.processing_ms,
                    "queueMs": result.queue_ms,
                    "detections": [
                        {"box": [item.left, item.top, item.right, item.bottom],
                         "score": item.score, "label": item.label}
                        for item in result.detections
                    ],
                })
        except WebSocketDisconnect:
            logger.debug("Camera disconnected")
        except grpc.aio.AioRpcError as exc:
            logger.warning("Camera gRPC stream ended with %s", exc.code().name)
            try:
                await websocket.send_json({
                    "type": "error", "message": _GRPC_ERRORS.get(exc.code(), "检测服务出错，请重试。"),
                })
                await websocket.close(code=1011)
            except WebSocketDisconnect:
                pass
        finally:
            if call is not None:
                call.cancel()
            sessions -= 1

    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app
