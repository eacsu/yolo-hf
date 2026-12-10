"""yolo.v1 协议适配与 TLS 服务生命周期。"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from io import BytesIO
import logging
from pathlib import Path
from time import monotonic

import grpc
from PIL import Image, UnidentifiedImageError

from yolo_hf import Detector
from yolo_hf.detector import Detection, DetectionOptions, PreparedOptions
from yolo_hf.proto import detection_pb2 as pb
from yolo_hf.proto import detection_pb2_grpc as rpc
from .engine import DetectionEngine, Overloaded, Unavailable

logger = logging.getLogger(__name__)
MAX_FRAME_BYTES = 2 * 1024 * 1024
MAX_STREAMS = 8
MAX_RPC_BYTES = MAX_FRAME_BYTES + 64 * 1024
FRAME_TIMEOUT_SECONDS = 2.0
_TLS_OPTIONS = (
    ("grpc.max_receive_message_length", MAX_RPC_BYTES),
    ("grpc.max_send_message_length", MAX_RPC_BYTES),
)


@dataclass(frozen=True)
class FrameOutput:
    width: int
    height: int
    detections: list[Detection]
    processing_ms: float


def _infer_frame(detector: Detector, jpeg: bytes, options: PreparedOptions) -> FrameOutput:
    started = monotonic()
    try:
        with Image.open(BytesIO(jpeg), formats=("JPEG",)) as image:
            width, height = image.size
            if max(width, height) > 1920 or width * height > 1920 * 1080:
                raise ValueError("Decoded frame exceeds the supported dimensions")
            rgb = image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid JPEG frame") from exc
    detections = detector.predict_prepared(rgb, options)
    return FrameOutput(width, height, detections, (monotonic() - started) * 1000)


def _parse_options(request: pb.DetectionOptions) -> DetectionOptions:
    confidence = request.confidence if request.HasField("confidence") else 0.25
    return DetectionOptions(confidence, tuple(request.classes), tuple(request.prompts))


def _encode_result(frame_id: int, output: FrameOutput, queue_ms: float) -> pb.FrameResult:
    rows = []
    for detection in output.detections:
        left, top, right, bottom = detection.xyxy
        rows.append(pb.Detection(
            left=left, top=top, right=right, bottom=bottom, score=detection.score,
            class_id=detection.class_id, label=detection.label,
        ))
    return pb.FrameResult(
        frame_id=frame_id, width=output.width, height=output.height, detections=rows,
        processing_ms=output.processing_ms, queue_ms=queue_ms,
    )


class DetectionService(rpc.DetectionServiceServicer):
    def __init__(self, engine: DetectionEngine) -> None:
        self.engine = engine
        self.active_streams = 0

    async def _submit(self, operation: Callable, context: grpc.aio.ServicerContext):
        remaining = context.time_remaining()
        timeout = FRAME_TIMEOUT_SECONDS if remaining is None else min(FRAME_TIMEOUT_SECONDS, remaining)
        try:
            return await self.engine.submit(operation, timeout=timeout)
        except ValueError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Overloaded as exc:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
        except Unavailable as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except TimeoutError as exc:
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, str(exc) or "Inference deadline exceeded")
        except Exception:
            logger.exception("Inference worker failed")
            await context.abort(grpc.StatusCode.INTERNAL, "Inference failed")

    async def _validate_frame(self, frame: pb.Frame, context: grpc.aio.ServicerContext) -> None:
        if not frame.jpeg or not frame.frame_id:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Expected a positive frame ID and JPEG data")
        if len(frame.jpeg) > MAX_FRAME_BYTES:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "JPEG frame exceeds 2 MiB")

    async def Detect(self, request: pb.DetectRequest, context: grpc.aio.ServicerContext) -> pb.FrameResult:
        frame = request.frame
        await self._validate_frame(frame, context)
        options = _parse_options(request.options)

        def detect(detector: Detector) -> FrameOutput:
            return _infer_frame(detector, frame.jpeg, detector.prepare_options(options))

        output, queue_ms = await self._submit(detect, context)
        return _encode_result(frame.frame_id, output, queue_ms)

    async def StreamDetect(
        self, requests: AsyncIterator[pb.StreamRequest], context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[pb.FrameResult]:
        if self.active_streams >= MAX_STREAMS:
            self.engine.rejected += 1
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "Too many active detection streams")
        self.active_streams += 1
        try:
            try:
                first = await asyncio.wait_for(anext(requests), 5)
            except StopAsyncIteration:
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Expected stream options")
            except asyncio.TimeoutError:
                await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "Stream options timed out")
            if first.WhichOneof("packet") != "options":
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Expected stream options in the first message")
            options = _parse_options(first.options)
            prepared, _ = await self._submit(lambda detector: detector.prepare_options(options), context)
            previous_id = 0
            while True:
                try:
                    request = await asyncio.wait_for(anext(requests), 30)
                except StopAsyncIteration:
                    return
                except asyncio.TimeoutError:
                    await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "Detection stream was idle")
                if request.WhichOneof("packet") != "frame" or request.frame.frame_id <= previous_id:
                    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Expected increasing frame IDs after options")
                frame = request.frame
                await self._validate_frame(frame, context)
                previous_id = frame.frame_id
                output, queue_ms = await self._submit(partial(_infer_frame, jpeg=frame.jpeg, options=prepared), context)
                yield _encode_result(frame.frame_id, output, queue_ms)
        finally:
            self.active_streams -= 1

    async def Ready(self, request: pb.ReadyRequest, context: grpc.aio.ServicerContext) -> pb.ReadyResponse:
        return pb.ReadyResponse(
            ready=self.engine.ready, model=self.engine.model_name, active_streams=self.active_streams,
            queued=self.engine.queued, rejected=self.engine.rejected, expired=self.engine.expired,
            processed=self.engine.processed,
        )


@asynccontextmanager
async def inference_server(
    loader: Callable[[], Detector], *, bind: str, cert: Path, key: Path,
) -> AsyncIterator[int]:
    credentials = grpc.ssl_server_credentials(((key.read_bytes(), cert.read_bytes()),))
    engine = DetectionEngine()
    server = grpc.aio.server(options=_TLS_OPTIONS, maximum_concurrent_rpcs=32)
    rpc.add_DetectionServiceServicer_to_server(DetectionService(engine), server)
    port = server.add_secure_port(bind, credentials)
    if not port:
        raise RuntimeError(f"Could not bind gRPC to {bind}")
    try:
        await engine.start(loader)
        await server.start()
        logger.info("Detection service ready on %s, model=%s", bind, engine.model_name)
        yield port
    finally:
        await server.stop(grace=3)
        await engine.close()
        logger.info("Detection service stopped. processed=%d rejected=%d expired=%d",
                    engine.processed, engine.rejected, engine.expired)


def secure_channel(target: str, ca_certificate: Path) -> grpc.aio.Channel:
    credentials = grpc.ssl_channel_credentials(root_certificates=ca_certificate.read_bytes())
    return grpc.aio.secure_channel(target, credentials, options=_TLS_OPTIONS)
