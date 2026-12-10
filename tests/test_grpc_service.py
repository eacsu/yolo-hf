import asyncio
from io import BytesIO
from pathlib import Path
import subprocess
from threading import Event
from types import SimpleNamespace

from PIL import Image
import pytest

grpc = pytest.importorskip("grpc")

from yolo_hf.detector import Detection, PreparedOptions
from yolo_hf.proto import detection_pb2 as pb
from yolo_hf.proto import detection_pb2_grpc as rpc
from yolo_hf.serving.engine import DetectionEngine, Overloaded
from yolo_hf.serving.grpc_service import inference_server, secure_channel


class SampleDetector:
    config = SimpleNamespace(architecture="yoloe-26", variant="n")

    def prepare_options(self, options):
        return PreparedOptions(options.confidence, options.prompts or ("person",))

    def predict_prepared(self, image, options):
        return [Detection((0, 0, image.width, image.height), 0.9, 0, options.labels[0])]


def jpeg_image():
    output = BytesIO()
    Image.new("RGB", (96, 54)).save(output, format="JPEG")
    return output.getvalue()


def test_tls_stream_isolation_and_unary(tmp_path):
    tls = tmp_path / "tls"
    generate = Path(__file__).parents[1] / "scripts/create_dev_certificates.sh"
    subprocess.run([generate, "localhost", tls], check=True, capture_output=True)
    jpeg = jpeg_image()

    async def frames(label, start):
        yield pb.StreamRequest(options=pb.DetectionOptions(prompts=[label]))
        for value in range(start, start + 2):
            yield pb.StreamRequest(frame=pb.Frame(frame_id=value, jpeg=jpeg))

    async def exercise():
        async with inference_server(
            SampleDetector, bind="127.0.0.1:0", cert=tls / "server.crt", key=tls / "server.key",
        ) as port:
            async with secure_channel(f"127.0.0.1:{port}", tls / "ca.crt") as channel:
                stub = rpc.DetectionServiceStub(channel)
                readiness = await stub.Ready(pb.ReadyRequest(), timeout=3)
                assert readiness.ready and readiness.model == "yoloe-26n"

                async def collect(label, start):
                    return [item async for item in stub.StreamDetect(frames(label, start), timeout=3)]

                person, bus = await asyncio.gather(collect("person", 1), collect("bus", 20))
                assert [row.frame_id for row in person] == [1, 2]
                assert [row.frame_id for row in bus] == [20, 21]
                assert {row.detections[0].label for row in bus} == {"bus"}
                assert {row.detections[0].label for row in person} == {"person"}

                result = await stub.Detect(pb.DetectRequest(frame=pb.Frame(frame_id=7, jpeg=jpeg)), timeout=3)
                assert (result.width, result.height, result.frame_id) == (96, 54, 7)
                assert result.detections[0].right == 96
                with pytest.raises(grpc.aio.AioRpcError) as bad:
                    await stub.Detect(pb.DetectRequest(frame=pb.Frame(frame_id=8, jpeg=b"bad")), timeout=3)
                assert bad.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                active = stub.StreamDetect()
                await active.write(pb.StreamRequest(options=pb.DetectionOptions(prompts=["person"])))
                await active.write(pb.StreamRequest(frame=pb.Frame(frame_id=1, jpeg=jpeg)))
                assert (await active.read()).frame_id == 1
                active.cancel()
                for _ in range(50):
                    if (await stub.Ready(pb.ReadyRequest(), timeout=1)).active_streams == 0:
                        break
                    await asyncio.sleep(0.01)
                else:
                    pytest.fail("Cancelled stream did not release its slot")

    asyncio.run(exercise())


def test_worker_deadline_discards_queued_frame_and_overload():
    release = Event()
    running = Event()
    ran = Event()

    def blocking(detector):
        running.set()
        if not release.wait(timeout=3):
            raise RuntimeError("Test timed out waiting for release")
        return "done"

    async def exercise():
        engine = DetectionEngine(capacity=1)
        await engine.start(SampleDetector)
        active = asyncio.create_task(engine.submit(blocking, timeout=2))
        try:
            while not running.is_set():
                await asyncio.sleep(0.001)
            queued = asyncio.create_task(engine.submit(lambda detector: ran.set(), timeout=0.05))
            await asyncio.sleep(0)
            with pytest.raises(Overloaded):
                await engine.submit(lambda detector: None, timeout=1)
            with pytest.raises(TimeoutError):
                await queued
            release.set()
            result, _ = await active
            assert result == "done"
            assert not ran.is_set()
            assert (engine.rejected, engine.expired) == (1, 1)
        finally:
            release.set()
            await engine.close()

    asyncio.run(exercise())
