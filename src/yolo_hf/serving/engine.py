"""单一设备线程与异步服务之间的有界工作队列。"""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from time import monotonic
from typing import Any, TypeVar

from yolo_hf import Detector

T = TypeVar("T")


class Overloaded(Exception):
    pass


class Unavailable(Exception):
    pass


@dataclass
class Job:
    operation: Callable[[Detector], Any]
    result: asyncio.Future
    submitted: float
    deadline: float


class DetectionEngine:
    def __init__(self, capacity: int = 8) -> None:
        self._queue: asyncio.Queue[Job | None] = asyncio.Queue(maxsize=capacity)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-device")
        self._consumer: asyncio.Task | None = None
        self._detector: Detector | None = None
        self.ready = False
        self.model_name = ""
        self.rejected = 0
        self.expired = 0
        self.processed = 0

    @property
    def queued(self) -> int:
        return self._queue.qsize()

    async def start(self, loader: Callable[[], Detector]) -> None:
        loop = asyncio.get_running_loop()
        try:
            self._detector = await loop.run_in_executor(self._executor, loader)
        except BaseException:
            self._executor.shutdown(wait=True, cancel_futures=True)
            raise
        self.model_name = self._detector.config.architecture + self._detector.config.variant
        self._consumer = asyncio.create_task(self._consume())
        self.ready = True

    async def submit(self, operation: Callable[[Detector], T], *, timeout: float) -> tuple[T, float]:
        if not self.ready:
            raise Unavailable("Inference worker is unavailable")
        if timeout <= 0:
            self.expired += 1
            raise TimeoutError("Frame deadline expired")
        result = asyncio.get_running_loop().create_future()
        submitted = monotonic()
        try:
            self._queue.put_nowait(Job(operation, result, submitted, submitted + timeout))
        except asyncio.QueueFull as exc:
            self.rejected += 1
            raise Overloaded("Inference queue is full") from exc
        try:
            return await asyncio.wait_for(result, timeout)
        except (TimeoutError, asyncio.TimeoutError) as exc:
            self.expired += 1
            raise TimeoutError("Inference deadline exceeded") from exc

    async def _consume(self) -> None:
        assert self._detector is not None
        loop = asyncio.get_running_loop()
        while (job := await self._queue.get()) is not None:
            if job.result.done():
                continue
            now = monotonic()
            if now >= job.deadline:
                job.result.set_exception(TimeoutError("Frame expired in the inference queue"))
                continue
            try:
                output = await loop.run_in_executor(self._executor, partial(job.operation, self._detector))
            except Exception as exc:
                if not job.result.done():
                    job.result.set_exception(exc)
            else:
                if job.result.done():
                    continue
                if monotonic() >= job.deadline:
                    job.result.set_exception(TimeoutError("Frame expired during inference"))
                    continue
                self.processed += 1
                job.result.set_result((output, (now - job.submitted) * 1000))

    async def close(self) -> None:
        self.ready = False
        if self._consumer is not None:
            while not self._queue.empty():
                job = self._queue.get_nowait()
                if job is not None and not job.result.done():
                    job.result.set_exception(Unavailable("Inference worker is shutting down"))
            self._queue.put_nowait(None)
            await self._consumer
            await asyncio.get_running_loop().run_in_executor(self._executor, self._release)
            self._consumer = None
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _release(self) -> None:
        self._detector = None
