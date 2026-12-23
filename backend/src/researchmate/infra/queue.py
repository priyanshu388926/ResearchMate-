"""A job queue on Redis Streams with at-least-once delivery.

A job stays pending until its worker acknowledges it. Workers renew their claim while they
work, so a job whose worker died becomes idle and is handed to another one.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import ResponseError

_MARKER_TTL_SECONDS = 600


@dataclass(frozen=True)
class Delivery:
    message_id: str
    job_id: UUID


class JobQueue:
    def __init__(self, redis: Redis, *, prefix: str, name: str, reclaim_seconds: float) -> None:
        self._redis = redis
        self._stream = f"{prefix}:queue:{name}"
        self._group = "workers"
        self._reclaim_ms = int(reclaim_seconds * 1000)

    async def setup(self) -> None:
        try:
            await self._redis.xgroup_create(self._stream, self._group, id="0", mkstream=True)
        except ResponseError as error:
            if "BUSYGROUP" not in str(error):
                raise

    def _marker(self, job_id: UUID) -> str:
        return f"{self._stream}:queued:{job_id}"

    async def enqueue(self, job_id: UUID) -> None:
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(self._marker(job_id), 1, ex=_MARKER_TTL_SECONDS)
            pipe.xadd(self._stream, {"job_id": str(job_id)})
            await pipe.execute()

    async def is_marked(self, job_id: UUID) -> bool:
        """True if the job was queued or worked on recently, so it needs no re-queueing."""
        return bool(await self._redis.exists(self._marker(job_id)))

    async def next(self, consumer: str, block_ms: int) -> Delivery | None:
        """Return an abandoned job if there is one, otherwise wait for a new job."""
        claimed = await self._redis.xautoclaim(
            self._stream, self._group, consumer, self._reclaim_ms, start_id="0-0", count=1
        )
        messages = claimed[1]
        if not messages:
            batches = await self._redis.xreadgroup(
                self._group, consumer, {self._stream: ">"}, count=1, block=block_ms
            )
            if not batches:
                return None
            # RESP2 returns [[stream, messages]]; RESP3 returns {stream: [messages]}.
            messages = (
                next(iter(batches.values()))[0] if isinstance(batches, dict) else batches[0][1]
            )
        message_id, fields = messages[0]
        return Delivery(message_id.decode(), UUID(fields[b"job_id"].decode()))

    async def acknowledge(self, delivery: Delivery) -> None:
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.xack(self._stream, self._group, delivery.message_id)
            pipe.xdel(self._stream, delivery.message_id)
            pipe.delete(self._marker(delivery.job_id))
            await pipe.execute()

    @asynccontextmanager
    async def keep_claimed(self, delivery: Delivery, consumer: str) -> AsyncIterator[None]:
        async def renew() -> None:
            while True:
                await asyncio.sleep(self._reclaim_ms / 3000)
                await self._redis.xclaim(
                    self._stream, self._group, consumer, 0, [delivery.message_id], justid=True
                )
                await self._redis.set(self._marker(delivery.job_id), 1, ex=_MARKER_TTL_SECONDS)

        task = asyncio.create_task(renew())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
