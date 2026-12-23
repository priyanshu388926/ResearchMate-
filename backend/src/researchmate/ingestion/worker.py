"""The background worker: `python -m researchmate.ingestion.worker`."""

import asyncio
import signal
import uuid
from datetime import UTC, datetime, timedelta
from typing import Protocol

import structlog
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.bootstrap import Services, open_services
from researchmate.core.config import get_settings
from researchmate.core.logging import configure_logging
from researchmate.domain.models import DocumentStatus, JobKind, JobStatus
from researchmate.infra.db.models import DocumentRow, IngestionJobRow
from researchmate.infra.queue import Delivery, JobQueue
from researchmate.ingestion.document import ParseError
from researchmate.ingestion.pipeline import ReportStage

log = structlog.get_logger(__name__)

_REQUEUE_INTERVAL_SECONDS = 60


class Pipeline(Protocol):
    async def run(self, document_id: uuid.UUID, report: ReportStage) -> int: ...


class Worker:
    """Runs one kind of job. After a paper becomes searchable, `followed_by` gets a job too."""

    def __init__(
        self,
        engine: AsyncEngine,
        queue: JobQueue,
        pipeline: Pipeline,
        max_attempts: int,
        *,
        kind: JobKind = JobKind.INGEST,
        followed_by: JobQueue | None = None,
    ) -> None:
        self._kind = kind
        self._followed_by = followed_by
        self._engine = engine
        self._queue = queue
        self._pipeline = pipeline
        self._max_attempts = max_attempts
        self._consumer = f"worker-{uuid.uuid4().hex[:8]}"

    async def run(self, stop: asyncio.Event) -> None:
        await self._queue.setup()
        next_requeue = 0.0
        while not stop.is_set():
            now = asyncio.get_running_loop().time()
            if now >= next_requeue:
                await self.requeue_lost_jobs()
                next_requeue = now + _REQUEUE_INTERVAL_SECONDS
            await self.run_once(block_ms=1000)

    async def run_once(self, block_ms: int) -> bool:
        delivery = await self._queue.next(self._consumer, block_ms)
        if delivery is None:
            return False
        with structlog.contextvars.bound_contextvars(job_id=str(delivery.job_id)):
            async with self._queue.keep_claimed(delivery, self._consumer):
                await self._process(delivery)
        return True

    async def requeue_lost_jobs(self) -> None:
        """Queue jobs that were saved but never reached Redis, or that Redis lost."""
        cutoff = datetime.now(UTC) - timedelta(seconds=30)
        async with AsyncSession(self._engine) as session:
            job_ids = await session.scalars(
                select(IngestionJobRow.id).where(
                    IngestionJobRow.kind == self._kind,
                    IngestionJobRow.status.in_((JobStatus.QUEUED, JobStatus.RUNNING)),
                    IngestionJobRow.created_at < cutoff,
                )
            )
            for job_id in job_ids:
                if not await self._queue.is_marked(job_id):
                    log.warning("job_requeued", job_id=str(job_id))
                    await self._queue.enqueue(job_id)

    async def _process(self, delivery: Delivery) -> None:
        document_id = await self._start(delivery.job_id)
        if document_id is None:
            await self._queue.acknowledge(delivery)
            return

        async def report(stage: str) -> None:
            async with AsyncSession(self._engine) as session, session.begin():
                await session.execute(
                    update(IngestionJobRow)
                    .where(IngestionJobRow.id == delivery.job_id)
                    .values(stage=stage)
                )

        started = datetime.now(UTC)
        try:
            count = await self._pipeline.run(document_id, report)
        except ParseError as error:
            # The same file would fail again, so there is no retry.
            log.warning("job_rejected", document_id=str(document_id), code=error.code)
            await self._finish(delivery.job_id, document_id, error_code=error.code)
        except Exception:
            # Left unacknowledged: the queue delivers it again after the reclaim delay.
            log.exception("job_attempt_failed", kind=self._kind, document_id=str(document_id))
            return
        else:
            seconds = (datetime.now(UTC) - started).total_seconds()
            log.info(
                "job_succeeded",
                kind=self._kind,
                document_id=str(document_id),
                count=count,
                seconds=round(seconds, 2),
            )
            await self._finish(delivery.job_id, document_id, error_code=None)
            await self._start_next(document_id)
        await self._queue.acknowledge(delivery)

    async def _start(self, job_id: uuid.UUID) -> uuid.UUID | None:
        """Record an attempt. Returns None if there is nothing left to do."""
        async with AsyncSession(self._engine) as session, session.begin():
            job = await session.get(IngestionJobRow, job_id, with_for_update=True)
            if job is None or job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED):
                return None
            exhausted = job.attempts >= self._max_attempts
            if not exhausted:
                job.attempts += 1
                job.status = JobStatus.RUNNING
                job.started_at = datetime.now(UTC)
                if self._kind is JobKind.INGEST:
                    await session.execute(
                        update(DocumentRow)
                        .where(DocumentRow.id == job.document_id)
                        .values(status=DocumentStatus.PROCESSING)
                    )
            document_id = job.document_id
        if exhausted:
            await self._finish(job_id, document_id, error_code="too_many_attempts")
            return None
        return document_id

    async def _start_next(self, document_id: uuid.UUID) -> None:
        if self._followed_by is None:
            return
        async with AsyncSession(self._engine) as session, session.begin():
            exists = await session.scalar(
                select(DocumentRow.id).where(DocumentRow.id == document_id)
            )
            if exists is None:
                return
            job = IngestionJobRow(document_id=document_id, kind=JobKind.ENRICH)
            session.add(job)
            await session.flush()
            job_id = job.id
        await self._followed_by.enqueue(job_id)

    async def _finish(
        self, job_id: uuid.UUID, document_id: uuid.UUID, *, error_code: str | None
    ) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            await session.execute(
                update(IngestionJobRow)
                .where(IngestionJobRow.id == job_id)
                .values(
                    status=JobStatus.FAILED if error_code else JobStatus.SUCCEEDED,
                    error_code=error_code,
                    finished_at=datetime.now(UTC),
                )
            )
            if error_code and self._kind is JobKind.INGEST:
                await session.execute(
                    update(DocumentRow)
                    .where(DocumentRow.id == document_id)
                    .values(status=DocumentStatus.FAILED)
                )


async def run_workers(services: Services, stop: asyncio.Event) -> None:
    """Process both queues until `stop` is set."""
    attempts = services.settings.job_max_attempts
    await services.index.ensure()
    ingest = Worker(
        services.engine,
        services.queue,
        services.pipeline,
        attempts,
        followed_by=services.enrich_queue,
    )
    enrich = Worker(
        services.engine,
        services.enrich_queue,
        services.enrichment,
        attempts,
        kind=JobKind.ENRICH,
    )
    log.info("worker_ready")
    # Reading facts is slow, so it must not hold up newly uploaded papers.
    async with asyncio.TaskGroup() as group:
        group.create_task(ingest.run(stop))
        group.create_task(enrich.run(stop))
    log.info("worker_stopped")


async def main() -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json)
    stop = asyncio.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(name, stop.set)
    async with open_services(settings) as services:
        await run_workers(services, stop)


if __name__ == "__main__":
    asyncio.run(main())
