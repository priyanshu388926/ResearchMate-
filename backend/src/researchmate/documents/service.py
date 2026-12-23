"""Library operations. Every method takes the acting user and applies the access rules."""

from collections.abc import AsyncIterator, Collection, Sequence
from datetime import datetime
from pathlib import Path, PurePath
from typing import Any, Protocol
from uuid import UUID

import structlog
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Text, cast, func, or_, select
from sqlalchemy.dialects.postgresql import distinct_on, insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.core.config import Settings
from researchmate.core.errors import ConflictError, NotFoundError
from researchmate.documents.access import index_readers, readable_by
from researchmate.domain.ids import document_id as make_document_id
from researchmate.domain.models import DocumentStatus, JobKind, JobStatus, Visibility
from researchmate.infra.db.models import (
    DocumentGrantRow,
    DocumentRow,
    IngestionJobRow,
    UserRow,
)
from researchmate.infra.queue import JobQueue
from researchmate.infra.search_index import ChunkIndex
from researchmate.infra.storage import FileStorage

log = structlog.get_logger(__name__)


class OutlineEntry(BaseModel):
    path: list[str]
    page: int


class JobView(BaseModel):
    status: JobStatus
    stage: str | None
    attempts: int
    error_code: str | None


class DocumentView(BaseModel):
    id: UUID
    title: str | None
    filename: str
    authors: list[str]
    year: int | None
    doi: str | None
    arxiv_id: str | None
    topic: str | None
    visibility: Visibility
    status: DocumentStatus
    page_count: int | None
    outline: list[OutlineEntry]
    created_at: datetime
    is_owner: bool
    job: JobView | None


class PaperSummary(BaseModel):
    """What a citation shows about a paper."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str | None
    filename: str
    authors: list[str]
    year: int | None


class DocumentPage(BaseModel):
    items: list[DocumentView]
    total: int
    topics: list[str]


class DocumentChanges(BaseModel):
    """Only fields that are present are changed, so null can clear a value."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, max_length=500)
    authors: list[str] | None = Field(default=None, max_length=200)
    year: int | None = Field(default=None, ge=1500, le=2200)
    doi: str | None = Field(default=None, max_length=255)
    topic: str | None = Field(default=None, max_length=80)
    visibility: Visibility | None = None


class GraphCopy(Protocol):
    async def delete_paper(self, document_id: UUID) -> None: ...


class DocumentService:
    def __init__(
        self,
        engine: AsyncEngine,
        storage: FileStorage,
        queue: JobQueue,
        index: ChunkIndex,
        graph: GraphCopy,
        settings: Settings,
    ) -> None:
        self._engine = engine
        self._storage = storage
        self._queue = queue
        self._index = index
        self._graph = graph
        self._settings = settings

    async def upload(
        self, user_id: UUID, filename: str, content: AsyncIterator[bytes]
    ) -> tuple[DocumentView, bool]:
        """Store a PDF and queue it. Returns the document and whether it is new."""
        staged = await self._storage.stage(content, self._settings.max_upload_mb * 1024**2)
        document_id = make_document_id(user_id, staged.sha256)
        job_id: UUID | None = None
        try:
            async with AsyncSession(self._engine) as session, session.begin():
                # ON CONFLICT makes two simultaneous uploads of one file safe.
                created = await session.scalar(
                    insert(DocumentRow)
                    .values(
                        id=document_id,
                        owner_id=user_id,
                        file_sha256=staged.sha256,
                        filename=PurePath(filename).name[-255:] or "paper.pdf",
                    )
                    .on_conflict_do_nothing()
                    .returning(DocumentRow.id)
                )
                if created is not None:
                    self._storage.commit(staged, document_id)
                    job = IngestionJobRow(document_id=document_id)
                    session.add(job)
                    await session.flush()
                    job_id = job.id
        finally:
            self._storage.discard(staged)
        if job_id is not None:
            await self._enqueue(job_id)
        return await self.get(user_id, document_id), job_id is not None

    async def _enqueue(self, job_id: UUID) -> None:
        try:
            await self._queue.enqueue(job_id)
        except Exception as error:
            # The job is saved, and the worker queues saved jobs that Redis never received.
            log.warning("enqueue_deferred", job_id=str(job_id), error=type(error).__name__)

    async def search_library(
        self,
        user_id: UUID,
        *,
        text: str | None = None,
        topic: str | None = None,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> DocumentPage:
        readable = readable_by(user_id)
        conditions = [readable]
        if text:
            pattern = "%" + text.replace("\\", r"\\").replace("%", r"\%").replace("_", r"\_") + "%"
            conditions.append(
                or_(
                    DocumentRow.title.ilike(pattern),
                    DocumentRow.filename.ilike(pattern),
                    cast(DocumentRow.authors, Text).ilike(pattern),
                )
            )
        if topic:
            conditions.append(DocumentRow.topic == topic)
        if status:
            conditions.append(DocumentRow.status == status)
        async with AsyncSession(self._engine) as session:
            total = await session.scalar(
                select(func.count()).select_from(DocumentRow).where(*conditions)
            )
            rows = await session.scalars(
                select(DocumentRow)
                .where(*conditions)
                .order_by(DocumentRow.created_at.desc(), DocumentRow.id)
                .limit(limit)
                .offset(offset)
            )
            topics = await session.scalars(
                select(DocumentRow.topic)
                .where(readable, DocumentRow.topic.is_not(None))
                .distinct()
                .order_by(DocumentRow.topic)
            )
            return DocumentPage(
                items=await self._views(session, user_id, rows.all()),
                total=total or 0,
                topics=[value for value in topics if value],
            )

    async def get(self, user_id: UUID, document_id: UUID) -> DocumentView:
        async with AsyncSession(self._engine) as session:
            row = await self._readable(session, user_id, document_id)
            return (await self._views(session, user_id, [row]))[0]

    async def summaries(self, document_ids: Collection[UUID]) -> dict[UUID, PaperSummary]:
        """Describe papers the caller has already been allowed to read."""
        async with AsyncSession(self._engine) as session:
            rows = await session.scalars(
                select(DocumentRow).where(DocumentRow.id.in_(document_ids))
            )
            return {row.id: PaperSummary.model_validate(row) for row in rows}

    async def readable_ids(self, user_id: UUID, document_ids: Collection[UUID]) -> set[UUID]:
        async with AsyncSession(self._engine) as session:
            rows = await session.scalars(
                select(DocumentRow.id).where(DocumentRow.id.in_(document_ids), readable_by(user_id))
            )
            return set(rows)

    async def file_path(self, user_id: UUID, document_id: UUID) -> Path:
        async with AsyncSession(self._engine) as session:
            await self._readable(session, user_id, document_id)
        path = self._storage.path_for(document_id)
        if not path.is_file():
            raise NotFoundError("The PDF file is missing.")
        return path

    async def update(
        self, user_id: UUID, document_id: UUID, changes: DocumentChanges
    ) -> DocumentView:
        values: dict[str, Any] = changes.model_dump(exclude_unset=True)
        if "authors" in values:
            values["authors"] = values["authors"] or []
        if values.get("visibility", "") is None:
            del values["visibility"]
        async with AsyncSession(self._engine) as session, session.begin():
            row = await self._owned(session, user_id, document_id)
            for name, value in values.items():
                setattr(row, name, value)
            await session.flush()
            await self._sync_index(session, row)
        return await self.get(user_id, document_id)

    async def delete(self, user_id: UUID, document_id: UUID) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            row = await self._owned(session, user_id, document_id)
            await self._index.delete_document(document_id)
            await session.delete(row)
        self._storage.delete(document_id)
        try:
            await self._graph.delete_paper(document_id)
        except Exception as error:
            # Harmless: graph reads only follow papers that PostgreSQL says are readable.
            log.warning("graph_delete_failed", error=type(error).__name__)

    async def share(self, user_id: UUID, document_id: UUID, email: str) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            row = await self._owned(session, user_id, document_id)
            reader = await session.scalar(select(UserRow.id).where(UserRow.email == email))
            if reader is None:
                raise NotFoundError("No account uses that email address.")
            await session.execute(
                insert(DocumentGrantRow)
                .values(document_id=document_id, user_id=reader)
                .on_conflict_do_nothing()
            )
            await self._sync_index(session, row)

    async def unshare(self, user_id: UUID, document_id: UUID, email: str) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            row = await self._owned(session, user_id, document_id)
            grant = await session.scalar(
                select(DocumentGrantRow)
                .join(UserRow, UserRow.id == DocumentGrantRow.user_id)
                .where(DocumentGrantRow.document_id == document_id, UserRow.email == email)
            )
            if grant is not None:
                await session.delete(grant)
                await session.flush()
            await self._sync_index(session, row)

    async def readers(self, user_id: UUID, document_id: UUID) -> Sequence[str]:
        async with AsyncSession(self._engine) as session:
            await self._owned(session, user_id, document_id)
            emails = await session.scalars(
                select(UserRow.email)
                .join(DocumentGrantRow, DocumentGrantRow.user_id == UserRow.id)
                .where(DocumentGrantRow.document_id == document_id)
                .order_by(UserRow.email)
            )
            return emails.all()

    async def retry(self, user_id: UUID, document_id: UUID) -> DocumentView:
        """Process a failed document again, or a ready one after a settings change."""
        async with AsyncSession(self._engine) as session, session.begin():
            row = await self._owned(session, user_id, document_id)
            if row.status in (DocumentStatus.PENDING, DocumentStatus.PROCESSING):
                raise ConflictError("This paper is already being processed.")
            row.status = DocumentStatus.PENDING
            job = IngestionJobRow(document_id=document_id)
            session.add(job)
            await session.flush()
            job_id = job.id
        await self._enqueue(job_id)
        return await self.get(user_id, document_id)

    async def _sync_index(self, session: AsyncSession, row: DocumentRow) -> None:
        await self._index.update_document(
            row.id, readers=await index_readers(session, row), year=row.year
        )

    async def _readable(
        self, session: AsyncSession, user_id: UUID, document_id: UUID
    ) -> DocumentRow:
        row = await session.scalar(
            select(DocumentRow).where(DocumentRow.id == document_id, readable_by(user_id))
        )
        if row is None:
            raise NotFoundError("No such paper.")
        return row

    async def _owned(self, session: AsyncSession, user_id: UUID, document_id: UUID) -> DocumentRow:
        row = await session.scalar(
            select(DocumentRow)
            .where(DocumentRow.id == document_id, DocumentRow.owner_id == user_id)
            .with_for_update()
        )
        if row is None:
            raise NotFoundError("No such paper.")
        return row

    async def _views(
        self, session: AsyncSession, user_id: UUID, rows: Sequence[DocumentRow]
    ) -> list[DocumentView]:
        jobs = await session.scalars(
            select(IngestionJobRow)
            .ext(distinct_on(IngestionJobRow.document_id))
            .where(
                IngestionJobRow.document_id.in_([row.id for row in rows]),
                IngestionJobRow.kind == JobKind.INGEST,
            )
            .order_by(IngestionJobRow.document_id, IngestionJobRow.created_at.desc())
        )
        latest = {job.document_id: job for job in jobs}
        return [
            DocumentView(
                **{name: getattr(row, name) for name in _COPIED},
                is_owner=row.owner_id == user_id,
                job=JobView.model_validate(latest[row.id], from_attributes=True)
                if row.id in latest
                else None,
            )
            for row in rows
        ]


_COPIED = tuple(name for name in DocumentView.model_fields if name not in ("is_owner", "job"))
