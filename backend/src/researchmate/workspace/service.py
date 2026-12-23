"""Notes, reading progress, the reading list, collections and the desk overview."""

from collections.abc import Collection
from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, literal, select, union_all
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.core.errors import ConflictError, NotFoundError
from researchmate.documents.access import readable_by
from researchmate.documents.service import DocumentService
from researchmate.domain.models import NonEmptyStr
from researchmate.infra.db.models import (
    CollectionPaperRow,
    CollectionRow,
    DocumentRow,
    NoteRow,
    ReadingRow,
    ResearchRunRow,
    ReviewRow,
)


class NewNote(BaseModel):
    document_id: UUID
    page: int = Field(ge=1)
    title: NonEmptyStr = Field(max_length=300)
    text: NonEmptyStr = Field(max_length=10_000)
    quote: str = Field(default="", max_length=5_000)


class NoteView(NewNote):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    created_at: datetime


class ReadingChanges(BaseModel):
    page: int | None = Field(default=None, ge=1)
    queued: bool | None = None
    finished: bool | None = None


class ReadingView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: UUID
    furthest_page: int
    opened_at: datetime | None
    queued_at: datetime | None
    finished_at: datetime | None


class NewCollection(BaseModel):
    name: NonEmptyStr = Field(max_length=120)
    description: str = Field(default="", max_length=1000)
    document_ids: list[UUID] = Field(default_factory=list, max_length=500)


class CollectionView(BaseModel):
    id: UUID
    name: str
    description: str
    document_ids: list[UUID]
    updated_at: datetime


class Activity(BaseModel):
    kind: Literal["question", "upload", "note", "review"]
    text: str
    at: datetime


class WorkspaceService:
    def __init__(self, engine: AsyncEngine, documents: DocumentService) -> None:
        self._engine = engine
        self._documents = documents

    async def _require(self, user_id: UUID, document_ids: Collection[UUID]) -> None:
        if set(document_ids) - await self._documents.readable_ids(user_id, document_ids):
            raise NotFoundError("No such paper.")

    # Notes. A note quotes its paper, so it is hidden while the reader has no access to it.

    async def notes(
        self, user_id: UUID, *, document_id: UUID | None = None, limit: int = 100
    ) -> list[NoteView]:
        query = (
            select(NoteRow)
            .join(DocumentRow)
            .where(NoteRow.user_id == user_id, readable_by(user_id))
            .order_by(NoteRow.created_at.desc())
            .limit(limit)
        )
        if document_id is not None:
            query = query.where(NoteRow.document_id == document_id)
        async with AsyncSession(self._engine) as session:
            rows = await session.scalars(query)
            return [NoteView.model_validate(row) for row in rows]

    async def add_note(self, user_id: UUID, note: NewNote) -> NoteView:
        await self._require(user_id, [note.document_id])
        async with AsyncSession(self._engine) as session, session.begin():
            row = NoteRow(user_id=user_id, **note.model_dump())
            session.add(row)
            await session.flush()
            await session.refresh(row)
            return NoteView.model_validate(row)

    async def delete_note(self, user_id: UUID, note_id: UUID) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            deleted = await session.scalar(
                delete(NoteRow)
                .where(NoteRow.id == note_id, NoteRow.user_id == user_id)
                .returning(NoteRow.id)
            )
            if deleted is None:
                raise NotFoundError("No such note.")

    # Reading

    async def readings(self, user_id: UUID) -> list[ReadingView]:
        async with AsyncSession(self._engine) as session:
            rows = await session.scalars(
                select(ReadingRow)
                .join(DocumentRow)
                .where(ReadingRow.user_id == user_id, readable_by(user_id))
                .order_by(ReadingRow.opened_at.desc().nulls_last())
            )
            return [ReadingView.model_validate(row) for row in rows]

    async def update_reading(
        self, user_id: UUID, document_id: UUID, changes: ReadingChanges
    ) -> ReadingView:
        await self._require(user_id, [document_id])
        now = datetime.now(UTC)
        async with AsyncSession(self._engine) as session, session.begin():
            await session.execute(
                insert(ReadingRow)
                .values(user_id=user_id, document_id=document_id)
                .on_conflict_do_nothing()
            )
            row = await session.get_one(ReadingRow, (user_id, document_id), with_for_update=True)
            if changes.page is not None:
                document = await session.get_one(DocumentRow, document_id)
                page = min(changes.page, document.page_count or changes.page)
                row.furthest_page = max(row.furthest_page, page)
                row.opened_at = now
            if changes.queued is not None:
                row.queued_at = (row.queued_at or now) if changes.queued else None
            if changes.finished is not None:
                row.finished_at = now if changes.finished else None
            await session.flush()
            return ReadingView.model_validate(row)

    # Collections

    async def collections(self, user_id: UUID) -> list[CollectionView]:
        async with AsyncSession(self._engine) as session:
            rows = (
                await session.scalars(
                    select(CollectionRow)
                    .where(CollectionRow.user_id == user_id)
                    .order_by(CollectionRow.updated_at.desc())
                )
            ).all()
            members = await session.execute(
                select(CollectionPaperRow.collection_id, CollectionPaperRow.document_id)
                .join(DocumentRow, DocumentRow.id == CollectionPaperRow.document_id)
                .where(
                    CollectionPaperRow.collection_id.in_([row.id for row in rows]),
                    readable_by(user_id),
                )
            )
            papers: dict[UUID, list[UUID]] = {row.id: [] for row in rows}
            for collection_id, document_id in members:
                papers[collection_id].append(document_id)
        return [
            CollectionView(
                id=row.id,
                name=row.name,
                description=row.description,
                document_ids=papers[row.id],
                updated_at=row.updated_at,
            )
            for row in rows
        ]

    async def save_collection(
        self, user_id: UUID, changes: NewCollection, collection_id: UUID | None = None
    ) -> CollectionView:
        await self._require(user_id, changes.document_ids)
        async with AsyncSession(self._engine) as session, session.begin():
            clash = await session.scalar(
                select(CollectionRow.id).where(
                    CollectionRow.user_id == user_id,
                    CollectionRow.name == changes.name,
                    CollectionRow.id != collection_id if collection_id else True,  # type: ignore[arg-type]
                )
            )
            if clash is not None:
                raise ConflictError("You already have a collection with this name.")
            if collection_id is None:
                row = CollectionRow(user_id=user_id, name=changes.name)
                session.add(row)
            else:
                row = await self._own_collection(session, user_id, collection_id)
            row.name, row.description = changes.name, changes.description
            row.updated_at = datetime.now(UTC)
            await session.flush()
            await session.execute(
                delete(CollectionPaperRow).where(CollectionPaperRow.collection_id == row.id)
            )
            session.add_all(
                CollectionPaperRow(collection_id=row.id, document_id=document_id)
                for document_id in dict.fromkeys(changes.document_ids)
            )
            saved = row.id
        return next(c for c in await self.collections(user_id) if c.id == saved)

    async def delete_collection(self, user_id: UUID, collection_id: UUID) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            await session.delete(await self._own_collection(session, user_id, collection_id))

    async def _own_collection(
        self, session: AsyncSession, user_id: UUID, collection_id: UUID
    ) -> CollectionRow:
        row = await session.get(CollectionRow, collection_id)
        if row is None or row.user_id != user_id:
            raise NotFoundError("No such collection.")
        return row

    # Activity

    async def activity(self, user_id: UUID, *, limit: int = 8) -> list[Activity]:
        """The reader's latest actions, derived from what they made rather than logged."""
        parts = [
            select(literal("question"), ResearchRunRow.question, ResearchRunRow.created_at).where(
                ResearchRunRow.user_id == user_id
            ),
            select(
                literal("upload"),
                func.coalesce(DocumentRow.title, DocumentRow.filename),
                DocumentRow.created_at,
            ).where(DocumentRow.owner_id == user_id),
            select(literal("note"), NoteRow.title, NoteRow.created_at).where(
                NoteRow.user_id == user_id
            ),
            select(literal("review"), ReviewRow.title, ReviewRow.created_at).where(
                ReviewRow.user_id == user_id
            ),
        ]
        events = union_all(*parts).subquery()
        async with AsyncSession(self._engine) as session:
            rows = await session.execute(select(events).order_by(events.c[2].desc()).limit(limit))
            return [Activity(kind=row[0], text=row[1], at=row[2]) for row in rows]
