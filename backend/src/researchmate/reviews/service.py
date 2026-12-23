"""Writes a literature review by answering one question for each section."""

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.core.config import Settings
from researchmate.core.errors import ConflictError, NotFoundError, ResearchMateError
from researchmate.documents.service import DocumentService, PaperSummary
from researchmate.domain.models import (
    NonEmptyStr,
    RetrievalSource,
    RunStatus,
    ScoredChunk,
    SearchFilters,
)
from researchmate.generation.answers import Citation, ClaimKind
from researchmate.generation.llm import LanguageModel, LLMError
from researchmate.generation.verifier import CitationVerifier
from researchmate.generation.writer import DraftCitation, DraftClaim, number_sources
from researchmate.infra.db.models import ChunkRow, ReviewRow
from researchmate.research.models import ResearchSettings, ResearchTask, Step
from researchmate.research.service import ResearchService
from researchmate.retrieval.config import PRESETS
from researchmate.retrieval.passages import to_chunk

log = structlog.get_logger(__name__)

OUTLINE_PROMPT = """\
You plan a short literature review. Give three to five sections that follow a logical order. \
For each, give a short heading in sentence case and one specific research question that the \
section answers from research papers. Leave out an introduction, conclusion and references."""


class _Planned(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heading: str = Field(max_length=120)
    question: str = Field(max_length=400)


class Outline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sections: list[_Planned] = Field(min_length=1, max_length=5)


class Statement(BaseModel):
    """One sentence with its evidence. `checked` is false after the reader changes the text."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    id: UUID = Field(default_factory=uuid4)
    text: str = Field(max_length=5000)
    kind: ClaimKind = ClaimKind.SOURCE
    citations: list[Citation] = Field(default_factory=list)
    checked: bool = True


class ReviewSection(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    id: UUID = Field(default_factory=uuid4)
    heading: str = Field(max_length=300)
    question: str = Field(max_length=2000)
    status: RunStatus = RunStatus.RUNNING
    statements: list[Statement] = Field(default_factory=list)
    # True if a statement is hidden because the reader lost access to its paper.
    withheld: bool = False


_sections = TypeAdapter(list[ReviewSection])


class NewReview(BaseModel):
    question: NonEmptyStr = Field(max_length=2000)
    title: str = Field(default="", max_length=300)
    document_ids: list[UUID] | None = Field(default=None, max_length=200)


class StatementEdit(BaseModel):
    id: UUID
    text: str = Field(max_length=5000)


class SectionEdit(BaseModel):
    """Sections and statements that are left out are deleted; the order is kept."""

    id: UUID
    heading: NonEmptyStr = Field(max_length=300)
    statements: list[StatementEdit] = Field(max_length=100)


class ReviewEdit(BaseModel):
    title: NonEmptyStr = Field(max_length=300)
    sections: list[SectionEdit] = Field(max_length=20)


class ReviewView(BaseModel):
    id: UUID
    title: str
    question: str
    status: RunStatus
    error_code: str | None
    sections: list[ReviewSection]
    references: list[PaperSummary]
    created_at: datetime
    updated_at: datetime


class ReviewSummary(BaseModel):
    id: UUID
    title: str
    status: RunStatus
    updated_at: datetime


class ReviewService:
    def __init__(
        self,
        engine: AsyncEngine,
        documents: DocumentService,
        research: ResearchService,
        model: LanguageModel,
        verifier: CitationVerifier,
        settings: Settings,
    ) -> None:
        self._engine = engine
        self._documents = documents
        self._research = research
        self._model = model
        self._verifier = verifier
        self._settings = settings
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self, user_id: UUID, body: NewReview) -> ReviewView:
        if self._model.model_id == "none":
            raise LLMError("not_configured")
        if body.document_ids is not None:
            readable = await self._documents.readable_ids(user_id, body.document_ids)
            if set(body.document_ids) - readable:
                raise NotFoundError("No such paper.")
        async with AsyncSession(self._engine) as session, session.begin():
            running = await session.scalar(
                select(ReviewRow.id)
                .where(
                    ReviewRow.user_id == user_id,
                    ReviewRow.status == RunStatus.RUNNING,
                    ReviewRow.updated_at > self._stale_before(),
                )
                .limit(1)
            )
            if running is not None:
                raise ConflictError("Wait for your current review to finish.")
            row = ReviewRow(
                user_id=user_id,
                title=body.title.strip() or body.question[:300],
                question=body.question,
                document_ids=None
                if body.document_ids is None
                else [str(document_id) for document_id in body.document_ids],
            )
            session.add(row)
            await session.flush()
            review_id = row.id
        task = asyncio.create_task(self._write(review_id, user_id, body))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return await self.get(user_id, review_id)

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def _stale_before(self) -> datetime:
        limit = timedelta(seconds=self._settings.research_timeout_seconds * 2)
        return datetime.now(UTC) - limit

    async def _write(self, review_id: UUID, user_id: UUID, body: NewReview) -> None:
        try:
            outline, _ = await self._model.complete(
                system=OUTLINE_PROMPT,
                user=f"Topic of the review: {body.question}",
                schema=Outline,
                max_tokens=600,
            )
            sections = [
                ReviewSection(heading=s.heading.strip(), question=s.question.strip())
                for s in outline.sections
            ]
            await self._save(review_id, sections)
            chosen = None if body.document_ids is None else frozenset(body.document_ids)
            for section in sections:
                section.statements = await self._answer(user_id, section.question, chosen)
                section.status = RunStatus.SUCCEEDED
                await self._save(review_id, sections)
            await self._save(review_id, sections, status=RunStatus.SUCCEEDED)
        except asyncio.CancelledError:
            await self._fail(review_id, "interrupted")
            raise
        except LLMError as error:
            await self._fail(review_id, f"model_{error.reason}")
        except ResearchMateError as error:
            await self._fail(review_id, error.code)
        except Exception as error:
            log.error("review_crashed", error=type(error).__name__)
            await self._fail(review_id, "internal_error")

    async def _answer(
        self, user_id: UUID, question: str, document_ids: frozenset[UUID] | None
    ) -> list[Statement]:
        async def ignore(step: Step) -> None:
            pass

        settings = ResearchSettings(
            mode="agents",
            retrieval=PRESETS["hybrid_rerank_graph"],
            filters=SearchFilters(document_ids=document_ids),
            passages=self._settings.answer_passages,
        )
        task = ResearchTask(user_id=user_id, question=question, settings=settings)
        async with asyncio.timeout(self._settings.research_timeout_seconds):
            result = await self._research.run_once(task, ignore)
        return [
            Statement(text=claim.text, kind=claim.kind, citations=list(claim.citations))
            for claim in result.answer.claims
        ]

    async def _save(
        self,
        review_id: UUID,
        sections: Sequence[ReviewSection],
        **values: Any,
    ) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            await session.execute(
                update(ReviewRow)
                .where(ReviewRow.id == review_id)
                .values(
                    sections=[section.model_dump(mode="json") for section in sections],
                    updated_at=datetime.now(UTC),
                    **values,
                )
            )

    async def _fail(self, review_id: UUID, code: str) -> None:
        log.warning("review_failed", review_id=str(review_id), code=code)
        async with AsyncSession(self._engine) as session, session.begin():
            await session.execute(
                update(ReviewRow)
                .where(ReviewRow.id == review_id)
                .values(status=RunStatus.FAILED, error_code=code[:64])
            )

    async def list(self, user_id: UUID) -> list[ReviewSummary]:
        async with AsyncSession(self._engine) as session:
            rows = await session.scalars(
                select(ReviewRow)
                .where(ReviewRow.user_id == user_id)
                .order_by(ReviewRow.updated_at.desc())
                .limit(50)
            )
            return [
                ReviewSummary(
                    id=row.id, title=row.title, status=self._status(row), updated_at=row.updated_at
                )
                for row in rows
            ]

    def _status(self, row: ReviewRow) -> RunStatus:
        lost = row.status == RunStatus.RUNNING and row.updated_at < self._stale_before()
        return RunStatus.FAILED if lost else RunStatus(row.status)

    async def get(self, user_id: UUID, review_id: UUID) -> ReviewView:
        async with AsyncSession(self._engine) as session:
            row = await self._own(session, user_id, review_id)
        sections = _sections.validate_python(row.sections)
        used = {c.document_id for s in sections for t in s.statements for c in t.citations} - {None}
        readable = await self._documents.readable_ids(user_id, used)  # type: ignore[arg-type]
        for section in sections:
            visible = [
                statement
                for statement in section.statements
                if {c.document_id for c in statement.citations if c.document_id} <= readable
            ]
            section.withheld = len(visible) < len(section.statements)
            section.statements = visible
        order = dict.fromkeys(
            c.document_id
            for s in sections
            for t in s.statements
            for c in t.citations
            if c.document_id
        )
        papers = await self._documents.summaries(list(order))
        return ReviewView(
            id=row.id,
            title=row.title,
            question=row.question,
            status=self._status(row),
            error_code=row.error_code,
            sections=sections,
            references=[papers[document_id] for document_id in order],
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def edit(self, user_id: UUID, review_id: UUID, changes: ReviewEdit) -> ReviewView:
        if any(section.withheld for section in (await self.get(user_id, review_id)).sections):
            # The reader cannot see what they would delete.
            raise ConflictError("Part of this review is hidden, so it cannot be edited.")
        async with AsyncSession(self._engine) as session, session.begin():
            row = await self._own(session, user_id, review_id, lock=True)
            if self._status(row) is RunStatus.RUNNING:
                raise ConflictError("This review is still being written.")
            old = {section.id: section for section in _sections.validate_python(row.sections)}
            sections = []
            for change in changes.sections:
                section = old.get(change.id)
                if section is None:
                    raise NotFoundError("No such section.")
                statements = {statement.id: statement for statement in section.statements}
                kept = []
                for edit in change.statements:
                    statement = statements.get(edit.id)
                    if statement is None:
                        raise NotFoundError("No such statement.")
                    if edit.text.strip() != statement.text:
                        # The evidence was checked against the old wording.
                        statement.text, statement.checked = edit.text.strip(), False
                    if statement.text:
                        kept.append(statement)
                section.heading, section.statements = change.heading, kept
                sections.append(section)
            row.title = changes.title
            row.sections = [section.model_dump(mode="json") for section in sections]
            row.updated_at = datetime.now(UTC)
        return await self.get(user_id, review_id)

    async def verify(self, user_id: UUID, review_id: UUID) -> ReviewView:
        """Check every statement again with its current wording and the papers as they are now."""
        view = await self.get(user_id, review_id)
        if view.status is RunStatus.RUNNING:
            raise ConflictError("This review is still being written.")
        chunk_ids = {
            c.chunk_id for s in view.sections for t in s.statements for c in t.citations
        } - {None}
        async with AsyncSession(self._engine) as session:
            rows = await session.scalars(select(ChunkRow).where(ChunkRow.id.in_(chunk_ids)))
            chunks = [to_chunk(row) for row in rows]
        papers = await self._documents.summaries({chunk.document_id for chunk in chunks})
        hits = [
            ScoredChunk(chunk=chunk, score=0, rank=rank, source=RetrievalSource.RERANKED)
            for rank, chunk in enumerate(chunks, start=1)
        ]
        sources = number_sources(hits, papers)
        numbers = {source.passage.chunk.id: source.number for source in sources}
        for section in view.sections:
            claims = await self._verifier.verify(
                [
                    DraftClaim(
                        text=statement.text,
                        kind=statement.kind.value,
                        citations=[
                            # 0 is never a source, so a vanished passage fails the check.
                            DraftCitation(source=numbers.get(c.chunk_id, 0), quote=c.quote)  # type: ignore[arg-type]
                            for c in statement.citations
                        ],
                    )
                    for statement in section.statements
                ],
                sources,
            )
            for statement, claim in zip(section.statements, claims, strict=True):
                statement.checked = True
                for position, (before, after) in enumerate(
                    zip(statement.citations, claim.citations, strict=True)
                ):
                    # Keep what the citation said, so a reader can see what no longer holds.
                    statement.citations[position] = before.model_copy(
                        update={"check": after.check, "support": after.support}
                    )
        if any(section.withheld for section in view.sections):
            # Saving would delete the hidden statements.
            return view
        await self._save(review_id, view.sections)
        return await self.get(user_id, review_id)

    async def delete(self, user_id: UUID, review_id: UUID) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            await session.delete(await self._own(session, user_id, review_id))

    async def _own(
        self, session: AsyncSession, user_id: UUID, review_id: UUID, *, lock: bool = False
    ) -> ReviewRow:
        row = await session.get(ReviewRow, review_id, with_for_update=lock)
        if row is None or row.user_id != user_id:
            raise NotFoundError("No such review.")
        return row
