"""Starts research runs, saves their progress and returns them to their owner."""

import asyncio
import hashlib
import time
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel
from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.core.config import Settings
from researchmate.core.errors import NotFoundError, ResearchMateError, TooManyRequestsError
from researchmate.documents.service import DocumentService
from researchmate.domain.models import RunStatus
from researchmate.generation.llm import LanguageModel, LLMError, Usage, cost_usd
from researchmate.generation.writer import PROMPT_VERSION, Turn
from researchmate.infra.db.models import ResearchRunRow
from researchmate.research.cache import AnswerCache
from researchmate.research.memory import RememberedTurn, SessionMemory, shorten
from researchmate.research.models import (
    Mode,
    OnStep,
    ResearchResult,
    ResearchSettings,
    ResearchTask,
    Step,
    Workflow,
    redact,
)

log = structlog.get_logger(__name__)

_MAX_RUNNING_PER_USER = 3


class RunView(BaseModel):
    id: UUID
    conversation_id: UUID
    question: str
    settings: ResearchSettings
    status: RunStatus
    steps: list[Step]
    result: ResearchResult | None
    error_code: str | None
    cached_from: UUID | None
    # None when prices are not configured.
    cost_usd: float | None
    created_at: datetime
    finished_at: datetime | None


class ConversationView(BaseModel):
    id: UUID
    title: str
    questions: int
    updated_at: datetime


class ResearchService:
    def __init__(
        self,
        engine: AsyncEngine,
        documents: DocumentService,
        workflows: Mapping[Mode, Workflow],
        model: LanguageModel,
        cache: AnswerCache,
        memory: SessionMemory,
        settings: Settings,
    ) -> None:
        self._engine = engine
        self._documents = documents
        self._workflows = workflows
        self._model = model
        self._cache = cache
        self._memory = memory
        self._settings = settings
        self._slots = asyncio.Semaphore(settings.research_concurrency)
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(
        self,
        user_id: UUID,
        question: str,
        settings: ResearchSettings,
        *,
        conversation_id: UUID | None = None,
        use_cache: bool = True,
    ) -> RunView:
        """Save the question and work on it in the background. Poll `get` for progress."""
        if self._model.model_id == "none":
            raise LLMError("not_configured")
        async with AsyncSession(self._engine) as session, session.begin():
            if conversation_id is not None:
                await self._owned_conversation(session, user_id, conversation_id)
            running = await session.scalar(
                select(func.count())
                .select_from(ResearchRunRow)
                .where(
                    ResearchRunRow.user_id == user_id,
                    ResearchRunRow.status == RunStatus.RUNNING,
                    ResearchRunRow.created_at > self._stale_before(),
                )
            )
            if (running or 0) >= _MAX_RUNNING_PER_USER:
                raise TooManyRequestsError("Wait for one of your questions to finish.")
            row = ResearchRunRow(
                user_id=user_id,
                conversation_id=conversation_id or uuid4(),
                question=question,
                settings=settings.model_dump(mode="json"),
            )
            session.add(row)
            await session.flush()
            run_id, conversation = row.id, row.conversation_id
        task = asyncio.create_task(
            self._work(run_id, user_id, question, settings, conversation, use_cache)
        )
        # The event loop keeps only weak references to tasks.
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return await self.get(user_id, run_id)

    async def run_once(self, task: ResearchTask, on_step: OnStep) -> ResearchResult:
        """Run a workflow without the cache, memory or saving. For experiments."""
        return await self._workflows[task.settings.mode].run(task, on_step)

    async def close(self) -> None:
        """Stop unfinished runs and mark them as failed."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def wait(self) -> None:
        await asyncio.gather(*self._tasks)

    def _stale_before(self) -> datetime:
        """A run still marked running from before this time lost its process."""
        limit = timedelta(seconds=self._settings.research_timeout_seconds * 2)
        return datetime.now(UTC) - limit

    async def _work(
        self,
        run_id: UUID,
        user_id: UUID,
        question: str,
        settings: ResearchSettings,
        conversation_id: UUID,
        use_cache: bool,
    ) -> None:
        with structlog.contextvars.bound_contextvars(run_id=str(run_id)):
            try:
                async with (
                    asyncio.timeout(self._settings.research_timeout_seconds),
                    self._slots,
                ):
                    await self._answer(
                        run_id, user_id, question, settings, conversation_id, use_cache
                    )
            except asyncio.CancelledError:
                await self._fail(run_id, "interrupted")
                raise
            except TimeoutError:
                await self._fail(run_id, "timeout")
            except LLMError as error:
                await self._fail(run_id, f"model_{error.reason}")
            except ResearchMateError as error:
                await self._fail(run_id, error.code)
            except Exception as error:
                log.error("research_run_crashed", error=type(error).__name__)
                await self._fail(run_id, "internal_error")

    async def _answer(
        self,
        run_id: UUID,
        user_id: UUID,
        question: str,
        settings: ResearchSettings,
        conversation_id: UUID,
        use_cache: bool,
    ) -> None:
        steps: list[Step] = []

        async def on_step(step: Step) -> None:
            steps.append(step)
            await self._save(run_id, steps=[s.model_dump(mode="json") for s in steps])

        history = await self._history(user_id, conversation_id, run_id)
        # A follow-up depends on its conversation, so only standalone questions are cached.
        use_cache = use_cache and not history
        scope = None
        if use_cache:
            started = time.perf_counter()
            scope, hit = await self._look_up(user_id, question, settings)
            if hit is not None:
                source_run, result, similarity = hit
                milliseconds = round((time.perf_counter() - started) * 1000, 1)
                await on_step(
                    Step(name="cache", milliseconds=milliseconds, detail={"similarity": similarity})
                )
                # Reusing an answer costs nothing.
                free = result.answer.model_copy(update={"usage": Usage()})
                result = result.model_copy(update={"answer": free})
                await self._finish(run_id, result, cached_from=source_run)
                await self._remember(user_id, conversation_id, question, result)
                return

        task = ResearchTask(user_id=user_id, question=question, history=history, settings=settings)
        result = await self._workflows[settings.mode].run(task, on_step)
        await self._finish(run_id, result)
        await self._remember(user_id, conversation_id, question, result)
        # A degraded answer should not outlive the outage that caused it.
        if scope is not None and not result.unavailable:
            try:
                await self._cache.store(scope, question, run_id)
            except Exception as error:
                log.warning("cache_store_failed", error=type(error).__name__)

    async def _look_up(
        self, user_id: UUID, question: str, settings: ResearchSettings
    ) -> tuple[str | None, tuple[UUID, ResearchResult, float] | None]:
        # Sets have no fixed order, so sort the paper IDs.
        described = settings.model_dump(mode="json")
        described["filters"]["document_ids"] = sorted(
            described["filters"]["document_ids"] or []
        ) + ([] if settings.filters.document_ids is None else ["limited"])
        fingerprint = hashlib.sha256(
            f"{described}:{self._model.model_id}:{PROMPT_VERSION}".encode()
        ).hexdigest()
        try:
            scope = await self._cache.scope(user_id, fingerprint)
            hit = await self._cache.find(scope, question)
        except Exception as error:
            # Without the cache, answering is slower but still correct.
            log.warning("cache_failed", error=type(error).__name__)
            return None, None
        if hit is None:
            return scope, None
        run_id, similarity = hit
        async with AsyncSession(self._engine) as session:
            row = await session.get(ResearchRunRow, run_id)
        if row is None or row.user_id != user_id or row.result is None:
            return scope, None
        result = await self._visible(user_id, ResearchResult.model_validate(row.result))
        return scope, None if result.withheld else (run_id, result, similarity)

    async def _visible(self, user_id: UUID, result: ResearchResult) -> ResearchResult:
        used = {source.document_id for source in result.sources}
        return redact(result, await self._documents.readable_ids(user_id, used))

    async def _history(
        self, user_id: UUID, conversation_id: UUID, run_id: UUID
    ) -> tuple[Turn, ...]:
        turns = None
        try:
            turns = await self._memory.recall(user_id, conversation_id)
        except Exception as error:
            log.warning("session_memory_failed", error=type(error).__name__)
        if turns is None:
            turns = await self._history_from_database(user_id, conversation_id, run_id)
        used = {document_id for turn in turns for document_id in turn.document_ids}
        readable = await self._documents.readable_ids(user_id, used)
        return tuple(turn.turn for turn in turns if set(turn.document_ids) <= readable)

    async def _history_from_database(
        self, user_id: UUID, conversation_id: UUID, run_id: UUID
    ) -> list[RememberedTurn]:
        async with AsyncSession(self._engine) as session:
            rows = await session.scalars(
                select(ResearchRunRow)
                .where(
                    ResearchRunRow.user_id == user_id,
                    ResearchRunRow.conversation_id == conversation_id,
                    ResearchRunRow.id != run_id,
                    ResearchRunRow.status == RunStatus.SUCCEEDED,
                )
                .order_by(ResearchRunRow.created_at.desc())
                .limit(self._memory.turns)
            )
            found = [
                _remembered(row.question, ResearchResult.model_validate(row.result))
                for row in rows
                if row.result is not None
            ]
        return found[::-1]

    async def _remember(
        self, user_id: UUID, conversation_id: UUID, question: str, result: ResearchResult
    ) -> None:
        try:
            await self._memory.remember(user_id, conversation_id, [_remembered(question, result)])
        except Exception as error:
            log.warning("session_memory_failed", error=type(error).__name__)

    async def _save(self, run_id: UUID, **values: Any) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            await session.execute(
                update(ResearchRunRow).where(ResearchRunRow.id == run_id).values(**values)
            )

    async def _finish(
        self, run_id: UUID, result: ResearchResult, *, cached_from: UUID | None = None
    ) -> None:
        await self._save(
            run_id,
            status=RunStatus.SUCCEEDED,
            result=result.model_dump(mode="json"),
            cached_from=cached_from,
            finished_at=datetime.now(UTC),
        )
        log.info(
            "research_run_finished",
            status=result.answer.status,
            claims=len(result.answer.claims),
            removed=len(result.answer.removed_claims),
            cached=cached_from is not None,
        )

    async def _fail(self, run_id: UUID, code: str) -> None:
        log.warning("research_run_failed", code=code)
        await self._save(
            run_id, status=RunStatus.FAILED, error_code=code[:64], finished_at=datetime.now(UTC)
        )

    async def get(self, user_id: UUID, run_id: UUID) -> RunView:
        async with AsyncSession(self._engine) as session:
            row = await session.get(ResearchRunRow, run_id)
        if row is None or row.user_id != user_id:
            raise NotFoundError("No such question.")
        return await self._view(row)

    async def _view(self, row: ResearchRunRow) -> RunView:
        result = None
        cost = None
        if row.result is not None:
            result = await self._visible(row.user_id, ResearchResult.model_validate(row.result))
            cost = cost_usd(result.answer.usage, self._settings)
        lost = row.status == RunStatus.RUNNING and row.created_at < self._stale_before()
        return RunView(
            id=row.id,
            conversation_id=row.conversation_id,
            question=row.question,
            settings=ResearchSettings.model_validate(row.settings),
            status=RunStatus.FAILED if lost else RunStatus(row.status),
            steps=[Step.model_validate(step) for step in row.steps],
            result=result,
            error_code="interrupted" if lost else row.error_code,
            cached_from=row.cached_from,
            cost_usd=cost,
            created_at=row.created_at,
            finished_at=row.finished_at,
        )

    async def conversations(self, user_id: UUID, *, limit: int = 30) -> list[ConversationView]:
        """Newest first, titled with their first question."""
        async with AsyncSession(self._engine) as session:
            rows = await session.execute(
                select(
                    ResearchRunRow.conversation_id,
                    func.count(),
                    func.max(ResearchRunRow.created_at),
                )
                .where(ResearchRunRow.user_id == user_id)
                .group_by(ResearchRunRow.conversation_id)
                .order_by(func.max(ResearchRunRow.created_at).desc())
                .limit(limit)
            )
            found = rows.all()
            firsts = await session.execute(
                select(ResearchRunRow.conversation_id, ResearchRunRow.question)
                .where(ResearchRunRow.conversation_id.in_([row[0] for row in found]))
                .ext(distinct_on(ResearchRunRow.conversation_id))
                .order_by(ResearchRunRow.conversation_id, ResearchRunRow.created_at)
            )
            names = {row[0]: row[1] for row in firsts}
        return [
            ConversationView(id=row[0], title=names[row[0]], questions=row[1], updated_at=row[2])
            for row in found
        ]

    async def conversation(self, user_id: UUID, conversation_id: UUID) -> list[RunView]:
        async with AsyncSession(self._engine) as session:
            await self._owned_conversation(session, user_id, conversation_id)
            rows = await session.scalars(
                select(ResearchRunRow)
                .where(
                    ResearchRunRow.conversation_id == conversation_id,
                    ResearchRunRow.user_id == user_id,
                )
                .order_by(ResearchRunRow.created_at)
            )
            found = rows.all()
        return [await self._view(row) for row in found]

    async def delete_conversation(self, user_id: UUID, conversation_id: UUID) -> None:
        async with AsyncSession(self._engine) as session, session.begin():
            await self._owned_conversation(session, user_id, conversation_id)
            await session.execute(
                delete(ResearchRunRow).where(
                    ResearchRunRow.conversation_id == conversation_id,
                    ResearchRunRow.user_id == user_id,
                )
            )
        await self._memory.forget(user_id, conversation_id)

    async def _owned_conversation(
        self, session: AsyncSession, user_id: UUID, conversation_id: UUID
    ) -> None:
        found = await session.scalar(
            select(ResearchRunRow.id)
            .where(
                ResearchRunRow.conversation_id == conversation_id,
                ResearchRunRow.user_id == user_id,
            )
            .limit(1)
        )
        if found is None:
            raise NotFoundError("No such conversation.")


def _remembered(question: str, result: ResearchResult) -> RememberedTurn:
    answer = " ".join(claim.text for claim in result.answer.claims)
    return RememberedTurn(
        turn=Turn(question=question, answer=shorten(answer) or "The papers do not say."),
        document_ids=tuple(
            {
                c.document_id
                for claim in result.answer.claims
                for c in claim.citations
                if c.document_id
            }
        ),
    )
