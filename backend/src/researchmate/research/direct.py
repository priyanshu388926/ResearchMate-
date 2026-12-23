"""A fixed sequence: resolve, retrieve, write, check, and repair once if a claim failed."""

import time
from collections.abc import Sequence

from researchmate.domain.models import AccessScope, SearchRequest
from researchmate.generation.llm import Usage
from researchmate.generation.service import AnswerWriter, better, decide
from researchmate.generation.writer import PROMPT_VERSION, Source
from researchmate.research.models import (
    OnStep,
    ResearchResult,
    ResearchTask,
    SourceView,
    Step,
)
from researchmate.retrieval.pipeline import RetrievalPipeline


def since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def view_sources(sources: Sequence[Source]) -> tuple[SourceView, ...]:
    return tuple(
        SourceView(
            chunk_id=source.passage.chunk.id,
            document_id=source.passage.chunk.document_id,
            title=source.paper.title or source.paper.filename,
            authors=tuple(source.paper.authors),
            year=source.paper.year,
            section_path=source.passage.chunk.section_path,
            page_start=source.passage.chunk.page_start,
            page_end=source.passage.chunk.page_end,
            text=source.passage.chunk.text,
            found_by=source.passage.found_by,
        )
        for source in sources
    )


class DirectWorkflow:
    def __init__(self, retrieval: RetrievalPipeline, writer: AnswerWriter) -> None:
        self._retrieval = retrieval
        self._writer = writer

    async def run(self, task: ResearchTask, on_step: OnStep) -> ResearchResult:
        usage = Usage()
        question = task.question
        if task.history:
            started = time.perf_counter()
            question, used = await self._writer.standalone_question(question, task.history)
            usage += used
            await on_step(Step(name="resolve_question", milliseconds=since(started)))

        started = time.perf_counter()
        found = await self._retrieval.search(
            SearchRequest(
                query=question,
                scope=AccessScope(user_id=task.user_id),
                top_k=task.settings.passages,
                filters=task.settings.filters,
            ),
            task.settings.retrieval,
        )
        sources = await self._writer.sources(found.passages)
        papers = len({source.paper.id for source in sources})
        await on_step(
            Step(
                name="retrieve",
                milliseconds=since(started),
                detail={"passages": len(sources), "papers": papers, **found.timings_ms},
            )
        )

        claims = []
        if sources:
            started = time.perf_counter()
            draft, used = await self._writer.write(question, sources)
            usage += used
            await on_step(
                Step(
                    name="write",
                    milliseconds=since(started),
                    detail={"claims": len(draft.claims), "answerable": draft.answerable},
                )
            )
            started = time.perf_counter()
            claims = await self._writer.check(draft, sources)
            rejected = [claim for claim in claims if not claim.is_supported]
            await on_step(
                Step(
                    name="check",
                    milliseconds=since(started),
                    detail={"claims": len(claims), "rejected": len(rejected)},
                )
            )
            if rejected:
                started = time.perf_counter()
                draft, used = await self._writer.write(question, sources, rejected=rejected)
                usage += used
                claims = list(better(claims, await self._writer.check(draft, sources)))
                still = sum(not claim.is_supported for claim in claims)
                await on_step(
                    Step(
                        name="repair",
                        milliseconds=since(started),
                        detail={"claims": len(claims), "rejected": still},
                    )
                )

        return ResearchResult(
            answer=decide(claims, usage),
            sources=view_sources(sources),
            resolved_question=question,
            model_id=self._writer.model_id,
            prompt_version=PROMPT_VERSION,
            unavailable=tuple(found.unavailable),
        )
