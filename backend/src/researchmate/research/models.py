"""What goes into a research run and what comes out."""

from collections.abc import Awaitable, Callable
from typing import Literal, Protocol
from uuid import UUID

from pydantic import Field

from researchmate.domain.models import (
    DomainModel,
    NonEmptyStr,
    RetrievalSource,
    SearchFilters,
)
from researchmate.generation.answers import Answer
from researchmate.generation.writer import Turn
from researchmate.retrieval.config import PRESETS, RetrievalConfig

Mode = Literal["direct", "agents"]


class ResearchSettings(DomainModel):
    """Everything that can change an answer, apart from the question and the papers."""

    mode: Mode = "direct"
    retrieval: RetrievalConfig = PRESETS["hybrid_rerank"]
    filters: SearchFilters = SearchFilters()
    passages: int = Field(default=6, ge=1, le=30)


class ResearchTask(DomainModel):
    user_id: UUID
    question: NonEmptyStr = Field(max_length=2000)
    history: tuple[Turn, ...] = ()
    settings: ResearchSettings = ResearchSettings()


class Step(DomainModel):
    """One traceable step. `detail` holds counts and settings, never paper text."""

    name: str
    agent: str | None = None
    milliseconds: float
    detail: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class SourceView(DomainModel):
    """A passage the model was given, for the evidence panel."""

    chunk_id: UUID
    document_id: UUID
    title: str
    authors: tuple[str, ...]
    year: int | None
    section_path: tuple[str, ...]
    page_start: int
    page_end: int
    text: str
    found_by: dict[RetrievalSource, int]


class ResearchResult(DomainModel):
    answer: Answer
    sources: tuple[SourceView, ...]
    # The question after resolving references to earlier turns.
    resolved_question: str
    model_id: str
    prompt_version: str
    # Components that failed and were skipped.
    unavailable: tuple[str, ...] = ()
    # Part of the answer is hidden because the reader lost access to a paper it used.
    withheld: bool = False


type OnStep = Callable[[Step], Awaitable[None]]


class Workflow(Protocol):
    async def run(self, task: ResearchTask, on_step: OnStep) -> ResearchResult: ...


def redact(result: ResearchResult, readable: set[UUID]) -> ResearchResult:
    """Remove everything that came from papers the reader can no longer open.

    A claim is removed if any of its citations is, because its text may repeat that paper.
    """
    used = {source.document_id for source in result.sources}
    if used <= readable:
        return result
    answer = result.answer
    visible = tuple(
        claim
        for claim in answer.claims
        if {c.document_id for c in claim.citations if c.document_id} <= readable
    )
    return result.model_copy(
        update={
            "answer": answer.model_copy(
                update={
                    "claims": visible,
                    # These may repeat a paper without citing it correctly.
                    "removed_claims": (),
                }
            ),
            "sources": tuple(s for s in result.sources if s.document_id in readable),
            "resolved_question": "",
            "withheld": True,
        }
    )
