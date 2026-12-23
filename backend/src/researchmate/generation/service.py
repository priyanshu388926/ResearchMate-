"""The steps that turn passages into a verified answer."""

from collections.abc import Sequence

from researchmate.documents.service import DocumentService
from researchmate.domain.models import ScoredChunk
from researchmate.generation.answers import (
    Answer,
    AnswerStatus,
    CitationCheck,
    Claim,
    ClaimKind,
)
from researchmate.generation.llm import LanguageModel, Usage
from researchmate.generation.verifier import CitationVerifier
from researchmate.generation.writer import (
    Draft,
    Source,
    Turn,
    number_sources,
    rewrite_question,
    write_draft,
)

_PROBLEMS = {
    CitationCheck.UNKNOWN_SOURCE: "it cites a source number that does not exist",
    CitationCheck.QUOTE_NOT_FOUND: "its quote is not word for word in the cited source",
    CitationCheck.NUMBER_NOT_IN_SOURCE: "it contains a number that is not in the cited source",
    CitationCheck.NOT_SUPPORTED: "the cited source does not support it",
}


def repair_request(rejected: Sequence[Claim]) -> str:
    lines = []
    for claim in rejected:
        problems = sorted({_PROBLEMS[c.check] for c in claim.citations if c.check in _PROBLEMS})
        lines.append(f"- {claim.text} ({'; '.join(problems) or 'it has no citation'})")
    return (
        "A check rejected these claims from an earlier draft:\n"
        + "\n".join(lines)
        + "\nWrite the answer again. Correct these claims, or leave them out if the sources do "
        "not support them."
    )


def decide(claims: Sequence[Claim], usage: Usage) -> Answer:
    """Keep supported claims only. Interpretations need at least one stated fact beside them."""
    has_fact = any(c.is_supported and c.kind is ClaimKind.SOURCE for c in claims)
    kept = [claim for claim in claims if has_fact and claim.is_supported]
    # A failed citation next to a valid one is dropped, so readers never see it as evidence.
    good = {CitationCheck.VALID, CitationCheck.RELATED}
    shown = tuple(
        claim.model_copy(update={"citations": tuple(c for c in claim.citations if c.check in good)})
        for claim in kept
    )
    return Answer(
        status=AnswerStatus.ANSWERED if kept else AnswerStatus.INSUFFICIENT_EVIDENCE,
        claims=shown,
        removed_claims=tuple(claim for claim in claims if claim not in kept),
        usage=usage,
    )


class AnswerWriter:
    """The steps of answering. A workflow decides when to run them."""

    def __init__(
        self, model: LanguageModel, verifier: CitationVerifier, documents: DocumentService
    ) -> None:
        self._model = model
        self._verifier = verifier
        self._documents = documents

    @property
    def model_id(self) -> str:
        return self._model.model_id

    async def sources(self, passages: Sequence[ScoredChunk]) -> list[Source]:
        papers = await self._documents.summaries({p.chunk.document_id for p in passages})
        return number_sources(passages, papers)

    async def write(
        self, question: str, sources: Sequence[Source], *, rejected: Sequence[Claim] = ()
    ) -> tuple[Draft, Usage]:
        feedback = repair_request(rejected) if rejected else ""
        return await write_draft(self._model, question, sources, feedback=feedback)

    async def check(self, draft: Draft, sources: Sequence[Source]) -> list[Claim]:
        return await self._verifier.verify(draft.claims, sources) if draft.answerable else []

    async def standalone_question(
        self, question: str, history: Sequence[Turn]
    ) -> tuple[str, Usage]:
        return await rewrite_question(self._model, question, history)


def better(first: Sequence[Claim], second: Sequence[Claim]) -> Sequence[Claim]:
    """The draft with more supported claims. On a tie, the second, which had feedback."""
    count_first = sum(claim.is_supported for claim in first)
    count_second = sum(claim.is_supported for claim in second)
    return second if count_second >= count_first else first
