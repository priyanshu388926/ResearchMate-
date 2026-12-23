"""The shape of a verified answer."""

from enum import StrEnum
from uuid import UUID

from researchmate.domain.models import DomainModel
from researchmate.generation.llm import Usage


class ClaimKind(StrEnum):
    # The paper says this.
    SOURCE = "source"
    # The model concluded this from what the papers say.
    INTERPRETATION = "interpretation"


class CitationCheck(StrEnum):
    # The passage exists, contains the quote and supports the claim.
    VALID = "valid"
    # Interpretations only: the quote is real, but the passage does not state the conclusion.
    RELATED = "related"
    UNKNOWN_SOURCE = "unknown_source"
    QUOTE_NOT_FOUND = "quote_not_found"
    NUMBER_NOT_IN_SOURCE = "number_not_in_source"
    NOT_SUPPORTED = "not_supported"


class Citation(DomainModel):
    """Everything except `quote` comes from the database, never from the model."""

    chunk_id: UUID | None
    document_id: UUID | None
    title: str | None
    authors: tuple[str, ...] = ()
    year: int | None = None
    section_path: tuple[str, ...] = ()
    page_start: int | None = None
    page_end: int | None = None
    quote: str
    check: CitationCheck
    # Probability from the entailment model that the passage supports the claim.
    support: float | None = None


class Claim(DomainModel):
    text: str
    kind: ClaimKind
    citations: tuple[Citation, ...]

    @property
    def is_supported(self) -> bool:
        """An interpretation may go beyond its sources, but every quote it cites must be real."""
        checks = {citation.check for citation in self.citations}
        if self.kind is ClaimKind.INTERPRETATION:
            return bool(checks) and checks <= {CitationCheck.VALID, CitationCheck.RELATED}
        return CitationCheck.VALID in checks


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class Answer(DomainModel):
    status: AnswerStatus
    claims: tuple[Claim, ...] = ()
    # Shown separately, so a reader can see what was held back and why.
    removed_claims: tuple[Claim, ...] = ()
    usage: Usage = Usage()
