"""Facts about papers. Every fact points at the passage it was read from."""

from enum import StrEnum
from uuid import UUID

from pydantic import Field

from researchmate.domain.models import DomainModel


class EntityKind(StrEnum):
    AUTHOR = "author"
    METHOD = "method"
    MODEL = "model"
    DATASET = "dataset"
    METRIC = "metric"
    # One sentence on what the paper proposes or does.
    APPROACH = "approach"
    FINDING = "finding"
    LIMITATION = "limitation"
    PAPER = "paper"


class Relation(StrEnum):
    HAS_AUTHOR = "PAPER_HAS_AUTHOR"
    USES_METHOD = "PAPER_USES_METHOD"
    USES_MODEL = "PAPER_USES_MODEL"
    EVALUATES_ON_DATASET = "PAPER_EVALUATES_ON_DATASET"
    REPORTS_METRIC = "PAPER_REPORTS_METRIC"
    TAKES_APPROACH = "PAPER_TAKES_APPROACH"
    REPORTS_FINDING = "PAPER_REPORTS_FINDING"
    IDENTIFIES_LIMITATION = "PAPER_IDENTIFIES_LIMITATION"
    CITES_PAPER = "PAPER_CITES_PAPER"


RELATION_TO: dict[EntityKind, Relation] = {
    EntityKind.AUTHOR: Relation.HAS_AUTHOR,
    EntityKind.METHOD: Relation.USES_METHOD,
    EntityKind.MODEL: Relation.USES_MODEL,
    EntityKind.DATASET: Relation.EVALUATES_ON_DATASET,
    EntityKind.METRIC: Relation.REPORTS_METRIC,
    EntityKind.APPROACH: Relation.TAKES_APPROACH,
    EntityKind.FINDING: Relation.REPORTS_FINDING,
    EntityKind.LIMITATION: Relation.IDENTIFIES_LIMITATION,
    EntityKind.PAPER: Relation.CITES_PAPER,
}


class Extractor(StrEnum):
    # Matched against a fixed vocabulary.
    VOCABULARY = "vocabulary"
    # Another paper's title found in the bibliography.
    BIBLIOGRAPHY = "bibliography"
    # Written by a language model. The quote is real and an entailment model agreed with the
    # statement, but nobody has reviewed it.
    LANGUAGE_MODEL = "language_model"


class Fact(DomainModel):
    kind: EntityKind
    # Identifies the entity across papers. For a cited paper, its document ID.
    key: str
    name: str
    chunk_id: UUID
    quote: str
    extractor: Extractor
    # Probability from the entailment model. None when the check does not apply.
    support: float | None = None
    # How many passages of the paper mention the entity.
    mentions: int = 1
    attributes: dict[str, str] = Field(default_factory=dict)

    @property
    def relation(self) -> Relation:
        return RELATION_TO[self.kind]
