"""Core value types shared by ingestion, retrieval, generation and evaluation."""

from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DomainModel(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", json_schema_serialization_defaults_required=True
    )


class Visibility(StrEnum):
    PRIVATE = "private"
    PUBLIC = "public"


class DocumentStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class JobKind(StrEnum):
    # Make a paper searchable.
    INGEST = "ingest"
    # Read facts for the knowledge graph. Slower, so the paper is usable before it runs.
    ENRICH = "enrich"


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class SectionKind(StrEnum):
    BODY = "body"
    # Kept for the citation graph, but excluded from search: a bibliography matches
    # almost any keyword and supports no claim.
    REFERENCES = "references"


class RetrievalSource(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    GRAPH = "graph"
    FUSED = "fused"
    RERANKED = "reranked"


class Chunk(DomainModel):
    """A passage that can always be traced to its document and pages."""

    id: UUID
    document_id: UUID
    ordinal: int = Field(ge=0)
    text: NonEmptyStr
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section_path: tuple[str, ...] = ()
    kind: SectionKind = SectionKind.BODY

    @model_validator(mode="after")
    def _pages_in_order(self) -> Self:
        if self.page_end < self.page_start:
            raise ValueError("page_end must not be before page_start")
        return self


class AccessScope(DomainModel):
    """Who is asking. Retrieval needs one, so an unscoped search cannot be expressed."""

    user_id: UUID


class SearchFilters(DomainModel):
    document_ids: frozenset[UUID] | None = None
    year_from: int | None = None
    year_to: int | None = None


class SearchRequest(DomainModel):
    query: NonEmptyStr = Field(max_length=2000)
    scope: AccessScope
    top_k: int = Field(default=10, ge=1, le=200)
    filters: SearchFilters = SearchFilters()


class ScoredChunk(DomainModel):
    """A search hit. Scores from different sources are not comparable; ranks are."""

    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
    source: RetrievalSource
    # Rank in each retriever that found it, to explain why a passage was returned.
    found_by: dict[RetrievalSource, int] = Field(default_factory=dict)
