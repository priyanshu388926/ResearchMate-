"""Passage search."""

from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel, Field

from researchmate.api.dependencies import CurrentUser, ServicesDep
from researchmate.domain.models import (
    AccessScope,
    NonEmptyStr,
    RetrievalSource,
    SearchFilters,
    SearchRequest,
)
from researchmate.retrieval.config import PRESETS, PresetName, RetrievalConfig

router = APIRouter(prefix="/search", tags=["search"])


class SearchBody(BaseModel):
    query: NonEmptyStr = Field(max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    filters: SearchFilters = SearchFilters()
    preset: PresetName = "hybrid_rerank"
    config: RetrievalConfig | None = Field(
        default=None, description="Overrides the preset when given."
    )


class PassageView(BaseModel):
    chunk_id: UUID
    document_id: UUID
    title: str | None
    authors: list[str]
    year: int | None
    section_path: list[str]
    page_start: int
    page_end: int
    text: str
    score: float
    rank: int
    found_by: dict[RetrievalSource, int]


class SearchResponse(BaseModel):
    passages: list[PassageView]
    timings_ms: dict[str, float]
    unavailable: list[str]


@router.post("")
async def search(body: SearchBody, user: CurrentUser, services: ServicesDep) -> SearchResponse:
    """Find passages in papers the caller may read."""
    request = SearchRequest(
        query=body.query,
        scope=AccessScope(user_id=user.id),
        top_k=body.top_k,
        filters=body.filters,
    )
    result = await services.retrieval.search(request, body.config or PRESETS[body.preset])
    papers = await services.documents.summaries({p.chunk.document_id for p in result.passages})
    views = []
    for hit in result.passages:
        chunk, paper = hit.chunk, papers[hit.chunk.document_id]
        views.append(
            PassageView(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                title=paper.title,
                authors=paper.authors,
                year=paper.year,
                section_path=list(chunk.section_path),
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                text=chunk.text,
                score=hit.score,
                rank=hit.rank,
                found_by=hit.found_by,
            )
        )
    return SearchResponse(
        passages=views, timings_ms=result.timings_ms, unavailable=result.unavailable
    )
