"""Loads ranked chunks from PostgreSQL and enforces permissions a second time."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import ColumnElement, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.documents.access import readable_by
from researchmate.domain.models import (
    Chunk,
    RetrievalSource,
    ScoredChunk,
    SearchFilters,
    SearchRequest,
    SectionKind,
)
from researchmate.infra.db.models import ChunkRow, DocumentRow


def document_conditions(user_id: UUID, filters: SearchFilters) -> list[ColumnElement[bool]]:
    conditions = [readable_by(user_id)]
    if filters.document_ids is not None:
        conditions.append(DocumentRow.id.in_(filters.document_ids))
    if filters.year_from is not None:
        conditions.append(DocumentRow.year >= filters.year_from)
    if filters.year_to is not None:
        conditions.append(DocumentRow.year <= filters.year_to)
    return conditions


def to_chunk(row: ChunkRow) -> Chunk:
    return Chunk(
        id=row.id,
        document_id=row.document_id,
        ordinal=row.ordinal,
        text=row.text,
        page_start=row.page_start,
        page_end=row.page_end,
        section_path=tuple(row.section_path),
        kind=SectionKind(row.kind),
    )


async def load_ranked(
    engine: AsyncEngine,
    request: SearchRequest,
    ranked: Sequence[tuple[UUID, float]],
    source: RetrievalSource,
) -> list[ScoredChunk]:
    """Keep the given order. Drop anything PostgreSQL says this user may not read.

    The search index applies the same rules, but it is a copy. If it is ever out of date,
    this check is what prevents a leak.
    """
    async with AsyncSession(engine) as session:
        rows = await session.scalars(
            select(ChunkRow)
            .join(DocumentRow)
            .where(
                ChunkRow.id.in_([chunk_id for chunk_id, _ in ranked]),
                *document_conditions(request.scope.user_id, request.filters),
            )
        )
        chunks = {row.id: to_chunk(row) for row in rows}
    kept = [(chunks[chunk_id], score) for chunk_id, score in ranked if chunk_id in chunks]
    return [
        ScoredChunk(chunk=chunk, score=score, rank=rank, source=source)
        for rank, (chunk, score) in enumerate(kept, start=1)
    ]
