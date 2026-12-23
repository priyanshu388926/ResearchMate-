"""What the graph and comparison screens read. Applies the same access rules as search."""

from collections.abc import Collection
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.core.errors import NotFoundError
from researchmate.documents.service import DocumentService
from researchmate.domain.models import SearchFilters
from researchmate.graph.models import EntityKind, Extractor
from researchmate.graph.store import GraphStore, GraphView
from researchmate.infra.db.models import ChunkRow, DocumentRow, GraphFactRow
from researchmate.retrieval.passages import document_conditions


class FactView(BaseModel):
    kind: EntityKind
    key: str
    name: str
    quote: str
    chunk_id: UUID
    page_start: int
    page_end: int
    extractor: Extractor
    support: float | None
    mentions: int
    attributes: dict[str, str]


class PaperFacts(BaseModel):
    document_id: UUID
    title: str
    authors: list[str]
    year: int | None
    facts: list[FactView]


class GraphService:
    def __init__(self, engine: AsyncEngine, documents: DocumentService, store: GraphStore) -> None:
        self._engine = engine
        self._documents = documents
        self._store = store

    async def view(
        self,
        user_id: UUID,
        *,
        topic: str | None,
        document_ids: Collection[UUID] | None,
        kinds: Collection[EntityKind],
        min_papers: int,
    ) -> GraphView:
        filters = SearchFilters(
            document_ids=None if document_ids is None else frozenset(document_ids)
        )
        conditions = document_conditions(user_id, filters)
        if topic:
            conditions.append(DocumentRow.topic == topic)
        async with AsyncSession(self._engine) as session:
            papers = (await session.scalars(select(DocumentRow.id).where(*conditions))).all()
        return await self._store.view(papers, kinds, min_papers=min_papers)

    async def facts(self, user_id: UUID, document_ids: Collection[UUID]) -> list[PaperFacts]:
        """Facts with their evidence, in the order the papers were asked for."""
        readable = await self._documents.readable_ids(user_id, document_ids)
        if set(document_ids) - readable:
            raise NotFoundError("No such paper.")
        papers = await self._documents.summaries(document_ids)
        async with AsyncSession(self._engine) as session:
            rows = await session.execute(
                select(GraphFactRow, ChunkRow.page_start, ChunkRow.page_end)
                .join(ChunkRow, ChunkRow.id == GraphFactRow.chunk_id)
                .where(GraphFactRow.document_id.in_(document_ids))
                .order_by(
                    GraphFactRow.kind,
                    GraphFactRow.mentions.desc(),
                    GraphFactRow.entity_key,
                    GraphFactRow.support.desc(),
                )
            )
            found = rows.all()
            # A cited paper that the reader may not open must not be named.
            cited = {UUID(row[0].entity_key) for row in found if row[0].kind == EntityKind.PAPER}
        visible = await self._documents.readable_ids(user_id, cited) if cited else set()
        facts: dict[UUID, list[FactView]] = {document_id: [] for document_id in document_ids}
        for row, page_start, page_end in found:
            if row.kind == EntityKind.PAPER and UUID(row.entity_key) not in visible:
                continue
            facts[row.document_id].append(
                FactView(
                    kind=EntityKind(row.kind),
                    key=row.entity_key,
                    name=row.name,
                    quote=row.quote,
                    chunk_id=row.chunk_id,
                    page_start=page_start,
                    page_end=page_end,
                    extractor=Extractor(row.extractor),
                    support=row.support,
                    mentions=row.mentions,
                    attributes=row.attributes,
                )
            )
        return [
            PaperFacts(
                document_id=document_id,
                title=papers[document_id].title or papers[document_id].filename,
                authors=papers[document_id].authors,
                year=papers[document_id].year,
                facts=facts[document_id],
            )
            for document_id in facts
        ]
