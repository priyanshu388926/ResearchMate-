"""Evidence about chosen papers, by aspect: approach, datasets, results and limitations."""

from collections import defaultdict
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.documents.access import readable_by
from researchmate.documents.service import DocumentService
from researchmate.domain.models import Chunk, RetrievalSource, ScoredChunk
from researchmate.generation.llm import LanguageModel, LLMError, Usage
from researchmate.generation.verifier import CitationVerifier
from researchmate.graph.extraction import reading_facts
from researchmate.graph.models import EntityKind
from researchmate.infra.db.models import ChunkRow, DocumentRow, GraphFactRow
from researchmate.retrieval.passages import to_chunk

# Reading a paper is a long model call, so one question may start only this many.
MAX_READINGS = 1


class FactAnalyst:
    def __init__(
        self,
        engine: AsyncEngine,
        documents: DocumentService,
        model: LanguageModel,
        verifier: CitationVerifier,
    ) -> None:
        self._engine = engine
        self._documents = documents
        self._model = model
        self._verifier = verifier

    async def evidence(
        self, user_id: UUID, document_ids: Sequence[UUID], kinds: Sequence[EntityKind]
    ) -> tuple[list[ScoredChunk], Usage]:
        """The passages behind each paper's strongest facts, one paper after the other in turn."""
        usage = Usage()
        async with AsyncSession(self._engine) as session:
            rows = await session.execute(
                select(GraphFactRow.document_id, GraphFactRow.kind, ChunkRow)
                .join(ChunkRow, ChunkRow.id == GraphFactRow.chunk_id)
                .join(DocumentRow, DocumentRow.id == GraphFactRow.document_id)
                .where(
                    GraphFactRow.document_id.in_(document_ids),
                    GraphFactRow.kind.in_(kinds),
                    readable_by(user_id),
                )
                .order_by(GraphFactRow.support.desc().nulls_last(), ChunkRow.ordinal)
            )
            stored = [(row[0], row[1], to_chunk(row[2])) for row in rows]
        by_paper: dict[UUID, list[Chunk]] = defaultdict(list)
        for document_id, _, chunk in stored:
            if chunk not in by_paper[document_id]:
                by_paper[document_id].append(chunk)

        # Only the language model extractor finds these, so a paper may not have them yet.
        needs_reading = {EntityKind.LIMITATION, EntityKind.APPROACH, EntityKind.FINDING} & {*kinds}
        unread = [d for d in document_ids if needs_reading and d not in by_paper]
        for document_id in unread[:MAX_READINGS]:
            chunks, used = await self._read(user_id, document_id, kinds)
            by_paper[document_id] = chunks
            usage += used

        queues = [by_paper[d] for d in document_ids if by_paper[d]]
        turns = [
            queue[turn]
            for turn in range(max(map(len, queues), default=0))
            for queue in queues
            if turn < len(queue)
        ]
        return [
            ScoredChunk(chunk=chunk, score=1 / rank, rank=rank, source=RetrievalSource.GRAPH)
            for rank, chunk in enumerate(turns, start=1)
        ], usage

    async def _read(
        self, user_id: UUID, document_id: UUID, kinds: Sequence[EntityKind]
    ) -> tuple[list[Chunk], Usage]:
        async with AsyncSession(self._engine) as session:
            rows = await session.scalars(
                select(ChunkRow)
                .join(DocumentRow)
                .where(ChunkRow.document_id == document_id, readable_by(user_id))
                .order_by(ChunkRow.ordinal)
            )
            chunks = [to_chunk(row) for row in rows]
        papers = await self._documents.summaries([document_id])
        if not chunks or document_id not in papers:
            return [], Usage()
        try:
            outcome = await reading_facts(papers[document_id], chunks, self._model, self._verifier)
        except LLMError:
            return [], Usage()
        by_id = {chunk.id: chunk for chunk in chunks}
        wanted = [fact.chunk_id for fact in outcome.facts if fact.kind in kinds]
        return [by_id[chunk_id] for chunk_id in dict.fromkeys(wanted)], outcome.usage
