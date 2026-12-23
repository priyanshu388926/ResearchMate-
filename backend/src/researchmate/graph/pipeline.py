"""Reads one paper's facts, saves them and updates the graph."""

from dataclasses import dataclass
from uuid import UUID

import structlog
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.core.config import Settings
from researchmate.documents.service import PaperSummary
from researchmate.domain.models import DocumentStatus, SectionKind
from researchmate.generation.entailment import SupportJudge
from researchmate.generation.llm import LanguageModel, LLMError
from researchmate.generation.verifier import CitationVerifier
from researchmate.graph.extraction import (
    citation_facts,
    reading_facts,
    vocabulary_facts,
)
from researchmate.graph.models import Extractor, Fact
from researchmate.graph.store import GraphStore
from researchmate.infra.db.models import ChunkRow, DocumentRow, GraphFactRow
from researchmate.ingestion.pipeline import ReportStage
from researchmate.retrieval.passages import to_chunk

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class EnrichmentPipeline:
    settings: Settings
    engine: AsyncEngine
    store: GraphStore
    judge: SupportJudge
    verifier: CitationVerifier
    model: LanguageModel

    async def run(self, document_id: UUID, report: ReportStage) -> int:
        """Returns the number of facts. Safe to run again."""
        async with AsyncSession(self.engine) as session:
            document = await session.get(DocumentRow, document_id)
            if document is None:
                return 0
            paper = PaperSummary.model_validate(document)
            rows = await session.scalars(
                select(ChunkRow)
                .where(ChunkRow.document_id == document_id)
                .order_by(ChunkRow.ordinal)
            )
            chunks = [to_chunk(row) for row in rows]

        await report("reading_vocabulary")
        facts = await vocabulary_facts(
            chunks, self.judge, threshold=self.settings.support_threshold
        )
        if self.model.model_id != "none" and chunks:
            await report("reading_with_model")
            try:
                outcome = await reading_facts(paper, chunks, self.model, self.verifier)
            except LLMError as error:
                # The other facts are still worth keeping.
                log.warning("paper_reading_failed", reason=error.reason)
            else:
                facts += outcome.facts
                log.info(
                    "paper_read",
                    kept=len(outcome.facts),
                    rejected=outcome.rejected,
                    output_tokens=outcome.usage.output_tokens,
                )

        await report("linking")
        await self._save(document_id, facts)
        citing = await self._link_citations(document_id)
        await self.store.ensure()
        for changed in {document_id, *citing}:
            await self.store.sync_paper(changed)
        return len(facts)

    async def _save(self, document_id: UUID, facts: list[Fact]) -> None:
        async with AsyncSession(self.engine) as session, session.begin():
            # Reprocessing may have replaced the chunks while the facts were being read.
            current = set(
                await session.scalars(
                    select(ChunkRow.id).where(ChunkRow.document_id == document_id).with_for_update()
                )
            )
            await session.execute(
                delete(GraphFactRow).where(
                    GraphFactRow.document_id == document_id,
                    GraphFactRow.extractor != Extractor.BIBLIOGRAPHY,
                )
            )
            session.add_all(_row(document_id, f) for f in facts if f.chunk_id in current)

    async def _link_citations(self, document_id: UUID) -> set[UUID]:
        """Link this paper with the library in both directions. Returns papers that cite it."""
        async with AsyncSession(self.engine) as session, session.begin():
            ready = await session.execute(
                select(DocumentRow.id, DocumentRow.title).where(
                    DocumentRow.status == DocumentStatus.READY, DocumentRow.title.is_not(None)
                )
            )
            titles = {row[0]: row[1] for row in ready}
            references = await session.scalars(
                select(ChunkRow)
                .where(ChunkRow.kind == SectionKind.REFERENCES)
                .order_by(ChunkRow.document_id, ChunkRow.ordinal)
            )
            by_paper: dict[UUID, list[ChunkRow]] = {}
            for row in references:
                by_paper.setdefault(row.document_id, []).append(row)

            await session.execute(
                delete(GraphFactRow).where(
                    GraphFactRow.extractor == Extractor.BIBLIOGRAPHY,
                    (GraphFactRow.document_id == document_id)
                    | (GraphFactRow.entity_key == str(document_id)),
                )
            )
            citing: set[UUID] = set()
            for source, rows in by_paper.items():
                wanted = titles if source == document_id else {document_id: titles.get(document_id)}
                others = {key: t for key, t in wanted.items() if key != source and t}
                found = citation_facts([to_chunk(row) for row in rows], others)
                session.add_all(_row(source, fact) for fact in found)
                if found:
                    citing.add(source)
        return citing


def _row(document_id: UUID, fact: Fact) -> GraphFactRow:
    return GraphFactRow(
        document_id=document_id,
        chunk_id=fact.chunk_id,
        kind=fact.kind,
        entity_key=fact.key,
        name=fact.name,
        quote=fact.quote,
        extractor=fact.extractor,
        support=fact.support,
        mentions=fact.mentions,
        attributes=fact.attributes,
    )
