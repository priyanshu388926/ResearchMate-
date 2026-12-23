"""Turns one uploaded PDF into searchable chunks."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.core.config import Settings
from researchmate.documents.access import index_readers
from researchmate.domain.ids import chunk_id
from researchmate.domain.models import Chunk, DocumentStatus, SectionKind
from researchmate.domain.ports import Embedder
from researchmate.infra.db.models import ChunkRow, DocumentRow
from researchmate.infra.search_index import ChunkIndex
from researchmate.infra.storage import FileStorage
from researchmate.ingestion.chunker import Chunker
from researchmate.ingestion.document import ParseError
from researchmate.ingestion.isolated import parse_isolated

ReportStage = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class IngestionPipeline:
    settings: Settings
    engine: AsyncEngine
    storage: FileStorage
    chunker: Chunker
    embedder: Embedder
    index: ChunkIndex

    async def run(self, document_id: UUID, report: ReportStage) -> int:
        """Process a document and return its number of chunks. Safe to run again."""
        await report("parsing")
        parsed = await parse_isolated(
            self.storage.path_for(document_id),
            max_pages=self.settings.max_pages,
            timeout_seconds=self.settings.parse_timeout_seconds,
        )

        await report("chunking")
        drafts = self.chunker.split(parsed.sections)
        if not any(draft.kind is SectionKind.BODY for draft in drafts):
            raise ParseError("no_text_layer")
        fingerprint = self.chunker.fingerprint
        chunks = [
            Chunk(
                id=chunk_id(document_id, fingerprint, draft.ordinal),
                document_id=document_id,
                **draft.model_dump(exclude={"token_count"}),
            )
            for draft in drafts
        ]

        await report("embedding")
        # The section gives context that a passage alone may lack, such as "Results".
        vectors = await self.embedder.embed_passages(
            [
                f"{' > '.join(c.section_path)}\n{c.text}" if c.section_path else c.text
                for c in chunks
            ]
        )

        await report("indexing")
        async with AsyncSession(self.engine) as session, session.begin():
            # The lock serializes this with deletion and permission changes.
            document = await session.scalar(
                select(DocumentRow).where(DocumentRow.id == document_id).with_for_update()
            )
            if document is None:
                return 0
            # What the user typed wins over what was extracted.
            document.title = document.title or parsed.title
            document.authors = document.authors or list(parsed.authors)
            document.year = document.year or parsed.year
            document.arxiv_id = document.arxiv_id or parsed.arxiv_id
            document.doi = document.doi or parsed.doi
            document.page_count = parsed.page_count
            document.outline = [
                {"path": list(s.path), "page": s.page} for s in parsed.sections if s.path
            ]
            document.status = DocumentStatus.READY
            await session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            session.add_all(
                ChunkRow(
                    id=chunk.id,
                    document_id=document_id,
                    chunker_fingerprint=fingerprint,
                    ordinal=chunk.ordinal,
                    text=chunk.text,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section_path=list(chunk.section_path),
                    kind=chunk.kind,
                    token_count=draft.token_count,
                )
                for chunk, draft in zip(chunks, drafts, strict=True)
            )
            await session.flush()
            await self.index.replace_document(
                document_id,
                chunks,
                vectors,
                readers=await index_readers(session, document),
                year=document.year,
            )
        return len(chunks)
