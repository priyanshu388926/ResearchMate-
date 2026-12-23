"""Measures how often the support check accepts true and false statements.

`claims.json` pairs short quotes from the papers with one true and one false statement each.
"""

import json
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from researchmate.bootstrap import Services
from researchmate.domain.models import RetrievalSource, ScoredChunk
from researchmate.evaluation.runs import describe, save_run
from researchmate.generation.writer import DraftCitation, DraftClaim
from researchmate.infra.db.models import ChunkRow
from researchmate.retrieval.passages import to_chunk


async def run_checks(services: Services) -> None:
    folder = services.settings.evaluation_dir
    rows: list[dict[str, Any]] = []
    for pair in json.loads((folder / "claims.json").read_text()):
        async with AsyncSession(services.engine) as session:
            row = await session.get_one(ChunkRow, UUID(pair["chunk_id"]))
        passage = ScoredChunk(chunk=to_chunk(row), score=1, rank=1, source=RetrievalSource.RERANKED)
        sources = await services.writer.sources([passage])
        citation = DraftCitation(source=1, quote=pair["quote"])
        drafts = [
            DraftClaim(text=pair[kind], kind="source", citations=[citation])
            for kind in ("true", "false")
        ]
        for kind, claim in zip(
            ("true", "false"), await services.verifier.verify(drafts, sources), strict=True
        ):
            rows.append(
                {
                    "chunk_id": pair["chunk_id"],
                    "statement": claim.text,
                    "is_true": kind == "true",
                    "check": claim.citations[0].check,
                    "support": claim.citations[0].support,
                    "accepted": claim.is_supported,
                }
            )
    about = describe(services.settings, threshold=services.settings.support_threshold)
    save_run("checks", about, rows, folder)
