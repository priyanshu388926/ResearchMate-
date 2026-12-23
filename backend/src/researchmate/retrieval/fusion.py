"""Weighted Reciprocal Rank Fusion."""

from collections.abc import Mapping, Sequence
from uuid import UUID

from researchmate.domain.models import RetrievalSource, ScoredChunk


def fuse(
    rankings: Mapping[RetrievalSource, Sequence[ScoredChunk]],
    weights: Mapping[RetrievalSource, float],
    *,
    k: int,
) -> list[ScoredChunk]:
    """Score each chunk by the sum of weight / (k + rank) over the lists that contain it.

    Ranks are used because BM25 scores and cosine similarities have different scales.
    Ties are broken by chunk ID, so the same input always gives the same order.
    """
    scores: dict[UUID, float] = {}
    found_by: dict[UUID, dict[RetrievalSource, int]] = {}
    chunks = {}
    for source, hits in rankings.items():
        for hit in hits:
            chunks[hit.chunk.id] = hit.chunk
            scores[hit.chunk.id] = scores.get(hit.chunk.id, 0.0) + weights[source] / (k + hit.rank)
            found_by.setdefault(hit.chunk.id, {})[source] = hit.rank

    fused: list[ScoredChunk] = []
    texts: set[str] = set()
    for chunk_id in sorted(scores, key=lambda i: (-scores[i], i)):
        chunk = chunks[chunk_id]
        # The same paper uploaded by two people gives equal passages with different IDs.
        text = " ".join(chunk.text.lower().split())
        if text in texts:
            continue
        texts.add(text)
        fused.append(
            ScoredChunk(
                chunk=chunk,
                score=scores[chunk_id],
                rank=len(fused) + 1,
                source=RetrievalSource.FUSED,
                found_by=found_by[chunk_id],
            )
        )
    return fused
