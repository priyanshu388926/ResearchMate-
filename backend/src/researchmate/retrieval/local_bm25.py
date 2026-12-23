"""BM25 with `k1` and `b` chosen per query.

Redis does not expose these parameters. This version keeps term counts in memory as a sparse
matrix and computes scores at query time, so a parameter sweep needs no re-indexing. It suits
corpora of up to a few hundred thousand passages; beyond that, use the Redis version.
"""

import asyncio
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from uuid import UUID

import numpy as np
import snowballstemmer
from numpy.typing import NDArray
from scipy.sparse import csc_matrix
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.domain.models import (
    RetrievalSource,
    ScoredChunk,
    SearchRequest,
    SectionKind,
)
from researchmate.infra.db.models import ChunkRow, DocumentRow
from researchmate.infra.search_index import ChunkIndex
from researchmate.retrieval.passages import document_conditions, load_ranked

# The same list Redis uses, so the two versions differ only in scoring.
STOPWORDS = frozenset(
    """
    a is the an and are as at be but by for if in into it no not of on or such that their
    then there these they this to was will with
    """.split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    stemmer = snowballstemmer.stemmer("english")
    words = [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]
    stems: list[str] = stemmer.stemWords(words)
    return stems


@dataclass(frozen=True)
class BM25Matrix:
    counts: csc_matrix  # passages x terms
    lengths: NDArray[np.float64]
    vocabulary: dict[str, int]

    @classmethod
    def build(cls, texts: Sequence[str]) -> "BM25Matrix":
        vocabulary: dict[str, int] = {}
        rows, columns, values = [], [], []
        lengths = np.zeros(len(texts))
        for row, text in enumerate(texts):
            terms = tokenize(text)
            lengths[row] = len(terms)
            for term, count in Counter(terms).items():
                rows.append(row)
                columns.append(vocabulary.setdefault(term, len(vocabulary)))
                values.append(float(count))
        shape = (len(texts), len(vocabulary))
        return cls(csc_matrix((values, (rows, columns)), shape=shape), lengths, vocabulary)

    def scores(self, query: str, *, k1: float, b: float) -> NDArray[np.float64]:
        total = len(self.lengths)
        scores = np.zeros(total)
        if total == 0:
            return scores
        normalizer = k1 * (1 - b + b * self.lengths / max(self.lengths.mean(), 1e-9))
        for term in set(tokenize(query)):
            column = self.vocabulary.get(term)
            if column is None:
                continue
            start, end = self.counts.indptr[column], self.counts.indptr[column + 1]
            rows, counts = self.counts.indices[start:end], self.counts.data[start:end]
            matching = end - start
            idf = np.log(1 + (total - matching + 0.5) / (matching + 0.5))
            scores[rows] += idf * counts * (k1 + 1) / (counts + normalizer[rows])
        return scores


@dataclass(frozen=True)
class _Snapshot:
    version: int
    chunk_ids: list[UUID]
    document_ids: list[UUID]
    matrix: BM25Matrix


class LocalBM25Retriever:
    def __init__(self, engine: AsyncEngine, index: ChunkIndex) -> None:
        self._engine = engine
        self._index = index
        self._snapshot: _Snapshot | None = None
        self._lock = asyncio.Lock()

    def with_parameters(self, *, k1: float, b: float) -> "TunedBM25":
        return TunedBM25(self, k1=k1, b=b)

    async def _current(self) -> _Snapshot:
        version = await self._index.corpus_version()
        async with self._lock:
            if self._snapshot is None or self._snapshot.version != version:
                async with AsyncSession(self._engine) as session:
                    rows = (
                        await session.execute(
                            select(ChunkRow.id, ChunkRow.document_id, ChunkRow.text)
                            .where(ChunkRow.kind == SectionKind.BODY)
                            .order_by(ChunkRow.id)
                        )
                    ).all()
                build: Callable[[Sequence[str]], BM25Matrix] = BM25Matrix.build
                matrix = await asyncio.to_thread(build, [row.text for row in rows])
                self._snapshot = _Snapshot(
                    version, [row.id for row in rows], [row.document_id for row in rows], matrix
                )
            return self._snapshot

    async def search(self, request: SearchRequest, *, k1: float, b: float) -> list[ScoredChunk]:
        snapshot = await self._current()
        async with AsyncSession(self._engine) as session:
            allowed = set(
                await session.scalars(
                    select(DocumentRow.id).where(
                        *document_conditions(request.scope.user_id, request.filters)
                    )
                )
            )
        scores = snapshot.matrix.scores(request.query, k1=k1, b=b)
        permitted = np.fromiter(
            (d in allowed for d in snapshot.document_ids), dtype=bool, count=len(scores)
        )
        scores = np.where(permitted, scores, 0.0)
        best = np.argsort(-scores, kind="stable")[: request.top_k]
        ranked = [(snapshot.chunk_ids[i], float(scores[i])) for i in best if scores[i] > 0]
        return await load_ranked(self._engine, request, ranked, RetrievalSource.BM25)


@dataclass(frozen=True)
class TunedBM25:
    """A `Retriever` with fixed parameters."""

    retriever: LocalBM25Retriever
    k1: float
    b: float

    async def search(self, request: SearchRequest) -> list[ScoredChunk]:
        return await self.retriever.search(request, k1=self.k1, b=self.b)
