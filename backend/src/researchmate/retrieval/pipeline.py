"""Retrieve, fuse and rerank, as described by a `RetrievalConfig`."""

import asyncio
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import structlog
from pydantic import Field

from researchmate.core.errors import DependencyUnavailableError
from researchmate.domain.models import (
    DomainModel,
    RetrievalSource,
    ScoredChunk,
    SearchRequest,
)
from researchmate.domain.ports import Reranker, Retriever
from researchmate.retrieval.config import RetrievalConfig
from researchmate.retrieval.fusion import fuse
from researchmate.retrieval.local_bm25 import LocalBM25Retriever

log = structlog.get_logger(__name__)


class RetrievalResult(DomainModel):
    passages: list[ScoredChunk]
    timings_ms: dict[str, float]
    # Components that failed and were skipped. Experiments refuse such results.
    unavailable: list[str] = Field(default_factory=list)


@dataclass
class _Clock:
    timings: dict[str, float] = field(default_factory=dict)

    def record(self, name: str, started: float) -> None:
        self.timings[name] = round((time.perf_counter() - started) * 1000, 2)


class RetrievalPipeline:
    def __init__(
        self,
        *,
        redis_bm25: Retriever,
        local_bm25: LocalBM25Retriever,
        dense: Retriever,
        reranker: Reranker,
        graph: Retriever | None = None,
    ) -> None:
        self._redis_bm25 = redis_bm25
        self._local_bm25 = local_bm25
        self._dense = dense
        self._reranker = reranker
        self._graph = graph

    def _retrievers(self, config: RetrievalConfig) -> dict[RetrievalSource, Retriever]:
        chosen: dict[RetrievalSource, Retriever] = {}
        if config.bm25_weight > 0:
            chosen[RetrievalSource.BM25] = (
                self._redis_bm25
                if config.bm25_engine == "redis"
                else self._local_bm25.with_parameters(k1=config.k1, b=config.b)
            )
        if config.dense_weight > 0:
            chosen[RetrievalSource.DENSE] = self._dense
        if config.graph_weight > 0:
            if self._graph is None:
                raise DependencyUnavailableError("Graph retrieval is not available.")
            chosen[RetrievalSource.GRAPH] = self._graph
        return chosen

    async def search(
        self, request: SearchRequest, config: RetrievalConfig, *, strict: bool = False
    ) -> RetrievalResult:
        """Run the configured retrievers together.

        If one fails, the others still answer and the failure is reported. With `strict`,
        any failure is raised, so an experiment never records a degraded run.
        """
        clock = _Clock()
        began = time.perf_counter()
        wide = request.model_copy(update={"top_k": max(config.candidates, request.top_k)})

        async def run(source: RetrievalSource, retriever: Retriever) -> list[ScoredChunk]:
            started = time.perf_counter()
            hits = await retriever.search(wide)
            clock.record(source.value, started)
            return hits

        retrievers = self._retrievers(config)
        outcomes = await asyncio.gather(
            *(run(source, retriever) for source, retriever in retrievers.items()),
            return_exceptions=True,
        )
        rankings: dict[RetrievalSource, list[ScoredChunk]] = {}
        unavailable: list[str] = []
        for source, outcome in zip(retrievers, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                if strict or not isinstance(outcome, Exception):
                    raise outcome
                log.warning("retriever_failed", retriever=source, error=type(outcome).__name__)
                unavailable.append(source.value)
            else:
                rankings[source] = outcome
        if not rankings:
            raise DependencyUnavailableError("Search is temporarily unavailable.")

        started = time.perf_counter()
        weights: Mapping[RetrievalSource, float] = {
            RetrievalSource.BM25: config.bm25_weight,
            RetrievalSource.DENSE: config.dense_weight,
            RetrievalSource.GRAPH: config.graph_weight,
        }
        passages = fuse(rankings, weights, k=config.rrf_k)
        clock.record("fusion", started)

        if config.rerank and passages:
            started = time.perf_counter()
            try:
                passages = await self._rerank(request.query, passages, config.rerank_depth)
            except Exception as error:
                if strict:
                    raise
                log.warning("reranker_failed", error=type(error).__name__)
                unavailable.append("reranker")
            clock.record("rerank", started)

        clock.record("total", began)
        return RetrievalResult(
            passages=passages[: request.top_k], timings_ms=clock.timings, unavailable=unavailable
        )

    async def _rerank(
        self, query: str, passages: list[ScoredChunk], depth: int
    ) -> list[ScoredChunk]:
        """Reorder the first `depth` passages. The rest keep their order below them."""
        head, tail = passages[:depth], passages[depth:]
        scores = await self._reranker.score(query, [hit.chunk.text for hit in head])
        ordered = sorted(zip(head, scores, strict=True), key=lambda pair: (-pair[1], pair[0].rank))
        reranked = [
            hit.model_copy(update={"score": score, "source": RetrievalSource.RERANKED})
            for hit, score in ordered
        ]
        return [
            hit.model_copy(update={"rank": rank})
            for rank, hit in enumerate([*reranked, *tail], start=1)
        ]
