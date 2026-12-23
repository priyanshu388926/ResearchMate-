"""BM25 and dense retrieval on the Redis index."""

import re
from typing import Any
from uuid import UUID

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine

from researchmate.domain.models import (
    RetrievalSource,
    ScoredChunk,
    SearchRequest,
    SectionKind,
)
from researchmate.domain.ports import Embedder
from researchmate.infra.search_index import PUBLIC_READER, ChunkIndex, pack_vector
from researchmate.retrieval.passages import load_ranked

_MAX_QUERY_TERMS = 64


def filter_expression(request: SearchRequest) -> str:
    """Built only from UUIDs, integers and constants, so nothing in it needs escaping."""
    filters = request.filters
    parts = [
        f"@readers:{{{PUBLIC_READER}|{request.scope.user_id.hex}}}",
        f"@kind:{{{SectionKind.BODY.value}}}",
    ]
    if filters.document_ids is not None:
        parts.append(f"@document_id:{{{'|'.join(sorted(d.hex for d in filters.document_ids))}}}")
    if filters.year_from is not None or filters.year_to is not None:
        low = "-inf" if filters.year_from is None else filters.year_from
        high = "+inf" if filters.year_to is None else filters.year_to
        parts.append(f"@year:[{low} {high}]")
    return " ".join(parts)


def keyword_expression(query: str) -> str | None:
    r"""Match any word of the question. Only \w+ is kept, so no query syntax gets through."""
    words = list(dict.fromkeys(re.findall(r"\w+", query.lower())))[:_MAX_QUERY_TERMS]
    return f"({'|'.join(words)})" if words else None


def _matches_nothing(request: SearchRequest) -> bool:
    # An empty tag list is a syntax error in Redis, and the answer is known anyway.
    return request.filters.document_ids is not None and not request.filters.document_ids


async def _search(redis: Redis, *arguments: Any) -> list[tuple[UUID, float]]:
    """Return (chunk ID, score) pairs, best first."""
    reply: Any = await redis.execute_command("FT.SEARCH", *arguments)  # type: ignore[no-untyped-call]
    return parse_hits(reply)


def _decode(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def parse_hits(reply: Any) -> list[tuple[UUID, float]]:
    if isinstance(reply, dict):
        named = {_decode(key): value for key, value in reply.items()}
        hits = []
        for result in named["results"]:
            entry = {_decode(key): value for key, value in result.items()}
            hits.append((_chunk_id(entry["id"]), float(_decode(entry["score"]))))
        return hits
    keys, scores = reply[1::2], reply[2::2]
    return [
        (_chunk_id(key), float(_decode(score))) for key, score in zip(keys, scores, strict=True)
    ]


def _chunk_id(key: Any) -> UUID:
    return UUID(_decode(key).rpartition(":")[2])


class RedisBM25Retriever:
    """BM25 inside Redis. Fast and always current, but `k1` and `b` are fixed by Redis."""

    def __init__(self, redis: Redis, index: ChunkIndex, engine: AsyncEngine) -> None:
        self._redis = redis
        self._index = index
        self._engine = engine

    async def search(self, request: SearchRequest) -> list[ScoredChunk]:
        keywords = keyword_expression(request.query)
        if keywords is None or _matches_nothing(request):
            return []
        ranked = await _search(
            self._redis,
            *(self._index.name, f"{filter_expression(request)} {keywords}"),
            *("NOCONTENT", "WITHSCORES", "SCORER", "BM25STD"),
            *("LIMIT", "0", request.top_k, "DIALECT", "2"),
        )
        return await load_ranked(self._engine, request, ranked, RetrievalSource.BM25)


class DenseRetriever:
    """Cosine similarity between the question and passages, filtered inside the index."""

    def __init__(
        self,
        redis: Redis,
        index: ChunkIndex,
        engine: AsyncEngine,
        embedder: Embedder,
        *,
        ef_runtime: int,
    ) -> None:
        self._redis = redis
        self._index = index
        self._engine = engine
        self._embedder = embedder
        self._ef_runtime = ef_runtime

    async def search(self, request: SearchRequest) -> list[ScoredChunk]:
        if _matches_nothing(request):
            return []
        vector = await self._embedder.embed_query(request.query)
        # HNSW must keep at least as many candidates as it returns.
        ef = max(self._ef_runtime, request.top_k)
        reply: Any = await self._redis.execute_command(  # type: ignore[no-untyped-call]
            *("FT.SEARCH", self._index.name),
            f"({filter_expression(request)})"
            f"=>[KNN {request.top_k} @embedding $vector EF_RUNTIME {ef} AS distance]",
            *("PARAMS", "2", "vector", pack_vector(vector)),
            *("SORTBY", "distance", "ASC", "RETURN", "1", "distance"),
            *("LIMIT", "0", request.top_k, "DIALECT", "2"),
        )
        ranked = [(chunk_id, 1.0 - distance) for chunk_id, distance in parse_distances(reply)]
        return await load_ranked(self._engine, request, ranked, RetrievalSource.DENSE)


def parse_distances(reply: Any) -> list[tuple[UUID, float]]:
    if isinstance(reply, dict):
        named = {_decode(key): value for key, value in reply.items()}
        pairs = []
        for result in named["results"]:
            entry = {_decode(key): value for key, value in result.items()}
            fields = {_decode(k): v for k, v in entry["extra_attributes"].items()}
            pairs.append((_chunk_id(entry["id"]), float(_decode(fields["distance"]))))
        return pairs
    return [
        (_chunk_id(key), float(_decode(fields[1])))
        for key, fields in zip(reply[1::2], reply[2::2], strict=True)
    ]
