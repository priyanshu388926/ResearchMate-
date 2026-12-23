"""Finds an earlier answer to the same question, or to one that means the same.

Redis holds only run IDs. The answers stay in PostgreSQL, where permissions are checked again
before one is reused. Keys include:
- the user, so an answer is never shared between people with different papers;
- the corpus version, so any change to papers or permissions makes older entries unreachable;
- the settings, model and prompt version, so a changed setup starts fresh.
"""

import hashlib
import re
from typing import Any
from uuid import UUID, uuid4

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from researchmate.domain.ports import Embedder
from researchmate.infra.search_index import ChunkIndex, pack_vector

_NEGATION = re.compile(r"\b(?:not|no|never|without|neither|nor|except|\w+n't)\b", re.IGNORECASE)


def _details(question: str) -> tuple[tuple[str, ...], ...]:
    """Parts that change the meaning while embeddings stay close: numbers and negation."""
    numbers = tuple(sorted(re.findall(r"\d+(?:\.\d+)?", question)))
    return numbers, tuple(sorted(word.lower() for word in _NEGATION.findall(question)))


def _normalized(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?. ")


class AnswerCache:
    def __init__(
        self,
        redis: Redis,
        index: ChunkIndex,
        embedder: Embedder,
        *,
        prefix: str,
        threshold: float,
        ttl_seconds: int,
    ) -> None:
        self._redis = redis
        self._chunks = index
        self._embedder = embedder
        self._prefix = prefix
        self._threshold = threshold
        self._ttl = ttl_seconds
        model = hashlib.sha256(embedder.model_id.encode()).hexdigest()[:8]
        self._index = f"{prefix}:questions:{model}"
        self._ready = False

    async def scope(self, user_id: UUID, fingerprint: str) -> str:
        """Read this before retrieval, so a change made meanwhile gives a new scope."""
        version = await self._chunks.corpus_version()
        key = f"{user_id.hex}:{version}:{fingerprint}"
        return hashlib.sha256(key.encode()).hexdigest()

    async def _ensure(self) -> None:
        if self._ready:
            return
        try:
            await self._redis.execute_command(  # type: ignore[no-untyped-call]
                *("FT.CREATE", self._index, "ON", "HASH"),
                *("PREFIX", "1", f"{self._index}:", "SCHEMA", "scope", "TAG"),
                *("embedding", "VECTOR", "FLAT", "6", "TYPE", "FLOAT32"),
                *("DIM", self._embedder.dimensions, "DISTANCE_METRIC", "COSINE"),
            )
        except ResponseError as error:
            if "already exists" not in str(error).lower():
                raise
        self._ready = True

    def _exact_key(self, scope: str, question: str) -> str:
        digest = hashlib.sha256(_normalized(question).encode()).hexdigest()
        return f"{self._prefix}:answer:{scope}:{digest}"

    async def find(self, scope: str, question: str) -> tuple[UUID, float] | None:
        """The run that answered this, and how similar its question was."""
        if self._ttl <= 0:
            return None
        exact = await self._redis.get(self._exact_key(scope, question))
        if exact:
            return UUID(_text(exact)), 1.0
        await self._ensure()
        vector = pack_vector(await self._embedder.embed_query(question))
        reply = await self._redis.execute_command(  # type: ignore[no-untyped-call]
            *("FT.SEARCH", self._index, f"(@scope:{{{scope}}})=>[KNN 3 @embedding $v AS distance]"),
            *("PARAMS", "2", "v", vector, "SORTBY", "distance"),
            *("RETURN", "3", "run", "question", "distance", "DIALECT", "2"),
        )
        for fields in _rows(reply):
            similarity = 1 - float(fields["distance"])
            if similarity < self._threshold:
                break
            if _details(fields["question"]) == _details(question):
                return UUID(fields["run"]), round(similarity, 4)
        return None

    async def store(self, scope: str, question: str, run_id: UUID) -> None:
        if self._ttl <= 0:
            return
        await self._ensure()
        vector = pack_vector(await self._embedder.embed_query(question))
        key = f"{self._index}:{uuid4().hex}"
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(self._exact_key(scope, question), str(run_id), ex=self._ttl)
            pipe.hset(
                key,
                mapping={
                    "scope": scope,
                    "run": str(run_id),
                    "question": question,
                    "embedding": vector,
                },
            )
            pipe.expire(key, self._ttl)
            await pipe.execute()


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _rows(reply: Any) -> list[dict[str, str]]:
    """Read an FT.SEARCH reply in either protocol version's shape."""
    if isinstance(reply, dict):
        results = {_text(k): v for k, v in reply.items()}["results"]
        rows = [{_text(k): v for k, v in result.items()}["extra_attributes"] for result in results]
        return [{_text(k): _text(v) for k, v in row.items()} for row in rows]
    return [
        {_text(k): _text(v) for k, v in zip(row[::2], row[1::2], strict=True)}
        for row in reply[2::2]
    ]
