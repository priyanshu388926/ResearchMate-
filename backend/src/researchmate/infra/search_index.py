"""The Redis search index over chunks: text for BM25, vectors for dense search, tags for filters.

The index name includes the embedding model and the chunker settings. A new configuration gets
a new index, so vectors from different models can never be compared with each other.
"""

import hashlib
import struct
from collections.abc import Iterable, Sequence
from typing import Any
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from researchmate.domain.models import Chunk

PUBLIC_READER = "public"


def pack_vector(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


class ChunkIndex:
    def __init__(
        self, redis: Redis, *, prefix: str, model_id: str, dimensions: int, chunker: str
    ) -> None:
        self._redis = redis
        self._dimensions = dimensions
        digest = hashlib.sha256(f"{model_id}:{dimensions}:{chunker}".encode()).hexdigest()[:12]
        self.name = f"{prefix}:index:{digest}"
        self._prefix = f"{prefix}:chunk:{digest}:"
        self._members = f"{prefix}:document:{digest}:"
        self._version_key = f"{prefix}:corpus:version"

    async def ensure(self) -> None:
        schema = (
            *("text", "TEXT"),
            *("section", "TEXT", "WEIGHT", "0.5"),
            *("document_id", "TAG"),
            *("readers", "TAG", "SEPARATOR", ","),
            *("kind", "TAG"),
            *("year", "NUMERIC"),
            *("embedding", "VECTOR", "HNSW", "10"),
            *("TYPE", "FLOAT32", "DIM", self._dimensions, "DISTANCE_METRIC", "COSINE"),
            *("M", "16", "EF_CONSTRUCTION", "200"),
        )
        try:
            await self._redis.execute_command(  # type: ignore[no-untyped-call]
                *("FT.CREATE", self.name, "ON", "HASH", "PREFIX", "1", self._prefix),
                *("SCHEMA", *schema),
            )
        except ResponseError as error:
            if "already exists" not in str(error).lower():
                raise

    async def _keys(self, document_id: UUID) -> list[bytes | str]:
        return list(await self._redis.smembers(f"{self._members}{document_id.hex}"))

    async def replace_document(
        self,
        document_id: UUID,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        *,
        readers: Iterable[str],
        year: int | None,
    ) -> None:
        """Swap all chunks of a document in one transaction, so no search sees half of it."""
        old = await self._keys(document_id)
        members = f"{self._members}{document_id.hex}"
        allowed = ",".join(readers)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.delete(members, *old)
            for chunk, vector in zip(chunks, vectors, strict=True):
                key = f"{self._prefix}{chunk.id.hex}"
                fields: dict[Any, Any] = {
                    "text": chunk.text,
                    "section": " > ".join(chunk.section_path),
                    "document_id": document_id.hex,
                    "readers": allowed,
                    "kind": chunk.kind.value,
                    "embedding": pack_vector(vector),
                }
                if year is not None:
                    fields["year"] = year
                pipe.hset(key, mapping=fields)
                pipe.sadd(members, key)
            pipe.incr(self._version_key)
            await pipe.execute()

    async def update_document(
        self, document_id: UUID, *, readers: Iterable[str], year: int | None
    ) -> None:
        keys = await self._keys(document_id)
        allowed = ",".join(readers)
        async with self._redis.pipeline(transaction=True) as pipe:
            for key in keys:
                pipe.hset(key, "readers", allowed)
                if year is None:
                    pipe.hdel(key, "year")
                else:
                    pipe.hset(key, "year", year)
            pipe.incr(self._version_key)
            await pipe.execute()

    async def delete_document(self, document_id: UUID) -> None:
        keys = await self._keys(document_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.delete(f"{self._members}{document_id.hex}", *keys)
            pipe.incr(self._version_key)
            await pipe.execute()

    async def corpus_version(self) -> int:
        """Changes whenever searchable content or permissions change. Used in cache keys."""
        return int(await self._redis.get(self._version_key) or 0)
