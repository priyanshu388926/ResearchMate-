"""Interfaces between the application and replaceable components.

Swapping BGE for another model, or Redis for another index, means writing a new class
that satisfies one of these protocols. No caller changes. Interfaces for generation and
the graph are added in the phases that define them.
"""

from collections.abc import Sequence
from typing import Protocol

from researchmate.domain.models import ScoredChunk, SearchRequest


class Embedder(Protocol):
    """Queries and passages are separate because BGE v1.5 prefixes queries only."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder(Embedder, Protocol):
    """An embedder whose tokenizer is available, so chunk sizes can match its limit."""

    def count_tokens(self, texts: Sequence[str]) -> list[int]: ...


class Retriever(Protocol):
    """One contract for BM25, dense, graph and hybrid, so experiments E1-E5 are configuration."""

    async def search(self, request: SearchRequest) -> list[ScoredChunk]: ...


class Reranker(Protocol):
    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return the relevance of each passage, between 0 and 1."""
        ...
