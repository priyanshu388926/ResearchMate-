"""Retrieval settings as data. An experiment is one value of `RetrievalConfig`."""

from typing import Literal, Self

from pydantic import Field, model_validator

from researchmate.domain.models import DomainModel


class RetrievalConfig(DomainModel):
    """A weight of 0 switches a retriever off."""

    bm25_weight: float = Field(default=1.0, ge=0, le=10)
    dense_weight: float = Field(default=1.0, ge=0, le=10)
    graph_weight: float = Field(default=0.0, ge=0, le=10)

    # "redis" uses Redis's fixed parameters; "local" applies `k1` and `b`.
    bm25_engine: Literal["redis", "local"] = "local"
    k1: float = Field(default=1.2, ge=0, le=5)
    b: float = Field(default=0.75, ge=0, le=1)

    rrf_k: int = Field(default=60, ge=1, le=1000)
    # How many passages each retriever contributes to fusion.
    candidates: int = Field(default=50, ge=1, le=200)

    rerank: bool = True
    # How many fused passages the cross-encoder reads. It dominates the response time.
    rerank_depth: int = Field(default=20, ge=1, le=100)

    @model_validator(mode="after")
    def _something_enabled(self) -> Self:
        if self.bm25_weight == self.dense_weight == self.graph_weight == 0:
            raise ValueError("at least one retriever needs a weight above 0")
        return self


PresetName = Literal["bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_graph"]

# Experiments E1 to E5, in order. Each one adds a single component to the one before it,
# except E2, which replaces BM25.
PRESETS: dict[PresetName, RetrievalConfig] = {
    "bm25": RetrievalConfig(dense_weight=0, rerank=False),
    "dense": RetrievalConfig(bm25_weight=0, rerank=False),
    "hybrid": RetrievalConfig(rerank=False),
    "hybrid_rerank": RetrievalConfig(),
    "hybrid_rerank_graph": RetrievalConfig(graph_weight=1.0),
}
