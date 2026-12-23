import math
import uuid
from collections.abc import Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from researchmate.core.errors import DependencyUnavailableError
from researchmate.domain.models import (
    AccessScope,
    Chunk,
    RetrievalSource,
    ScoredChunk,
    SearchFilters,
    SearchRequest,
)
from researchmate.retrieval.config import RetrievalConfig
from researchmate.retrieval.fusion import fuse
from researchmate.retrieval.local_bm25 import BM25Matrix
from researchmate.retrieval.pipeline import RetrievalPipeline
from researchmate.retrieval.redis_search import filter_expression, keyword_expression

BM25, DENSE = RetrievalSource.BM25, RetrievalSource.DENSE


def ranking(source: RetrievalSource, *numbers: int) -> list[ScoredChunk]:
    return [
        ScoredChunk(
            chunk=Chunk(
                id=uuid.UUID(int=n),
                document_id=uuid.UUID(int=99),
                ordinal=n,
                text=f"passage {n}",
                page_start=1,
                page_end=1,
            ),
            score=1.0,
            rank=rank,
            source=source,
        )
        for rank, n in enumerate(numbers, start=1)
    ]


def numbers(hits: Sequence[ScoredChunk]) -> list[int]:
    return [hit.chunk.ordinal for hit in hits]


def request(query: str = "passage", top_k: int = 10) -> SearchRequest:
    return SearchRequest(query=query, scope=AccessScope(user_id=uuid.UUID(int=7)), top_k=top_k)


class TestFusion:
    def test_scores_follow_the_formula(self) -> None:
        fused = fuse(
            {BM25: ranking(BM25, 1, 2), DENSE: ranking(DENSE, 2, 3)}, {BM25: 1, DENSE: 2}, k=60
        )
        assert numbers(fused) == [2, 3, 1]
        assert fused[0].score == pytest.approx(1 / 62 + 2 / 61)
        assert fused[0].found_by == {BM25: 2, DENSE: 1}
        assert [hit.rank for hit in fused] == [1, 2, 3]

    def test_weights_decide_between_disagreeing_retrievers(self) -> None:
        rankings = {BM25: ranking(BM25, 1), DENSE: ranking(DENSE, 2)}
        assert numbers(fuse(rankings, {BM25: 2, DENSE: 1}, k=60)) == [1, 2]
        assert numbers(fuse(rankings, {BM25: 1, DENSE: 2}, k=60)) == [2, 1]

    def test_ties_have_a_stable_order(self) -> None:
        one = {BM25: ranking(BM25, 5), DENSE: ranking(DENSE, 4)}
        other = {DENSE: ranking(DENSE, 4), BM25: ranking(BM25, 5)}
        weights = {BM25: 1.0, DENSE: 1.0}
        assert numbers(fuse(one, weights, k=60)) == numbers(fuse(other, weights, k=60)) == [4, 5]

    def test_identical_passages_from_two_uploads_appear_once(self) -> None:
        [first, second] = ranking(BM25, 1, 2)
        copy = second.model_copy(
            update={"chunk": second.chunk.model_copy(update={"text": "Passage  1"})}
        )
        assert numbers(fuse({BM25: [first, copy]}, {BM25: 1}, k=60)) == [1]


class TestBM25:
    TEXTS = ("fraud fraud detection", "credit risk", "fraud in credit card payments and more words")

    def test_scores_match_the_textbook_formula(self) -> None:
        matrix = BM25Matrix.build(self.TEXTS)
        k1, b = 1.5, 0.6
        lengths = [3, 2, 6]  # stop words removed
        average = sum(lengths) / 3
        idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))

        def expected(count: int, length: int) -> float:
            return idf * count * (k1 + 1) / (count + k1 * (1 - b + b * length / average))

        scores = matrix.scores("Fraud", k1=k1, b=b)
        assert scores == pytest.approx([expected(2, 3), 0, expected(1, 6)])

    def test_parameters_change_the_ranking(self) -> None:
        matrix = BM25Matrix.build(["fraud " * 5 + "word " * 95, "fraud other words"])
        assert np.argmax(matrix.scores("fraud", k1=1.2, b=0.0)) == 0
        assert np.argmax(matrix.scores("fraud", k1=1.2, b=1.0)) == 1

    def test_word_forms_match_and_empty_input_is_safe(self) -> None:
        matrix = BM25Matrix.build(["detecting anomalies"])
        assert matrix.scores("anomaly detection", k1=1.2, b=0.75)[0] > 0
        assert matrix.scores("the of 漢字", k1=1.2, b=0.75)[0] == 0
        assert len(BM25Matrix.build([]).scores("fraud", k1=1.2, b=0.75)) == 0


class TestExpressions:
    @pytest.mark.parametrize("query", ["@readers:{*}", "a) | (@kind:{references}", '"-~%*$"', "\\"])
    def test_query_syntax_never_reaches_redis(self, query: str) -> None:
        expression = keyword_expression(query) or ""
        assert not set(expression.strip("()")) & set("@{}*%~-\"'\\:$() ")

    def test_every_search_is_limited_to_the_caller(self) -> None:
        scoped = request()
        assert f"@readers:{{public|{scoped.scope.user_id.hex}}}" in filter_expression(scoped)
        filtered = scoped.model_copy(update={"filters": SearchFilters(year_from=2020)})
        assert "@year:[2020 +inf]" in filter_expression(filtered)


class FakeRetriever:
    def __init__(self, hits: list[ScoredChunk] | Exception) -> None:
        self.hits = hits

    async def search(self, request: SearchRequest) -> list[ScoredChunk]:
        if isinstance(self.hits, Exception):
            raise self.hits
        return self.hits


class ReverseReranker:
    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [int(p.split()[1]) / 100 for p in passages]


def pipeline(redis: FakeRetriever, dense: FakeRetriever) -> RetrievalPipeline:
    return RetrievalPipeline(
        redis_bm25=redis,
        local_bm25=None,  # type: ignore[arg-type]
        dense=dense,
        reranker=ReverseReranker(),
    )


class TestPipeline:
    CONFIG = RetrievalConfig(bm25_engine="redis", rerank=False)

    async def test_one_failing_retriever_is_reported_not_fatal(self) -> None:
        broken = pipeline(FakeRetriever(ConnectionError()), FakeRetriever(ranking(DENSE, 1)))
        result = await broken.search(request(), self.CONFIG)
        assert numbers(result.passages) == [1]
        assert result.unavailable == ["bm25"]
        with pytest.raises(ConnectionError):
            await broken.search(request(), self.CONFIG, strict=True)

    async def test_search_fails_when_nothing_answers(self) -> None:
        down = pipeline(FakeRetriever(ConnectionError()), FakeRetriever(ConnectionError()))
        with pytest.raises(DependencyUnavailableError):
            await down.search(request(), self.CONFIG)

    async def test_reranking_reorders_only_the_head(self) -> None:
        config = self.CONFIG.model_copy(update={"rerank": True, "rerank_depth": 3})
        hits = FakeRetriever(ranking(BM25, 1, 2, 3, 9))
        result = await pipeline(hits, FakeRetriever([])).search(request(), config)
        assert numbers(result.passages) == [3, 2, 1, 9]
        assert [hit.rank for hit in result.passages] == [1, 2, 3, 4]
        assert result.passages[0].source is RetrievalSource.RERANKED
        assert result.passages[0].found_by == {BM25: 3}

    def test_a_configuration_without_retrievers_is_invalid(self) -> None:
        with pytest.raises(ValidationError, match="above 0"):
            RetrievalConfig(bm25_weight=0, dense_weight=0)
