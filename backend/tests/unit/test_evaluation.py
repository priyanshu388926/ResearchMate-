import math
from uuid import UUID

import pytest

from researchmate.evaluation.dataset import Question
from researchmate.evaluation.metrics import (
    hit_at,
    ndcg_at,
    paired_difference,
    precision_at,
    recall_at,
    reciprocal_rank,
)
from researchmate.evaluation.retrieval import VARIANTS
from researchmate.evaluation.summary import summarize_answers, summarize_retrieval

GRADES = {"a": 2, "b": 1, "c": 0, "d": 1}


def test_ranking_metrics_match_values_worked_out_by_hand() -> None:
    ranked = ["c", "b", "a", "x"]
    assert precision_at(ranked, GRADES, 3) == pytest.approx(2 / 3)
    assert recall_at(ranked, GRADES, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, GRADES, 3) == 0.5
    assert (hit_at(ranked, GRADES, 1), hit_at(ranked, GRADES, 2)) == (0, 1)
    # Gains are 2**grade - 1. The ideal order is a, b, d.
    gained = 1 / math.log2(3) + 3 / math.log2(4)
    ideal = 3 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at(ranked, GRADES, 3) == pytest.approx(gained / ideal)
    assert ndcg_at(["a", "b", "d"], GRADES, 3) == pytest.approx(1)


def test_missing_results_and_missing_labels_do_not_raise() -> None:
    assert precision_at(["a"], GRADES, 5) == 0.2
    assert recall_at(["a"], {"a": 0}, 5) == ndcg_at(["a"], {}, 5) == 0
    assert reciprocal_rank([], GRADES, 5) == 0


def test_a_repeated_result_counts_once() -> None:
    assert precision_at(["a", "a"], GRADES, 2) == 0.5


def test_paired_difference_is_certain_when_every_question_improves_equally() -> None:
    assert paired_difference([0.5, 0.7], [0.4, 0.6]) == pytest.approx((0.1, 0.1, 0.1))


ONE, TWO, THREE = (UUID(int=n) for n in (1, 2, 3))


def _question(identifier: str, grades: dict[UUID, int], kind: str = "fact") -> Question:
    return Question.model_validate(
        {
            "id": identifier,
            "type": kind,
            "question": "?",
            "judgements": [
                {"chunk_id": chunk, "document_id": UUID(int=9), "page": 1, "grade": grade}
                for chunk, grade in grades.items()
            ],
        }
    )


def test_retrieval_summary_compares_each_system_with_the_previous_one() -> None:
    questions = [_question("q1", {ONE: 2, TWO: 0}), _question("q2", {}, "unanswerable")]
    rows = [
        {"system": s, "question": "q1", "ranked": ranked, "timings_ms": [{"total": 10.0}]}
        for s, ranked in (("bm25", [str(TWO), str(ONE)]), ("dense", [str(ONE), str(THREE)]))
    ]
    first, second = summarize_retrieval(questions, {"throughput_per_second": {"dense": 4.0}}, rows)
    assert first.change is None and second.change is not None
    assert first.metrics["mrr@5"].mean == 0.5
    assert second.change["mrr@5"].mean == 0.5
    assert (first.unjudged, second.unjudged) == (0, 0.2)
    assert (second.p50_ms, second.throughput_per_second) == (10, 4)


def test_answer_summary_counts_failures_refusals_and_citations() -> None:
    questions = [
        _question("q1", {ONE: 2, TWO: 0, THREE: 2}),
        _question("q2", {}, "unanswerable"),
        _question("q3", {ONE: 2}),
    ]

    def claim(chunk: UUID, check: str) -> dict[str, object]:
        return {"citations": [{"chunk_id": str(chunk), "check": check}]}

    done = {
        "system": "direct",
        "usage": {"calls": 1, "input_tokens": 100, "output_tokens": 10},
        "cost_usd": None,
        "seconds": 2.0,
    }
    rows = [
        done
        | {
            "question": "q1",
            "claims": [claim(ONE, "valid"), claim(TWO, "valid")],
            "removed_claims": [claim(ONE, "not_supported"), claim(ONE, "quote_not_found")],
        },
        done | {"question": "q2", "claims": [], "removed_claims": []},
        {"system": "direct", "question": "q3", "error": "model_timeout", "seconds": 9.0},
    ]
    [summary] = summarize_answers(questions, rows)
    assert (summary.questions, summary.failed) == (3, 1)
    assert (summary.answered, summary.declined) == (1, 1)
    assert (summary.claims_removed, summary.citation_support) == (0.5, 0.5)
    assert (summary.citation_precision, summary.citation_recall) == (0.5, 0.5)
    assert summary.p95_seconds == 2
    assert summary.cost_usd_per_question is None


def test_question_variants_are_repeatable_and_keep_the_content_words() -> None:
    question = "How does CARE-GNN choose which neighbours to aggregate?"
    assert VARIANTS["keywords"](question) == "CARE-GNN choose neighbours aggregate"
    assert VARIANTS["typos"](question) == VARIANTS["typos"](question) != question
    assert question in VARIANTS["chatty"](question)
