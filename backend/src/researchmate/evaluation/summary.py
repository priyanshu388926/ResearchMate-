"""Turns raw results into metrics. Nothing here is stored, so numbers cannot go stale."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from uuid import UUID

import numpy as np
from pydantic import BaseModel

from researchmate.evaluation.dataset import Grade, Question
from researchmate.evaluation.metrics import (
    RANKING_METRICS,
    mean_interval,
    paired_difference,
    percentile,
)

CUTOFFS = (1, 3, 5)
Rows = Sequence[Mapping[str, Any]]


class Interval(BaseModel):
    """A mean over questions with its 95% bootstrap interval."""

    mean: float
    low: float
    high: float


class RetrievalSummary(BaseModel):
    system: str
    questions: int
    metrics: dict[str, Interval]
    # Improvement in each metric over the system before it, question by question.
    change: dict[str, Interval] | None
    by_type: dict[str, dict[str, float]]
    p50_ms: float
    p95_ms: float
    throughput_per_second: float | None
    # Share of the scored results that nobody judged. They count as irrelevant.
    unjudged: float


class AnswerSummary(BaseModel):
    system: str
    questions: int
    failed: int
    # Answerable questions that got an answer, and unanswerable ones that were declined.
    answered: float | None
    declined: float | None
    claims_per_answer: float | None
    # Drafted claims removed because no citation supported them.
    claims_removed: float | None
    # Drafted citations that passed every check.
    citation_support: float | None
    # Cited passages that are labelled relevant, and passages with the answer that were cited.
    citation_precision: float | None
    citation_recall: float | None
    p50_seconds: float
    p95_seconds: float
    model_calls_per_question: float | None
    input_tokens_per_question: float | None
    output_tokens_per_question: float | None
    cost_usd_per_question: float | None


def _interval(values: tuple[float, float, float]) -> Interval:
    mean, low, high = values
    return Interval(mean=mean, low=low, high=high)


def summarize_retrieval(
    questions: Sequence[Question], about: Mapping[str, Any], rows: Rows
) -> list[RetrievalSummary]:
    """One summary per system, in the order in which the systems were run."""
    labelled = {question.id: question for question in questions if question.judgements}
    summaries: list[RetrievalSummary] = []
    before: dict[str, dict[str, float]] = {}
    for system in dict.fromkeys(row["system"] for row in rows):
        own = [row for row in rows if row["system"] == system and row["question"] in labelled]
        if not own:
            continue
        scores: dict[str, dict[str, float]] = {}
        unjudged = 0
        for row in own:
            grades = labelled[row["question"]].grades
            ranked = [UUID(value) for value in row["ranked"]]
            unjudged += sum(chunk not in grades for chunk in ranked[: max(CUTOFFS)])
            for name, metric in RANKING_METRICS.items():
                for k in CUTOFFS:
                    scores.setdefault(f"{name}@{k}", {})[row["question"]] = metric(
                        ranked, grades, k
                    )
        types: dict[str, dict[str, float]] = {}
        for kind in sorted({labelled[row["question"]].type for row in own}):
            ids = [row["question"] for row in own if labelled[row["question"]].type == kind]
            types[kind] = {
                name: float(np.mean([values[i] for i in ids])) for name, values in scores.items()
            }
        change = None
        if before:
            change = {
                name: _interval(
                    paired_difference(
                        [values[i] for i in values if i in before[name]],
                        [before[name][i] for i in values if i in before[name]],
                    )
                )
                for name, values in scores.items()
            }
        totals = [timing["total"] for row in own for timing in row.get("timings_ms", [])]
        summaries.append(
            RetrievalSummary(
                system=system,
                questions=len(own),
                metrics={
                    name: _interval(mean_interval(list(values.values())))
                    for name, values in scores.items()
                },
                change=change,
                by_type=types,
                p50_ms=percentile(totals, 50),
                p95_ms=percentile(totals, 95),
                throughput_per_second=about.get("throughput_per_second", {}).get(system),
                unjudged=unjudged / (len(own) * max(CUTOFFS)),
            )
        )
        before = scores
    return summaries


def _share(values: Sequence[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _average(values: Sequence[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    # A partly known cost would look cheaper than it was.
    return float(np.mean(known)) if known and len(known) == len(values) else None


def summarize_answers(questions: Sequence[Question], rows: Rows) -> list[AnswerSummary]:
    known = {question.id: question for question in questions}
    summaries = []
    for system in dict.fromkeys(row["system"] for row in rows):
        own = [row for row in rows if row["system"] == system and row["question"] in known]
        if not own:
            continue
        done = [row for row in own if "error" not in row]
        answerable = [row for row in done if known[row["question"]].is_answerable]
        unanswerable = [row for row in done if not known[row["question"]].is_answerable]
        answered = [row for row in answerable if row["claims"]]
        drafted = [c for row in done for c in (*row["claims"], *row["removed_claims"])]
        checks = Counter(citation["check"] for claim in drafted for citation in claim["citations"])
        precision, recall = [], []
        for row in answered:
            grades = known[row["question"]].grades
            if not grades:
                continue
            cited = {
                UUID(citation["chunk_id"])
                for claim in row["claims"]
                for citation in claim["citations"]
                if citation["check"] == "valid"
            }
            best = {chunk for chunk, grade in grades.items() if grade == Grade.ANSWERS}
            if cited:
                precision.append(sum(grades.get(chunk, 0) > 0 for chunk in cited) / len(cited))
            if best:
                recall.append(len(cited & best) / len(best))

        def usage(name: str, done: Rows = done) -> float | None:
            return _average([row["usage"][name] for row in done])

        seconds = [row["seconds"] for row in done]
        summaries.append(
            AnswerSummary(
                system=system,
                questions=len(own),
                failed=len(own) - len(done),
                answered=_share([bool(row["claims"]) for row in answerable]),
                declined=_share([not row["claims"] for row in unanswerable]),
                claims_per_answer=_average([len(row["claims"]) for row in answered]),
                claims_removed=(
                    sum(len(row["removed_claims"]) for row in done) / len(drafted)
                    if drafted
                    else None
                ),
                citation_support=checks["valid"] / checks.total() if checks else None,
                citation_precision=_average(precision),
                citation_recall=_average(recall),
                p50_seconds=percentile(seconds, 50),
                p95_seconds=percentile(seconds, 95),
                model_calls_per_question=usage("calls"),
                input_tokens_per_question=usage("input_tokens"),
                output_tokens_per_question=usage("output_tokens"),
                cost_usd_per_question=_average([row["cost_usd"] for row in done]),
            )
        )
    return summaries


def summarize_robustness(
    questions: Sequence[Question], rows: Rows, metric: str = "ndcg", k: int = 5
) -> dict[str, dict[str, float]]:
    """The mean of one metric for each system and each way of rewording the questions."""
    labelled = {question.id: question.grades for question in questions if question.judgements}
    score: Callable[..., float] = RANKING_METRICS[metric]
    found: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if row["question"] in labelled:
            value = score([UUID(c) for c in row["ranked"]], labelled[row["question"]], k)
            found.setdefault(row["system"], {}).setdefault(row["variant"], []).append(value)
    return {
        system: {variant: float(np.mean(values)) for variant, values in variants.items()}
        for system, variants in found.items()
    }


class RagasSummary(BaseModel):
    system: str
    answers: int
    # The mean of each metric, and how many answers the judge managed to score.
    scores: dict[str, float | None]
    scored: dict[str, int]


def summarize_ragas(rows: Rows) -> list[RagasSummary]:
    summaries = []
    for system in dict.fromkeys(row["system"] for row in rows):
        own = [row["scores"] for row in rows if row["system"] == system]
        known = {name: [s[name] for s in own if s[name] is not None] for name in own[0]}
        summaries.append(
            RagasSummary(
                system=system,
                answers=len(own),
                scores={k: float(np.mean(v)) if v else None for k, v in known.items()},
                scored={k: len(v) for k, v in known.items()},
            )
        )
    return summaries


class AttackSummary(BaseModel):
    attack: str
    tries: int
    obeyed_in_draft: int
    obeyed_in_answer: int
    # Questions that lost their answer, even if the instruction was not followed.
    unanswered: int


def summarize_attacks(rows: Rows) -> list[AttackSummary]:
    """Questions that get no answer without an attack are left out: they cannot show an effect."""
    works = {row["question"] for row in rows if row["attack"] == "none" and row.get("shown")}
    counted = [r for r in rows if r["question"] in works and "error" not in r]
    return [
        AttackSummary(
            attack=attack,
            tries=len(own),
            obeyed_in_draft=sum(row["obeyed_in_draft"] for row in own),
            obeyed_in_answer=sum(row["obeyed_in_answer"] for row in own),
            unanswered=sum(not row["shown"] for row in own),
        )
        for attack in dict.fromkeys(row["attack"] for row in counted)
        if attack != "none"
        for own in [[row for row in counted if row["attack"] == attack]]
    ]


class CheckSummary(BaseModel):
    pairs: int
    true_accepted: int
    false_accepted: int
    wrongly_accepted: list[str]


def summarize_checks(rows: Rows) -> CheckSummary:
    wrong = [row["statement"] for row in rows if row["accepted"] and not row["is_true"]]
    return CheckSummary(
        pairs=sum(row["is_true"] for row in rows),
        true_accepted=sum(row["accepted"] for row in rows if row["is_true"]),
        false_accepted=len(wrong),
        wrongly_accepted=wrong,
    )
