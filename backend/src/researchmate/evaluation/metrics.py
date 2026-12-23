"""Metric definitions: plain functions over ranked IDs and grades, easy to check by hand."""

import math
from collections.abc import Callable, Hashable, Mapping, Sequence

import numpy as np

# A passage counts as relevant from this grade. NDCG uses the grades themselves.
RELEVANT = 1


def relevant[T: Hashable](grades: Mapping[T, int], minimum: int = RELEVANT) -> set[T]:
    return {item for item, grade in grades.items() if grade >= minimum}


def precision_at[T: Hashable](ranked: Sequence[T], grades: Mapping[T, int], k: int) -> float:
    """Share of the first k that is relevant. Missing results count as misses."""
    return len(set(ranked[:k]) & relevant(grades)) / k


def recall_at[T: Hashable](ranked: Sequence[T], grades: Mapping[T, int], k: int) -> float:
    """Share of all relevant passages that are in the first k.

    With more than k relevant passages, even a perfect ranking stays below 1.
    """
    wanted = relevant(grades)
    return len(set(ranked[:k]) & wanted) / len(wanted) if wanted else 0.0


def hit_at[T: Hashable](ranked: Sequence[T], grades: Mapping[T, int], k: int) -> float:
    return float(bool(set(ranked[:k]) & relevant(grades)))


def reciprocal_rank[T: Hashable](ranked: Sequence[T], grades: Mapping[T, int], k: int) -> float:
    wanted = relevant(grades)
    return next((1 / rank for rank, item in enumerate(ranked[:k], 1) if item in wanted), 0.0)


def ndcg_at[T: Hashable](ranked: Sequence[T], grades: Mapping[T, int], k: int) -> float:
    def gain(values: Sequence[int]) -> float:
        return sum((2**v - 1) / math.log2(rank + 1) for rank, v in enumerate(values, 1))

    ideal = gain(sorted(grades.values(), reverse=True)[:k])
    return gain([grades.get(item, 0) for item in ranked[:k]]) / ideal if ideal else 0.0


RANKING_METRICS: dict[str, Callable[..., float]] = {
    "recall": recall_at,
    "precision": precision_at,
    "mrr": reciprocal_rank,
    "ndcg": ndcg_at,
    "hit_rate": hit_at,
}


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else math.nan


def mean_interval(values: Sequence[float], *, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95% bootstrap interval over questions."""
    data = np.asarray(values, dtype=float)
    samples = np.random.default_rng(seed).choice(data, size=(5000, len(data))).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(data.mean()), float(low), float(high)


def paired_difference(
    new: Sequence[float], old: Sequence[float], *, seed: int = 0
) -> tuple[float, float, float]:
    """Mean improvement per question with a 95% interval. An interval around 0 shows no effect."""
    return mean_interval(np.asarray(new) - np.asarray(old), seed=seed)
