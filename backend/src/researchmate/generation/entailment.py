"""Judges whether a passage supports a claim, with a natural language inference model.

This model is small, runs locally and is separate from the one that writes answers, so an
answer is not graded by its own author.
"""

import asyncio
import threading
from collections.abc import Sequence
from typing import Any, Protocol

from researchmate.domain.models import DomainModel


class Verdict(DomainModel):
    """Probabilities. What remains up to 1 is "the passage does not say"."""

    supports: float
    contradicts: float


class SupportJudge(Protocol):
    async def judge(self, pairs: Sequence[tuple[str, str]]) -> list[Verdict]:
        """One verdict for each (passage, claim)."""
        ...


class NLIJudge:
    def __init__(self, model_id: str, *, device: str | None) -> None:
        self._model_id = model_id
        self._device = device
        self._lock = threading.Lock()
        self._loaded: Any = None

    def _judge(self, pairs: Sequence[tuple[str, str]]) -> list[Verdict]:
        with self._lock:
            if self._loaded is None:
                from sentence_transformers import CrossEncoder

                self._loaded = CrossEncoder(self._model_id, device=self._device, max_length=512)
            labels = {name.lower(): i for i, name in self._loaded.model.config.id2label.items()}
            rows = self._loaded.predict(list(pairs), apply_softmax=True, show_progress_bar=False)
        return [
            Verdict(
                supports=float(row[labels["entailment"]]),
                contradicts=float(row[labels["contradiction"]]),
            )
            for row in rows
        ]

    async def judge(self, pairs: Sequence[tuple[str, str]]) -> list[Verdict]:
        return await asyncio.to_thread(self._judge, pairs) if pairs else []
