"""The BGE cross-encoder. It reads question and passage together, which is accurate but slow."""

import asyncio
import threading
from collections.abc import Sequence
from typing import Any


class CrossEncoderReranker:
    def __init__(self, model_id: str, *, device: str | None) -> None:
        self._model_id = model_id
        self._device = device
        self._lock = threading.Lock()
        self._loaded: Any = None

    def _score(self, query: str, passages: Sequence[str]) -> list[float]:
        with self._lock:
            if self._loaded is None:
                import torch
                from sentence_transformers import CrossEncoder

                self._loaded = CrossEncoder(
                    self._model_id,
                    device=self._device,
                    max_length=512,
                    activation_fn=torch.nn.Sigmoid(),
                )
            scores = self._loaded.predict(
                [(query, passage) for passage in passages], show_progress_bar=False
            )
        return [float(score) for score in scores]

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return await asyncio.to_thread(self._score, query, passages) if passages else []
