"""BGE embeddings through Sentence Transformers."""

import asyncio
import threading
from collections.abc import Sequence
from typing import Any

# BGE v1.5 was trained with this prefix on queries and nothing on passages.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder:
    """Loads the model on first use, so processes that never embed do not pay for it."""

    def __init__(
        self, model_id: str, *, dimensions: int, device: str | None, batch_size: int
    ) -> None:
        self._model_id = model_id
        self._dimensions = dimensions
        self._device = device
        self._batch_size = batch_size
        self._lock = threading.Lock()
        self._loaded: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _model(self) -> Any:
        with self._lock:
            if self._loaded is None:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self._model_id, device=self._device)
                actual = model.get_embedding_dimension()
                if actual != self._dimensions:
                    raise ValueError(
                        f"{self._model_id} has {actual} dimensions, but "
                        f"RM_EMBEDDING_DIMENSIONS is {self._dimensions}"
                    )
                self._loaded = model
            return self._loaded

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Token counts without the two special tokens the model adds."""
        # verbose=False: texts longer than the model's limit are expected here.
        encoded = self._model().tokenizer(list(texts), add_special_tokens=False, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._model()
        # One batch at a time: concurrent calls would compete for the same GPU or cores.
        with self._lock:
            vectors = model.encode(
                list(texts),
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return [[float(x) for x in vector] for vector in vectors]

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts) if texts else []

    async def embed_query(self, text: str) -> list[float]:
        prefix = _BGE_QUERY_PREFIX if "bge" in self._model_id.lower() else ""
        return (await asyncio.to_thread(self._encode, [prefix + text]))[0]
