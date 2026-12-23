"""Scores finished answers with Ragas, using the configured language model as the judge.

The scores depend on the judge. A small local model gives rougher scores than a large one, so
every run records which judge was used, and scores from different judges must not be compared.
"""

import asyncio
import math
import os
import time
from typing import Any
from uuid import UUID

import structlog
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

# Ragas reports usage to its makers unless this is set before it is imported.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from researchmate.bootstrap import Services
from researchmate.core.errors import ResearchMateError
from researchmate.domain.ports import Embedder
from researchmate.evaluation.dataset import read_questions
from researchmate.evaluation.runs import describe, finished_rows, load_run, save_run
from researchmate.generation.llm import LanguageModel, Usage
from researchmate.infra.db.models import ChunkRow

log = structlog.get_logger(__name__)

_SYSTEM = "You evaluate answers. Follow the instructions and reply in the requested format."


class RagasModel(InstructorBaseRagasLLM):
    """Lets Ragas use the same model client as the application, and counts its tokens."""

    def __init__(self, model: LanguageModel) -> None:
        self._model = model
        self.usage = Usage()

    def generate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
        raise NotImplementedError("Only the asynchronous methods are used.")

    async def agenerate[T: BaseModel](self, prompt: str, response_model: type[T]) -> T:
        reply, usage = await self._model.complete(
            system=_SYSTEM, user=prompt, schema=response_model, max_tokens=1500
        )
        self.usage += usage
        return reply


class RagasEmbedder(BaseRagasEmbedding):
    def __init__(self, embedder: Embedder) -> None:
        super().__init__()
        self._embedder = embedder

    def embed_text(self, text: str, **_: Any) -> list[float]:
        return asyncio.run(self.aembed_text(text))

    async def aembed_text(self, text: str, **_: Any) -> list[float]:
        # Ragas compares questions with questions, so both sides are embedded alike.
        [vector] = await self._embedder.embed_passages([text])
        return vector


async def _contexts(services: Services, chunk_ids: list[str]) -> list[str]:
    ids = [UUID(value) for value in chunk_ids]
    async with AsyncSession(services.engine) as session:
        rows = await session.execute(select(ChunkRow.id, ChunkRow.text).where(ChunkRow.id.in_(ids)))
        texts = {row[0]: row[1] for row in rows}
    return [texts[chunk_id] for chunk_id in ids if chunk_id in texts]


async def run_ragas(services: Services, *, resume: bool = False) -> None:
    """Scores every answered, answerable question of the last `answers` run."""
    folder = services.settings.evaluation_dir
    answers_about, answers = load_run("answers", folder)
    questions = {question.id: question for question in read_questions(folder)}
    judge = RagasModel(services.model)
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=RagasEmbedder(services.embedder)),
        "context_precision": ContextPrecisionWithReference(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }
    about = describe(
        services.settings,
        judge=services.model.model_id,
        answers_commit=answers_about.get("commit"),
        answers_started_at=answers_about.get("started_at"),
    )
    rows = finished_rows("ragas", folder, resume=resume)
    done = {(row["system"], row["question"]) for row in rows}
    for answer in answers:
        question = questions[answer["question"]]
        key = (answer["system"], question.id)
        if key in done or not question.is_answerable or not answer.get("claims"):
            continue
        given = {
            "user_input": question.question,
            "response": " ".join(claim["text"] for claim in answer["claims"]),
            "retrieved_contexts": await _contexts(services, answer["sources"]),
            "reference": question.reference_answer,
        }
        needs = {
            "faithfulness": ("user_input", "response", "retrieved_contexts"),
            "answer_relevancy": ("user_input", "response"),
            "context_precision": ("user_input", "reference", "retrieved_contexts"),
            "context_recall": ("user_input", "retrieved_contexts", "reference"),
        }
        judge.usage = Usage()
        started = time.perf_counter()
        scores: dict[str, float | None] = {}
        for name, metric in metrics.items():
            try:
                value = float((await metric.ascore(**{k: given[k] for k in needs[name]})).value)
            except ResearchMateError:
                # The judge gave no usable reply. Recorded as missing, not as zero.
                value = math.nan
            scores[name] = None if math.isnan(value) else round(value, 4)
        rows.append(
            {
                "system": answer["system"],
                "question": question.id,
                "scores": scores,
                "usage": judge.usage.model_dump(),
                "seconds": round(time.perf_counter() - started, 2),
            }
        )
        save_run("ragas", about, rows, folder)
        log.info("answer_scored", system=answer["system"], question_id=question.id)
