"""The labelled questions.

Relevance is judged by pooling: the first passages of every method are merged, shuffled and
judged without showing which method found them. A passage outside the pool was never judged, so
metrics are only reported up to the pooling depth.

`reviewed_by` stays empty until a person has confirmed the labels. Reports say how many
questions have been reviewed, and drafts must not be described as manually validated.
"""

from datetime import datetime
from enum import IntEnum
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

REPOSITORY = Path(__file__).resolve().parents[4]
EVALUATION = REPOSITORY / "evaluation"
POOL_DEPTH = 6


class Grade(IntEnum):
    IRRELEVANT = 0
    # On the topic and helpful, but does not answer the question by itself.
    RELATED = 1
    # Contains an answer, or a needed part of one.
    ANSWERS = 2


class Judgement(BaseModel):
    chunk_id: UUID
    document_id: UUID
    page: int
    grade: Grade


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    type: Literal["fact", "method", "comparison", "graph", "unanswerable"]
    question: str
    reference_answer: str = ""
    judgements: list[Judgement] = Field(default_factory=list)
    drafted_by: str | None = None
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None

    @property
    def grades(self) -> dict[UUID, int]:
        return {judgement.chunk_id: int(judgement.grade) for judgement in self.judgements}

    @property
    def is_answerable(self) -> bool:
        return self.type != "unanswerable"


_questions = TypeAdapter(list[Question])


def read_questions(folder: Path = EVALUATION) -> list[Question]:
    return _questions.validate_json((folder / "questions.json").read_bytes())


def write_questions(questions: list[Question], folder: Path = EVALUATION) -> None:
    path = folder / "questions.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(_questions.dump_json(questions, indent=1) + b"\n")
    temporary.replace(path)
