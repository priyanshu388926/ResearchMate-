"""Shows experiment results and lets reviewers confirm the relevance labels."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.core.errors import NotFoundError
from researchmate.documents.service import DocumentService
from researchmate.evaluation.dataset import Grade, Judgement, Question, read_questions
from researchmate.evaluation.dataset import write_questions as save_questions
from researchmate.evaluation.runs import load_run
from researchmate.evaluation.summary import (
    AnswerSummary,
    RetrievalSummary,
    summarize_answers,
    summarize_retrieval,
    summarize_robustness,
)
from researchmate.infra.db.models import ChunkRow


class Experiment[T](BaseModel):
    # Models, settings, hardware and commit, as recorded when it ran.
    about: dict[str, Any]
    results: T


class EvaluationReport(BaseModel):
    questions: int
    unanswerable: int
    labels: int
    # Questions whose labels a person has confirmed. The rest are drafts by a language model.
    reviewed: int
    retrieval: Experiment[list[RetrievalSummary]] | None
    # NDCG@5 for each system and each way of rewording the questions.
    robustness: Experiment[dict[str, dict[str, float]]] | None
    answers: Experiment[list[AnswerSummary]] | None


class QuestionSummary(BaseModel):
    id: str
    type: str
    question: str
    labels: int
    relevant: int
    reviewed_by: str | None
    reviewed_at: datetime | None


class LabelledPassage(BaseModel):
    chunk_id: UUID
    document_id: UUID
    title: str | None
    page: int
    text: str
    grade: Grade


class QuestionView(QuestionSummary):
    reference_answer: str
    drafted_by: str | None
    passages: list[LabelledPassage]
    # Labels for passages that the caller may not read or that no longer exist.
    hidden: int


class LabelReview(BaseModel):
    """The labels as confirmed by the reviewer. Passages that are left out keep their grade."""

    reference_answer: str = Field(max_length=4000)
    grades: dict[UUID, Grade] = Field(default_factory=dict, max_length=500)


def _summary(question: Question) -> QuestionSummary:
    return QuestionSummary(
        id=question.id,
        type=question.type,
        question=question.question,
        labels=len(question.judgements),
        relevant=sum(judgement.grade > 0 for judgement in question.judgements),
        reviewed_by=question.reviewed_by,
        reviewed_at=question.reviewed_at,
    )


class EvaluationService:
    def __init__(self, engine: AsyncEngine, documents: DocumentService, folder: Path) -> None:
        self._engine = engine
        self._documents = documents
        self._folder = folder
        self._writing = asyncio.Lock()

    def report(self) -> EvaluationReport:
        questions = self._questions()

        def load(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
            try:
                return load_run(name, self._folder)
            except FileNotFoundError:
                return None

        retrieval, robustness, answers = map(load, ("retrieval", "robustness", "answers"))
        return EvaluationReport(
            questions=len(questions),
            unanswerable=sum(not question.is_answerable for question in questions),
            labels=sum(len(question.judgements) for question in questions),
            reviewed=sum(question.reviewed_by is not None for question in questions),
            retrieval=retrieval
            and Experiment(about=retrieval[0], results=summarize_retrieval(questions, *retrieval)),
            robustness=robustness
            and Experiment(
                about=robustness[0], results=summarize_robustness(questions, robustness[1])
            ),
            answers=answers
            and Experiment(about=answers[0], results=summarize_answers(questions, answers[1])),
        )

    def _questions(self) -> list[Question]:
        try:
            return read_questions(self._folder)
        except FileNotFoundError:
            return []

    def questions(self) -> list[QuestionSummary]:
        return [_summary(question) for question in self._questions()]

    async def question(self, user_id: UUID, question_id: str) -> QuestionView:
        question = next((q for q in self._questions() if q.id == question_id), None)
        if question is None:
            raise NotFoundError("No such question.")
        used = {judgement.document_id for judgement in question.judgements}
        readable = await self._documents.readable_ids(user_id, used)
        shown = [j for j in question.judgements if j.document_id in readable]
        papers = await self._documents.summaries({j.document_id for j in shown})
        async with AsyncSession(self._engine) as session:
            rows = await session.execute(
                select(ChunkRow.id, ChunkRow.text).where(
                    ChunkRow.id.in_([judgement.chunk_id for judgement in shown])
                )
            )
            texts = {row[0]: row[1] for row in rows}
        passages = [
            LabelledPassage(
                chunk_id=judgement.chunk_id,
                document_id=judgement.document_id,
                title=papers[judgement.document_id].title,
                page=judgement.page,
                text=texts[judgement.chunk_id],
                grade=judgement.grade,
            )
            for judgement in shown
            if judgement.chunk_id in texts
        ]
        return QuestionView(
            **_summary(question).model_dump(),
            reference_answer=question.reference_answer,
            drafted_by=question.drafted_by,
            passages=passages,
            hidden=len(question.judgements) - len(passages),
        )

    async def review(
        self, user_id: UUID, reviewer: str, question_id: str, review: LabelReview
    ) -> QuestionView:
        """Confirm a question's labels under the reviewer's name."""
        async with self._writing:
            questions = self._questions()
            place = next((i for i, q in enumerate(questions) if q.id == question_id), None)
            if place is None:
                raise NotFoundError("No such question.")
            question = questions[place]
            questions[place] = question.model_copy(
                update={
                    "reference_answer": review.reference_answer,
                    "judgements": [
                        Judgement(
                            chunk_id=old.chunk_id,
                            document_id=old.document_id,
                            page=old.page,
                            grade=review.grades.get(old.chunk_id, old.grade),
                        )
                        for old in question.judgements
                    ],
                    "reviewed_by": reviewer,
                    "reviewed_at": datetime.now(UTC),
                }
            )
            save_questions(questions, self._folder)
        return await self.question(user_id, question_id)
