"""Experiment results and the labels behind them."""

from fastapi import APIRouter

from researchmate.api.dependencies import CurrentUser, ServicesDep
from researchmate.core.errors import ForbiddenError
from researchmate.evaluation.service import (
    EvaluationReport,
    LabelReview,
    QuestionSummary,
    QuestionView,
)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


class EvaluationView(EvaluationReport):
    may_review: bool


@router.get("")
def get_report(user: CurrentUser, services: ServicesDep) -> EvaluationView:
    """Metrics computed from the saved raw results and the current labels."""
    return EvaluationView(
        **dict(services.evaluation.report()),
        may_review=user.email in services.settings.evaluation_reviewers,
    )


@router.get("/questions")
def list_questions(user: CurrentUser, services: ServicesDep) -> list[QuestionSummary]:
    return services.evaluation.questions()


@router.get("/questions/{question_id}")
async def get_question(question_id: str, user: CurrentUser, services: ServicesDep) -> QuestionView:
    return await services.evaluation.question(user.id, question_id)


@router.put("/questions/{question_id}")
async def review_question(
    question_id: str, body: LabelReview, user: CurrentUser, services: ServicesDep
) -> QuestionView:
    """Confirm or correct the labels. Only for accounts in `RM_EVALUATION_REVIEWERS`."""
    if user.email not in services.settings.evaluation_reviewers:
        raise ForbiddenError("Your account may not change evaluation labels.")
    return await services.evaluation.review(user.id, user.display_name, question_id, body)
