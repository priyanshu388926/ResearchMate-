"""Literature reviews."""

from uuid import UUID

from fastapi import APIRouter, status

from researchmate.api.dependencies import CurrentUser, ServicesDep
from researchmate.reviews.service import NewReview, ReviewEdit, ReviewSummary, ReviewView

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def start_review(body: NewReview, user: CurrentUser, services: ServicesDep) -> ReviewView:
    """Plan and write a review in the background. Poll it until its status is not `running`."""
    return await services.reviews.start(user.id, body)


@router.get("")
async def list_reviews(user: CurrentUser, services: ServicesDep) -> list[ReviewSummary]:
    return await services.reviews.list(user.id)


@router.get("/{review_id}")
async def get_review(review_id: UUID, user: CurrentUser, services: ServicesDep) -> ReviewView:
    return await services.reviews.get(user.id, review_id)


@router.put("/{review_id}")
async def edit_review(
    review_id: UUID, body: ReviewEdit, user: CurrentUser, services: ServicesDep
) -> ReviewView:
    """Save edits. A statement whose text changed is marked as unchecked."""
    return await services.reviews.edit(user.id, review_id, body)


@router.post("/{review_id}/verify")
async def verify_review(review_id: UUID, user: CurrentUser, services: ServicesDep) -> ReviewView:
    """Check all citations against the current text."""
    return await services.reviews.verify(user.id, review_id)


@router.delete("/{review_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_review(review_id: UUID, user: CurrentUser, services: ServicesDep) -> None:
    await services.reviews.delete(user.id, review_id)
