"""Research questions and their answers."""

from uuid import UUID

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from researchmate.api.dependencies import CurrentUser, ServicesDep
from researchmate.domain.models import NonEmptyStr, SearchFilters
from researchmate.research.models import Mode, ResearchSettings
from researchmate.research.service import ConversationView, RunView
from researchmate.retrieval.config import PRESETS, PresetName, RetrievalConfig

router = APIRouter(prefix="/research", tags=["research"])


class QuestionBody(BaseModel):
    question: NonEmptyStr = Field(max_length=2000)
    conversation_id: UUID | None = Field(
        default=None, description="Continue this conversation. Leave out to start a new one."
    )
    mode: Mode = "direct"
    preset: PresetName = "hybrid_rerank"
    retrieval: RetrievalConfig | None = Field(
        default=None, description="Overrides the preset when given."
    )
    filters: SearchFilters = SearchFilters()
    passages: int | None = Field(default=None, ge=1, le=30)
    use_cache: bool = True


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
async def ask(body: QuestionBody, user: CurrentUser, services: ServicesDep) -> RunView:
    """Start answering a question. Poll the returned run until its status is not `running`."""
    settings = ResearchSettings(
        mode=body.mode,
        retrieval=body.retrieval or PRESETS[body.preset],
        filters=body.filters,
        passages=body.passages or services.settings.answer_passages,
    )
    return await services.research.start(
        user.id,
        body.question,
        settings,
        conversation_id=body.conversation_id,
        use_cache=body.use_cache,
    )


@router.get("/runs/{run_id}")
async def get_run(run_id: UUID, user: CurrentUser, services: ServicesDep) -> RunView:
    return await services.research.get(user.id, run_id)


@router.get("/conversations")
async def list_conversations(user: CurrentUser, services: ServicesDep) -> list[ConversationView]:
    return await services.research.conversations(user.id)


@router.get("/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: UUID, user: CurrentUser, services: ServicesDep
) -> list[RunView]:
    return await services.research.conversation(user.id, conversation_id)


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: UUID, user: CurrentUser, services: ServicesDep
) -> None:
    await services.research.delete_conversation(user.id, conversation_id)
