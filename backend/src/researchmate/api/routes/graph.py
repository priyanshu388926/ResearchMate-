"""The knowledge graph and the facts behind it."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from researchmate.api.dependencies import CurrentUser, ServicesDep
from researchmate.graph.models import EntityKind
from researchmate.graph.service import PaperFacts
from researchmate.graph.store import GraphView

router = APIRouter(prefix="/graph", tags=["graph"])

_DEFAULT_KINDS = [
    EntityKind.AUTHOR,
    EntityKind.METHOD,
    EntityKind.MODEL,
    EntityKind.DATASET,
    EntityKind.PAPER,
]


@router.get("")
async def get_graph(
    user: CurrentUser,
    services: ServicesDep,
    topic: str | None = None,
    document_ids: Annotated[list[UUID] | None, Query(max_length=100)] = None,
    kinds: Annotated[list[EntityKind] | None, Query()] = None,
    min_papers: Annotated[int, Query(ge=1, le=20)] = 1,
) -> GraphView:
    """Papers and the entities they are linked to. `min_papers=2` shows only shared entities."""
    return await services.knowledge.view(
        user.id,
        topic=topic,
        document_ids=document_ids,
        kinds=kinds or _DEFAULT_KINDS,
        min_papers=min_papers,
    )


@router.get("/facts")
async def get_facts(
    user: CurrentUser,
    services: ServicesDep,
    document_ids: Annotated[list[UUID], Query(min_length=1, max_length=8)],
) -> list[PaperFacts]:
    """Facts with quotes and pages, for one paper or for comparing several."""
    return await services.knowledge.facts(user.id, document_ids)
