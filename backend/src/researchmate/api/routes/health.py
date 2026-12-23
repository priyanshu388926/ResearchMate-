"""Liveness and readiness probes."""

from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel

from researchmate.core.config import Settings
from researchmate.infra.resources import Resources

router = APIRouter(prefix="/health", tags=["health"])


class Liveness(BaseModel):
    status: Literal["ok"] = "ok"


class Readiness(BaseModel):
    ready: bool
    dependencies: dict[str, bool]


@router.get("/live")
async def live() -> Liveness:
    """The process is running. Checks no dependencies."""
    return Liveness()


@router.get("/ready", responses={503: {"model": Readiness}})
async def ready(request: Request, response: Response) -> Readiness:
    """PostgreSQL, Redis search and Neo4j all answer. Returns 503 if any does not."""
    resources: Resources = request.app.state.resources
    settings: Settings = request.app.state.settings
    dependencies = await resources.check(settings.health_timeout_seconds)
    is_ready = all(dependencies.values())
    if not is_ready:
        response.status_code = 503
    return Readiness(ready=is_ready, dependencies=dependencies)
