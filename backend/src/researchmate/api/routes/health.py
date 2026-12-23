"""Liveness and readiness probes."""

from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel

from researchmate.api.dependencies import ServicesDep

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
async def ready(services: ServicesDep, response: Response) -> Readiness:
    """PostgreSQL, Redis search and Neo4j all answer. Returns 503 if any does not."""
    dependencies = await services.resources.check(services.settings.health_timeout_seconds)
    is_ready = all(dependencies.values())
    if not is_ready:
        response.status_code = 503
    return Readiness(ready=is_ready, dependencies=dependencies)
