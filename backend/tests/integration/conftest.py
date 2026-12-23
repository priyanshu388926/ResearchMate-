"""Fixtures backed by real services. Each module gets its own database and Redis prefix."""

import uuid
from collections.abc import AsyncIterator, Iterator

import httpx
import pytest

from researchmate.api.app import create_app
from researchmate.bootstrap import Services, open_services
from researchmate.core.config import Settings
from researchmate.domain.models import JobKind
from researchmate.infra.resources import Resources
from researchmate.ingestion.worker import Worker
from support import (
    YES,
    FixedJudge,
    ScriptedModel,
    SignUp,
    WordEmbedder,
    WordOverlapReranker,
    isolated_settings,
)


@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Settings]:
    with isolated_settings(tmp_path_factory.mktemp("files")) as settings:
        yield settings


@pytest.fixture
async def services(settings: Settings) -> AsyncIterator[Services]:
    async with open_services(
        settings,
        embedder=WordEmbedder(),
        reranker=WordOverlapReranker(),
        model=ScriptedModel(),
        judge=FixedJudge(YES),
    ) as services:
        await services.index.ensure()
        await services.queue.setup()
        await services.enrich_queue.setup()
        yield services


@pytest.fixture
def resources(services: Services) -> Resources:
    return services.resources


@pytest.fixture
def worker(services: Services) -> Worker:
    return Worker(
        services.engine,
        services.queue,
        services.pipeline,
        max_attempts=3,
        followed_by=services.enrich_queue,
    )


@pytest.fixture
def enricher(services: Services) -> Worker:
    return Worker(
        services.engine,
        services.enrich_queue,
        services.enrichment,
        max_attempts=3,
        kind=JobKind.ENRICH,
    )


@pytest.fixture
def model() -> ScriptedModel:
    return ScriptedModel()


@pytest.fixture
async def sign_up(
    settings: Settings, services: Services, model: ScriptedModel
) -> AsyncIterator[SignUp]:
    """Create accounts and return one signed-in client for each."""
    app = create_app(
        settings,
        embedder=WordEmbedder(),
        reranker=WordOverlapReranker(),
        model=model,
        judge=FixedJudge(YES),
    )
    clients: list[httpx.AsyncClient] = []

    async def create(name: str) -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        clients.append(client)
        response = await client.post(
            "/auth/register",
            json={
                "email": f"{name}-{uuid.uuid4().hex[:8]}@example.com",
                "password": "correct horse battery",
                "display_name": name,
            },
        )
        assert response.status_code == 201, response.text
        client.headers["X-Email"] = response.json()["user"]["email"]
        client.headers["X-User"] = response.json()["user"]["id"]
        return client

    async with app.router.lifespan_context(app):
        yield create
        for client in clients:
            await client.aclose()
