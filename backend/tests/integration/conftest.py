"""Fixtures backed by real services. Each module gets its own database and Redis prefix."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from neo4j import AsyncGraphDatabase
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from researchmate.api.app import create_app
from researchmate.bootstrap import Services, open_services
from researchmate.core.config import Settings, get_settings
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
    run_alembic,
)


async def _admin(base: Settings, statement: str) -> None:
    engine = create_async_engine(base.postgres_url, isolation_level="AUTOCOMMIT")
    async with engine.connect() as connection:
        await connection.execute(text(statement))
    await engine.dispose()


async def _clear_redis(base: Settings, prefix: str) -> None:
    async with Redis(
        host=base.redis_host,
        port=base.redis_port,
        password=base.redis_password.get_secret_value(),
        decode_responses=True,
    ) as redis:
        for name in await redis.execute_command("FT._LIST"):
            if name.startswith(prefix):
                await redis.execute_command("FT.DROPINDEX", name)
        async for key in redis.scan_iter(f"{prefix}:*", count=1000):
            await redis.delete(key)


async def _clear_graph(base: Settings, space: str) -> None:
    auth = (base.neo4j_user, base.neo4j_password.get_secret_value())
    async with AsyncGraphDatabase.driver(base.neo4j_uri, auth=auth) as driver:
        await driver.execute_query("MATCH (e:Entity {space: $space}) DETACH DELETE e", space=space)


@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Settings]:
    base = get_settings()
    name = f"rm_test_{uuid.uuid4().hex[:12]}"
    storage: Path = tmp_path_factory.mktemp("files")
    asyncio.run(_admin(base, f"CREATE DATABASE {name}"))
    try:
        run_alembic("upgrade", "head", database=name)
        yield base.model_copy(
            update={
                "postgres_db": name,
                "redis_prefix": name,
                "storage_dir": storage,
                "embedding_model": WordEmbedder.model_id,
                "embedding_dimensions": WordEmbedder.dimensions,
                "chunk_size": 64,
                "chunk_overlap": 12,
                "job_reclaim_seconds": 0.3,
            }
        )
    finally:
        asyncio.run(_admin(base, f"DROP DATABASE {name} WITH (FORCE)"))
        asyncio.run(_clear_redis(base, name))
        asyncio.run(_clear_graph(base, name))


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
