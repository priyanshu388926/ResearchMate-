"""Creates and closes the long-lived clients. One set per process, owned by the app lifespan."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import structlog
from neo4j import AsyncDriver, AsyncGraphDatabase
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from researchmate.core.config import Settings

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Resources:
    engine: AsyncEngine
    redis: Redis
    neo4j: AsyncDriver

    async def _check_postgres(self) -> None:
        async with self.engine.connect() as connection:
            await connection.execute(text("SELECT 1"))

    async def _check_redis(self) -> None:
        # A plain PING also succeeds on a Redis without search, where retrieval cannot work.
        await self.redis.execute_command("FT._LIST")  # type: ignore[no-untyped-call]

    async def _check_neo4j(self) -> None:
        await self.neo4j.execute_query("RETURN 1")

    async def check(self, timeout_seconds: float) -> dict[str, bool]:
        """Probe every dependency concurrently; one that is slow or down cannot block the rest."""
        probes: dict[str, Callable[[], Awaitable[None]]] = {
            "postgres": self._check_postgres,
            "redis": self._check_redis,
            "neo4j": self._check_neo4j,
        }

        async def probe(name: str, run: Callable[[], Awaitable[None]]) -> bool:
            try:
                async with asyncio.timeout(timeout_seconds):
                    await run()
            except Exception as error:
                log.warning("dependency_check_failed", dependency=name, error=type(error).__name__)
                return False
            return True

        results = await asyncio.gather(*(probe(name, run) for name, run in probes.items()))
        return dict(zip(probes, results, strict=True))


@asynccontextmanager
async def open_resources(settings: Settings) -> AsyncIterator[Resources]:
    """Clients connect lazily, so the API starts and reports not-ready while a database is down."""
    async with (
        AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        ) as driver,
        Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password.get_secret_value(),
        ) as redis,
    ):
        # Without hide_parameters, SQL errors would copy document text into the logs.
        engine = create_async_engine(
            settings.postgres_url, pool_pre_ping=True, hide_parameters=True
        )
        try:
            yield Resources(engine=engine, redis=redis, neo4j=driver)
        finally:
            await engine.dispose()
