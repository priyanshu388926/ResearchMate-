import asyncio
import io
import json
import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from researchmate.api.app import create_app
from researchmate.api.dependencies import get_services
from researchmate.core.config import Settings
from researchmate.core.errors import NotFoundError
from researchmate.infra.resources import Resources


class StubResources(Resources):
    def __init__(self, broken: str | None = None, hanging: str | None = None) -> None:
        object.__setattr__(self, "broken", broken)
        object.__setattr__(self, "hanging", hanging)

    async def _run(self, name: str) -> None:
        if name == self.hanging:  # type: ignore[attr-defined]
            await asyncio.sleep(60)
        if name == self.broken:  # type: ignore[attr-defined]
            raise ConnectionError("redis://user:hunter2@internal-host")

    async def _check_postgres(self) -> None:
        await self._run("postgres")

    async def _check_redis(self) -> None:
        await self._run("redis")

    async def _check_neo4j(self) -> None:
        await self._run("neo4j")


@pytest.fixture
def logs() -> io.StringIO:
    return io.StringIO()


@pytest.fixture
def app(logs: io.StringIO, unit_settings: Settings) -> FastAPI:
    app = create_app(unit_settings)
    # pytest swaps stdout between setup and test, so capture the handler's stream directly.
    handler = logging.getLogger().handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    handler.setStream(logs)
    app.dependency_overrides[get_services] = lambda: SimpleNamespace(
        settings=unit_settings, resources=app.state.resources
    )
    app.state.resources = StubResources()

    @app.get("/missing")
    async def missing() -> None:
        raise NotFoundError("No such document.")

    @app.get("/crash")
    async def crash() -> None:
        raise RuntimeError("secret internal detail")

    @app.get("/number")
    async def number(value: int) -> int:
        return value

    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def test_ready_when_every_dependency_answers(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/ready")
    assert response.status_code == 200
    assert response.json() == {
        "ready": True,
        "dependencies": {"postgres": True, "redis": True, "neo4j": True},
    }


@pytest.mark.parametrize("failure", ["broken", "hanging"])
async def test_one_bad_dependency_is_isolated(
    app: FastAPI,
    client: httpx.AsyncClient,
    logs: io.StringIO,
    failure: str,
) -> None:
    app.state.resources = StubResources(**{failure: "redis"})
    response = await client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["dependencies"] == {"postgres": True, "redis": False, "neo4j": True}
    assert "dependency_check_failed" in logs.getvalue()
    assert "hunter2" not in response.text + logs.getvalue()


@pytest.mark.parametrize(
    ("path", "status", "code"),
    [
        ("/missing", 404, "not_found"),
        ("/crash", 500, "internal_error"),
        ("/nowhere", 404, "http_error"),
        ("/number?value=confidential", 422, "invalid_request"),
    ],
)
async def test_errors_share_one_format_without_internals(
    client: httpx.AsyncClient, path: str, status: int, code: str
) -> None:
    response = await client.get(path)
    assert response.status_code == status
    assert response.json()["code"] == code
    assert "secret internal detail" not in response.text
    assert "confidential" not in response.text


def _access_log(output: str) -> dict[str, Any]:
    records = [json.loads(line) for line in output.splitlines()]
    return next(r for r in records if r["event"] == "request_finished")


async def test_access_log_has_request_id_but_not_the_query_string(
    client: httpx.AsyncClient, logs: io.StringIO
) -> None:
    response = await client.get("/number?value=41", headers={"X-Request-ID": "trace-0001"})
    output = logs.getvalue()
    record = _access_log(output)
    assert response.headers["X-Request-ID"] == record["request_id"] == "trace-0001"
    assert record["path"] == "/number"
    assert "value=41" not in output


async def test_unsafe_request_id_is_replaced(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/live", headers={"X-Request-ID": "bad id {}"})
    assert len(response.headers["X-Request-ID"]) == 32
