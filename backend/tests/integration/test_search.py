from typing import Any
from uuid import UUID

import httpx
import pytest

from researchmate.bootstrap import Services
from researchmate.ingestion.worker import Worker
from support import SignUp, drain, paper, upload

pytestmark = pytest.mark.integration

CONFIGS: list[dict[str, Any]] = [
    {"preset": "bm25"},
    {"config": {"dense_weight": 0, "rerank": False, "bm25_engine": "redis"}},
    {"preset": "dense"},
    {"preset": "hybrid"},
    {"preset": "hybrid_rerank"},
]


async def search(client: httpx.AsyncClient, query: str, **body: Any) -> list[dict[str, Any]]:
    response = await client.post("/search", json={"query": query, "top_k": 50, **body})
    assert response.status_code == 200, response.text
    assert response.json()["unavailable"] == []
    passages: list[dict[str, Any]] = response.json()["passages"]
    return passages


async def add(client: httpx.AsyncClient, worker: Worker, marker: str) -> str:
    [result] = await upload(client, paper(marker))
    await drain(worker)
    return str(result["document"]["id"])


@pytest.mark.parametrize("config", CONFIGS, ids=["bm25", "redis-bm25", "dense", "hybrid", "rerank"])
async def test_no_method_returns_a_paper_the_user_may_not_read(
    sign_up: SignUp, services: Services, worker: Worker, config: dict[str, Any]
) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    secret = await add(alice, worker, "zebrafinch")
    own = await add(bob, worker, "kingfisher")
    query = "card fraud zebrafinch dataset"

    assert (await search(alice, query, **config))[0]["document_id"] == secret
    assert {p["document_id"] for p in await search(bob, query, **config)} == {own}
    # Asking for the paper by ID must not help either.
    filters = {"document_ids": [secret]}
    assert await search(bob, query, filters=filters, **config) == []

    email = bob.headers["X-Email"]
    await alice.post(f"/documents/{secret}/readers", json={"email": email})
    assert secret in {p["document_id"] for p in await search(bob, query, **config)}
    await alice.delete(f"/documents/{secret}/readers/{email}")
    assert secret not in {p["document_id"] for p in await search(bob, query, **config)}


async def test_postgres_blocks_a_leak_from_an_outdated_index(
    sign_up: SignUp, services: Services, worker: Worker
) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    secret = await add(alice, worker, "nightjar")
    stale = [UUID(bob.headers["X-User"]).hex]
    await services.index.update_document(UUID(secret), readers=stale, year=None)
    for config in CONFIGS:
        found = {p["document_id"] for p in await search(bob, "nightjar", **config)}
        assert secret not in found


async def test_passages_carry_their_source_and_skip_the_bibliography(
    sign_up: SignUp, worker: Worker
) -> None:
    client = await sign_up("alice")
    document_id = await add(client, worker, "bittern")
    [best, *_] = await search(client, "recall of the forest", preset="hybrid")
    assert (best["document_id"], best["page_start"]) == (document_id, 2)
    assert best["section_path"] == ["2 Results"]
    assert set(best["found_by"]) == {"bm25", "dense"}
    for config in CONFIGS:
        pages = {p["page_start"] for p in await search(client, "cited paper author", **config)}
        assert 3 not in pages


async def test_filters_and_deletion_apply_to_every_method(sign_up: SignUp, worker: Worker) -> None:
    client = await sign_up("alice")
    old = await add(client, worker, "heron")
    new = await add(client, worker, "egret")
    await client.patch(f"/documents/{old}", json={"year": 2015})
    await client.patch(f"/documents/{new}", json={"year": 2024})
    for config in CONFIGS:
        recent = await search(client, "fraud dataset", filters={"year_from": 2020}, **config)
        assert {p["document_id"] for p in recent} == {new}
    await client.delete(f"/documents/{new}")
    for config in CONFIGS:
        left = await search(client, "fraud dataset", **config)
        assert {p["document_id"] for p in left} == {old}


@pytest.mark.parametrize(
    "query", ["@readers:{*}", "???", 'fraud") | (@kind:{references}', "é 漢字"]
)
async def test_unusual_queries_are_harmless(sign_up: SignUp, worker: Worker, query: str) -> None:
    client = await sign_up("alice")
    await add(client, worker, "dunlin")
    for config in CONFIGS:
        for passage in await search(client, query, **config):
            assert passage["page_start"] != 3
