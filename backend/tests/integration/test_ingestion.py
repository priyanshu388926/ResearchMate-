import asyncio
import uuid
from datetime import timedelta
from typing import Any
from uuid import UUID

import httpx
import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from researchmate.bootstrap import Services
from researchmate.infra.db.models import ChunkRow, IngestionJobRow
from researchmate.ingestion.worker import Worker
from support import SignUp, make_pdf

pytestmark = pytest.mark.integration

FILLER = [("body", f"Filler sentence number {i} keeps the page long enough.") for i in range(6)]


def paper(marker: str | None = None) -> bytes:
    marker = marker or uuid.uuid4().hex
    return make_pdf(
        [
            [
                ("title", "Detecting Card Fraud with Forests"),
                ("heading", "1 Introduction"),
                ("body", f"Card fraud is rare in the {marker} dataset."),
                *FILLER,
            ],
            [("heading", "2 Results"), ("body", "The forest reached a recall of 0.81."), *FILLER],
            [("heading", "References"), ("body", "[1] A. Author. A cited paper. 2019."), *FILLER],
        ]
    )


async def upload(client: httpx.AsyncClient, *files: bytes) -> list[dict[str, Any]]:
    parts = [("files", (f"p{i}.pdf", data, "application/pdf")) for i, data in enumerate(files)]
    response = await client.post("/documents", files=parts)
    assert response.status_code == 202, response.text
    results: list[dict[str, Any]] = response.json()
    return results


async def drain(worker: Worker) -> None:
    while await worker.run_once(block_ms=50):
        pass


async def index_fields(services: Services, document_id: str) -> list[dict[bytes, bytes]]:
    redis = services.resources.redis
    keys = await services.index._keys(UUID(document_id))
    return [await redis.hgetall(key) for key in keys]


async def test_upload_becomes_searchable_chunks_with_correct_pages(
    sign_up: SignUp, services: Services, worker: Worker
) -> None:
    client = await sign_up("alice")
    [result] = await upload(client, paper())
    document_id = result["document"]["id"]
    assert result["is_new"]
    assert result["document"]["status"] == "pending"

    await drain(worker)

    document = (await client.get(f"/documents/{document_id}")).json()
    assert document["status"] == "ready"
    assert document["title"] == "Detecting Card Fraud with Forests"
    assert document["page_count"] == 3
    assert document["outline"][1] == {"path": ["2 Results"], "page": 2}
    assert document["job"] == {
        **{"status": "succeeded", "stage": "indexing"},
        **{"attempts": 1, "error_code": None},
    }

    async with AsyncSession(services.engine) as session:
        chunks = (
            await session.scalars(select(ChunkRow).where(ChunkRow.document_id == document_id))
        ).all()
    [recall] = [c for c in chunks if "recall of 0.81" in c.text]
    assert (recall.page_start, recall.page_end, recall.section_path) == (2, 2, ["2 Results"])
    assert {c.kind for c in chunks if c.page_start == 3} == {"references"}
    assert len(await index_fields(services, document_id)) == len(chunks)

    file = await client.get(f"/documents/{document_id}/file")
    assert file.headers["content-type"] == "application/pdf"
    assert file.content.startswith(b"%PDF-")


async def test_same_file_is_stored_once(sign_up: SignUp, worker: Worker) -> None:
    client = await sign_up("alice")
    data = paper()
    [first], [second] = await upload(client, data), await upload(client, data)
    assert second["document"]["id"] == first["document"]["id"]
    assert not second["is_new"]
    await drain(worker)
    assert (await client.get("/documents")).json()["total"] == 1


async def test_one_bad_file_does_not_reject_the_others(sign_up: SignUp, worker: Worker) -> None:
    client = await sign_up("alice")
    results = await upload(
        client,
        b"<html>not a pdf</html>",
        paper(),
        make_pdf([[("body", "short")]]),
        make_pdf([[("body", "secret " * 12)]], password="hunter22"),
        b"%PDF-1.7 then garbage",
    )
    assert results[0]["error_code"] == "not_a_pdf"
    await drain(worker)
    outcome = []
    for result in results[1:]:
        document = (await client.get(f"/documents/{result['document']['id']}")).json()
        outcome.append((document["status"], document["job"]["error_code"]))
    assert outcome == [
        ("ready", None),
        ("failed", "no_text_layer"),
        ("failed", "pdf_encrypted"),
        ("failed", "pdf_unreadable"),
    ]


async def test_job_of_a_dead_worker_is_taken_over(
    sign_up: SignUp, services: Services, worker: Worker
) -> None:
    client = await sign_up("alice")
    [result] = await upload(client, paper())
    taken = await services.queue.next("worker-that-dies", block_ms=1000)
    assert taken is not None
    assert not await worker.run_once(block_ms=50), "a fresh claim must not be stolen"

    await asyncio.sleep(0.4)
    await drain(worker)
    document = (await client.get(f"/documents/{result['document']['id']}")).json()
    assert document["status"] == "ready"


async def test_job_of_a_slow_living_worker_is_not_taken_over(
    sign_up: SignUp, services: Services, worker: Worker
) -> None:
    client = await sign_up("alice")
    await upload(client, paper())
    delivery = await services.queue.next("slow", block_ms=1000)
    assert delivery is not None
    async with services.queue.keep_claimed(delivery, "slow"):
        await asyncio.sleep(0.8)
        assert not await worker.run_once(block_ms=50)
    await asyncio.sleep(0.4)
    await drain(worker)


async def test_temporary_failures_are_retried_and_then_reported(
    sign_up: SignUp, worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await sign_up("alice")
    [result] = await upload(client, paper())
    calls = 0

    async def broken(*_: object) -> int:
        nonlocal calls
        calls += 1
        raise ConnectionError("database went away")

    pipeline = worker._pipeline
    monkeypatch.setattr(type(pipeline), "run", broken)
    for _ in range(5):
        await worker.run_once(block_ms=50)
        await asyncio.sleep(0.35)
    path = f"/documents/{result['document']['id']}"
    document = (await client.get(path)).json()
    assert calls == 3
    assert (document["status"], document["job"]["error_code"]) == ("failed", "too_many_attempts")

    monkeypatch.undo()
    assert (await client.post(f"{path}/retry")).status_code == 202
    await drain(worker)
    assert (await client.get(path)).json()["status"] == "ready"


async def test_job_that_never_reached_redis_is_recovered(
    sign_up: SignUp, services: Services, worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await sign_up("alice")

    async def unavailable(*_: object) -> None:
        raise ConnectionError

    monkeypatch.setattr(type(services.queue), "enqueue", unavailable)
    [result] = await upload(client, paper())
    monkeypatch.undo()
    assert not await worker.run_once(block_ms=50)

    async with AsyncSession(services.engine) as session, session.begin():
        await session.execute(
            update(IngestionJobRow).values(
                created_at=IngestionJobRow.created_at - timedelta(minutes=5)
            )
        )
    await worker.requeue_lost_jobs()
    await worker.requeue_lost_jobs()
    assert await worker.run_once(block_ms=50)
    assert not await worker.run_once(block_ms=50), "it must be queued only once"
    document = (await client.get(f"/documents/{result['document']['id']}")).json()
    assert document["status"] == "ready"


async def test_only_permitted_users_can_reach_a_paper(
    sign_up: SignUp, services: Services, worker: Worker
) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    [result] = await upload(alice, paper())
    await drain(worker)
    path = f"/documents/{result['document']['id']}"
    bob_tag = UUID(bob.headers["X-User"]).hex.encode()

    async def readers() -> set[bytes]:
        fields = await index_fields(services, result["document"]["id"])
        return set(fields[0][b"readers"].split(b","))

    for method, url in [("GET", path), ("GET", f"{path}/file"), ("DELETE", path)]:
        assert (await bob.request(method, url)).status_code == 404
    assert (await bob.get("/documents")).json()["total"] == 0
    assert bob_tag not in await readers()

    share = {"email": bob.headers["X-Email"]}
    assert (await alice.post(f"{path}/readers", json=share)).status_code == 204
    assert (await bob.get(path)).json()["is_owner"] is False
    assert (await bob.patch(path, json={"title": "Mine"})).status_code == 404
    assert (await bob.delete(path)).status_code == 404
    assert bob_tag in await readers()

    assert (await alice.delete(f"{path}/readers/{bob.headers['X-Email']}")).status_code == 204
    assert (await bob.get(path)).status_code == 404
    assert bob_tag not in await readers()

    await alice.patch(path, json={"visibility": "public"})
    assert (await bob.get(path)).status_code == 200
    assert await readers() == {b"public"}


async def test_edits_survive_reprocessing_and_deletion_leaves_nothing(
    sign_up: SignUp, services: Services, worker: Worker
) -> None:
    client = await sign_up("alice")
    [result] = await upload(client, paper())
    document_id = result["document"]["id"]
    path = f"/documents/{document_id}"
    await drain(worker)
    before = await services.index.corpus_version()

    await client.patch(path, json={"title": "Corrected title", "year": 2021, "topic": "Fraud"})
    assert await services.index.corpus_version() > before
    assert (await index_fields(services, document_id))[0][b"year"] == b"2021"
    found = (await client.get("/documents", params={"text": "corrected", "topic": "Fraud"})).json()
    assert (found["total"], found["topics"]) == (1, ["Fraud"])

    await client.post(f"{path}/retry")
    await drain(worker)
    assert (await client.get(path)).json()["title"] == "Corrected title"

    stored = services.documents._storage.path_for(UUID(document_id))
    assert stored.exists()
    keys = await services.index._keys(UUID(document_id))
    assert (await client.delete(path)).status_code == 204
    assert not stored.exists()
    assert not await services.resources.redis.exists(*keys)
    assert (await client.get(path)).status_code == 404
