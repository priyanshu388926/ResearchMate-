import asyncio
from typing import Any
from uuid import uuid4

import httpx
import pytest

from researchmate.ingestion.worker import Worker
from support import ScriptedModel, SignUp, drain, paper, upload

pytestmark = pytest.mark.integration


async def add(client: httpx.AsyncClient, worker: Worker) -> str:
    [result] = await upload(client, paper())
    await drain(worker)
    return str(result["document"]["id"])


async def share(owner: httpx.AsyncClient, document_id: str, reader: httpx.AsyncClient) -> None:
    body = {"email": reader.headers["X-Email"]}
    await owner.post(f"/documents/{document_id}/readers", json=body)


async def unshare(owner: httpx.AsyncClient, document_id: str, reader: httpx.AsyncClient) -> None:
    await owner.delete(f"/documents/{document_id}/readers/{reader.headers['X-Email']}")


async def finished(client: httpx.AsyncClient, review_id: str) -> dict[str, Any]:
    async with asyncio.timeout(20):
        while True:
            review: dict[str, Any] = (await client.get(f"/reviews/{review_id}")).json()
            if review["status"] != "running":
                return review
            await asyncio.sleep(0.02)


async def test_notes_are_private_and_hidden_without_access_to_the_paper(
    sign_up: SignUp, worker: Worker
) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    document_id = await add(alice, worker)
    note = {"document_id": document_id, "page": 1, "title": "Rarity", "text": "Fraud is rare."}
    assert (await bob.post("/notes", json=note)).status_code == 404
    await share(alice, document_id, bob)
    created = await bob.post("/notes", json=note)
    assert created.status_code == 201
    assert (await alice.get("/notes")).json() == []
    assert len((await bob.get("/notes", params={"document_id": document_id})).json()) == 1
    await unshare(alice, document_id, bob)
    assert (await bob.get("/notes")).json() == []
    note_id = created.json()["id"]
    assert (await alice.delete(f"/notes/{note_id}")).status_code == 404
    assert (await bob.delete(f"/notes/{note_id}")).status_code == 204


async def test_reading_progress_only_moves_forward(sign_up: SignUp, worker: Worker) -> None:
    client = await sign_up("alice")
    document_id = await add(client, worker)
    url = f"/readings/{document_id}"
    assert (await client.patch(url, json={"page": 2})).json()["furthest_page"] == 2
    assert (await client.patch(url, json={"page": 1})).json()["furthest_page"] == 2
    assert (await client.patch(url, json={"page": 900})).json()["furthest_page"] == 3
    queued = (await client.patch(url, json={"queued": True})).json()
    assert queued["queued_at"]
    assert (await client.patch(url, json={"finished": True})).json()["finished_at"]
    assert (await client.patch(url, json={"queued": False})).json()["queued_at"] is None
    assert (await client.patch(f"/readings/{uuid4()}", json={"page": 1})).status_code == 404


async def test_collections(sign_up: SignUp, worker: Worker) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    document_id = await add(alice, worker)
    body = {"name": "Forests", "document_ids": [document_id]}
    created = (await alice.post("/collections", json=body)).json()
    assert created["document_ids"] == [document_id]
    assert (await alice.post("/collections", json=body)).status_code == 409
    assert (await bob.post("/collections", json=body)).status_code == 404
    url = f"/collections/{created['id']}"
    assert (await bob.put(url, json={"name": "Mine now"})).status_code == 404
    changed = (await alice.put(url, json={"name": "Trees", "description": "All"})).json()
    assert (changed["name"], changed["document_ids"]) == ("Trees", [])
    assert (await alice.delete(url)).status_code == 204
    kinds = [event["kind"] for event in (await alice.get("/activity")).json()]
    assert kinds == ["upload"]


async def test_a_review_is_written_edited_and_verified(
    sign_up: SignUp, worker: Worker, model: ScriptedModel
) -> None:
    client = await sign_up("alice")
    document_id = await add(client, worker)
    started = await client.post("/reviews", json={"question": "Card fraud detection"})
    assert started.status_code == 202
    review = await finished(client, started.json()["id"])
    assert [s["heading"] for s in review["sections"]] == [
        "How common fraud is",
        "Detection quality",
    ]
    assert [paper["id"] for paper in review["references"]] == [document_id]
    statement = review["sections"][0]["statements"][0]
    assert statement["citations"][0]["check"] == "valid"

    def edited(text: str) -> dict[str, Any]:
        kept = {"id": statement["id"], "text": text}
        section = {"id": review["sections"][0]["id"], "heading": "Rarity", "statements": [kept]}
        return {"title": "My review", "sections": [section]}

    url = f"/reviews/{review['id']}"
    changed = (await client.put(url, json=edited("Card fraud makes up 55% of payments."))).json()
    assert len(changed["sections"]) == 1
    assert changed["sections"][0]["statements"][0]["checked"] is False
    checked = (await client.post(f"{url}/verify")).json()["sections"][0]["statements"][0]
    assert (checked["checked"], checked["citations"][0]["check"]) == (True, "number_not_in_source")
    await client.put(url, json=edited("Card fraud is rare."))
    checked = (await client.post(f"{url}/verify")).json()["sections"][0]["statements"][0]
    assert checked["citations"][0]["check"] == "valid"
    assert checked["citations"][0]["page_start"] == 1


async def test_reviews_are_private_and_hide_papers_that_were_unshared(
    sign_up: SignUp, worker: Worker
) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    document_id = await add(alice, worker)
    await share(alice, document_id, bob)
    started = (await bob.post("/reviews", json={"question": "Card fraud"})).json()
    review = await finished(bob, started["id"])
    url = f"/reviews/{review['id']}"
    assert (await alice.get(url)).status_code == 404
    await unshare(alice, document_id, bob)
    hidden = (await bob.get(url)).json()
    assert hidden["references"] == []
    assert all(s["withheld"] and s["statements"] == [] for s in hidden["sections"])
    assert (await bob.post(f"{url}/verify")).status_code == 200
    body = {"title": "x", "sections": []}
    assert (await bob.put(url, json=body)).status_code == 409
    await share(alice, document_id, bob)
    assert (await bob.get(url)).json()["sections"][0]["statements"]
    assert (await bob.delete(url)).status_code == 204
