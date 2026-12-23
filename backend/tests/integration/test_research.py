import asyncio
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from researchmate.bootstrap import Services
from researchmate.generation.llm import LLMError
from researchmate.ingestion.worker import Worker
from support import ScriptedModel, SignUp, drain, paper, upload

pytestmark = pytest.mark.integration


async def ask(client: httpx.AsyncClient, question: str, **body: Any) -> dict[str, Any]:
    response = await client.post("/research/runs", json={"question": question, **body})
    assert response.status_code == 202, response.text
    run: dict[str, Any] = response.json()
    async with asyncio.timeout(20):
        while run["status"] == "running":
            await asyncio.sleep(0.02)
            run = (await client.get(f"/research/runs/{run['id']}")).json()
    return run


async def library(client: httpx.AsyncClient, worker: Worker, marker: str) -> str:
    [result] = await upload(client, paper(marker))
    await drain(worker)
    return str(result["document"]["id"])


async def test_an_answer_cites_real_passages_and_reports_its_steps(
    sign_up: SignUp, worker: Worker
) -> None:
    client = await sign_up("alice")
    document_id = await library(client, worker, "curlew")
    run = await ask(client, "How rare is card fraud?")
    result = run["result"]
    assert (run["status"], result["answer"]["status"]) == ("succeeded", "answered")
    [claim] = result["answer"]["claims"]
    [citation] = claim["citations"]
    assert (citation["document_id"], citation["check"]) == (document_id, "valid")
    assert citation["chunk_id"] in {source["chunk_id"] for source in result["sources"]}
    assert [step["name"] for step in run["steps"]] == ["retrieve", "write", "check"]
    assert result["answer"]["usage"]["calls"] == 1
    assert run["cost_usd"] is None


async def test_rejected_claims_are_repaired_once_and_then_removed(
    sign_up: SignUp, worker: Worker, model: ScriptedModel
) -> None:
    client = await sign_up("alice")
    await library(client, worker, "whimbrel")
    invented = {
        "answerable": True,
        "claims": [
            {
                "text": "Fraud is common.",
                "kind": "source",
                "citations": [{"source": 1, "quote": "fraud happens all the time"}],
            }
        ],
    }
    model.replies = [invented]
    run = await ask(client, "Is card fraud rare?")
    assert run["result"]["answer"]["status"] == "answered"
    assert "Fraud is common. (its quote is not word for word" in model.calls[-1][1]

    model.replies = [invented, invented]
    run = await ask(client, "Is card fraud common?")
    answer = run["result"]["answer"]
    assert (answer["status"], answer["claims"]) == ("insufficient_evidence", [])
    assert answer["removed_claims"][0]["citations"][0]["check"] == "quote_not_found"
    assert run["steps"][-1]["name"] == "repair"


async def test_no_papers_means_no_model_call(sign_up: SignUp, model: ScriptedModel) -> None:
    client = await sign_up("newcomer")
    run = await ask(client, "How rare is card fraud?")
    assert run["result"]["answer"]["status"] == "insufficient_evidence"
    assert model.calls == []


async def test_same_and_similar_questions_reuse_an_answer_until_the_library_changes(
    sign_up: SignUp, worker: Worker, model: ScriptedModel
) -> None:
    client = await sign_up("alice")
    await library(client, worker, "dunlin")
    first = await ask(client, "How rare is card fraud?")
    exact = await ask(client, "how rare is  card fraud")
    # The test embedder ignores word order.
    similar = await ask(client, "How is card fraud rare?")
    for run in (exact, similar):
        assert run["cached_from"] == first["id"]
        assert run["result"]["answer"]["claims"] == first["result"]["answer"]["claims"]
        assert run["result"]["answer"]["usage"]["calls"] == 0
    assert len(model.calls) == 1

    for question, options in [
        ("How is card fraud not rare?", {}),
        ("How rare is card fraud?", {"use_cache": False}),
        ("How rare is card fraud?", {"preset": "bm25"}),
        ("How rare is card fraud?", {"filters": {"year_from": 1990}}),
    ]:
        assert (await ask(client, question, **options))["cached_from"] is None

    await library(client, worker, "knot")
    assert (await ask(client, "How rare is card fraud?"))["cached_from"] is None


async def test_cached_answers_are_not_shared_between_users(
    sign_up: SignUp, worker: Worker, services: Services
) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    secret = await library(alice, worker, "ptarmigan")
    question = "How rare is card fraud in the ptarmigan dataset?"
    run = await ask(alice, question)
    assert run["result"]["answer"]["status"] == "answered"
    other = await ask(bob, question)
    assert other["cached_from"] is None
    assert secret not in str(other)
    assert (await bob.get(f"/research/runs/{run['id']}")).status_code == 404
    conversation = run["conversation_id"]
    assert (await bob.get(f"/research/conversations/{conversation}")).status_code == 404
    body = {"question": "And now?", "conversation_id": conversation}
    assert (await bob.post("/research/runs", json=body)).status_code == 404


async def test_losing_access_hides_saved_answers_and_memory(
    sign_up: SignUp, worker: Worker, model: ScriptedModel
) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    shared = await library(alice, worker, "avocet")
    email = bob.headers["X-Email"]
    await alice.post(f"/documents/{shared}/readers", json={"email": email})
    run = await ask(bob, "How rare is card fraud in the avocet dataset?")
    assert "avocet" in str(run["result"])

    await alice.delete(f"/documents/{shared}/readers/{email}")
    hidden = (await bob.get(f"/research/runs/{run['id']}")).json()["result"]
    assert hidden["withheld"]
    assert "avocet" not in str(hidden)
    model.calls.clear()
    await ask(bob, "Is that a lot?", conversation_id=run["conversation_id"])
    assert "avocet" not in str(model.calls)


@pytest.mark.parametrize("redis_forgot", [False, True])
async def test_follow_up_questions_are_resolved_with_the_conversation(
    sign_up: SignUp,
    worker: Worker,
    model: ScriptedModel,
    services: Services,
    redis_forgot: bool,
) -> None:
    client = await sign_up("alice")
    await library(client, worker, "godwit")
    first = await ask(client, "How rare is card fraud?")
    conversation = first["conversation_id"]
    if redis_forgot:
        user = UUID(client.headers["X-User"])
        await services.research._memory.forget(user, UUID(conversation))
    second = await ask(client, "Which dataset?", conversation_id=conversation)
    assert second["steps"][0]["name"] == "resolve_question"
    assert second["result"]["resolved_question"] == "Which dataset? (card fraud)"
    assert "How rare is card fraud?" in next(u for name, u in model.calls if name == "Rewritten")

    [listed] = (await client.get("/research/conversations")).json()
    assert (listed["title"], listed["questions"]) == ("How rare is card fraud?", 2)
    runs = (await client.get(f"/research/conversations/{conversation}")).json()
    assert [run["id"] for run in runs] == [first["id"], second["id"]]
    assert (await client.delete(f"/research/conversations/{conversation}")).status_code == 204
    assert (await client.get("/research/conversations")).json() == []


async def test_model_failures_are_reported(
    sign_up: SignUp, worker: Worker, model: ScriptedModel
) -> None:
    client = await sign_up("alice")
    await library(client, worker, "sanderling")
    model.replies = [LLMError("rate_limited")]
    run = await ask(client, "How rare is card fraud?")
    assert (run["status"], run["error_code"]) == ("failed", "model_rate_limited")
    model.replies = [RuntimeError("secret detail")]
    run = await ask(client, "How rare is card fraud?")
    assert (run["error_code"], "secret detail" in str(run)) == ("internal_error", False)


async def test_unknown_runs_are_not_found(sign_up: SignUp) -> None:
    client = await sign_up("alice")
    assert (await client.get(f"/research/runs/{uuid4()}")).status_code == 404
