from typing import Any

import httpx
import pytest
from test_research import ask

from researchmate.generation.llm import LLMError
from researchmate.ingestion.worker import Worker
from support import ScriptedModel, SignUp, drain, paper, upload

pytestmark = pytest.mark.integration

INVENTED = {
    "answerable": True,
    "claims": [
        {
            "text": "Fraud is common.",
            "kind": "source",
            "citations": [{"source": 1, "quote": "fraud happens all the time"}],
        }
    ],
}
NOTHING = {"answerable": False, "claims": []}


def call(tool: str, query: str = "", sources: tuple[int, ...] = ()) -> dict[str, Any]:
    return {"tool": tool, "query": query, "sources": list(sources)}


def path(run: dict[str, Any]) -> list[str]:
    return [step["name"] for step in run["steps"]]


@pytest.fixture
async def client(sign_up: SignUp, worker: Worker) -> httpx.AsyncClient:
    client = await sign_up("alice")
    await upload(client, paper("turnstone"), paper("redshank"))
    await drain(worker)
    return client


async def test_a_simple_question_takes_the_short_path(client: httpx.AsyncClient) -> None:
    run = await ask(client, "How rare is card fraud?", mode="agents")
    assert run["result"]["answer"]["status"] == "answered"
    assert path(run) == ["retrieve", "assess", "write", "review"]
    assert [step["agent"] for step in run["steps"]] == ["research", "research", "writer", "review"]


async def test_the_research_agent_can_search_again_and_choose_sources(
    client: httpx.AsyncClient, model: ScriptedModel
) -> None:
    model.tool_calls = [call("search", "recall forest", (2,)), call("finish", "", (2, 99, 1))]
    run = await ask(client, "How rare is card fraud?", mode="agents")
    assert path(run) == ["retrieve", "assess", "retrieve", "assess", "write", "review"]
    chosen = [source["chunk_id"] for source in run["result"]["sources"]]
    assert len(chosen) == 2  # the number 99 does not exist
    assert "recall forest" in next(
        user for name, user in reversed(model.calls) if name == "ToolCall"
    )


async def test_searching_stops_at_the_limit_and_when_it_repeats(
    client: httpx.AsyncClient, model: ScriptedModel
) -> None:
    model.tool_calls = [call("search", f"another idea {i}") for i in range(20)]
    run = await ask(client, "How rare is card fraud?", mode="agents")
    assert path(run).count("retrieve") == 3
    assert run["status"] == "succeeded"
    model.tool_calls = [call("search", "How rare is CARD fraud today?")] * 5
    run = await ask(client, "How rare is card fraud today?", mode="agents")
    assert path(run).count("retrieve") == 1


async def test_review_repairs_once_then_removes(
    client: httpx.AsyncClient, model: ScriptedModel
) -> None:
    model.replies = [INVENTED]
    run = await ask(client, "Is card fraud rare?", mode="agents")
    assert path(run)[-4:] == ["write", "review", "write", "review"]
    assert run["result"]["answer"]["status"] == "answered"

    model.replies = [INVENTED] * 9
    run = await ask(client, "Is card fraud common?", mode="agents")
    answer = run["result"]["answer"]
    assert (answer["status"], answer["claims"]) == ("insufficient_evidence", [])
    assert path(run).count("write") <= 3


async def test_missing_evidence_leads_to_one_more_search_and_then_an_honest_answer(
    client: httpx.AsyncClient, model: ScriptedModel
) -> None:
    model.replies = [NOTHING] * 9
    run = await ask(client, "What is the capital of Mongolia?", mode="agents")
    assert run["result"]["answer"]["status"] == "insufficient_evidence"
    assert path(run) == ["retrieve", "assess", "write", "review"] * 2


async def test_comparisons_use_the_analysis_agent(
    client: httpx.AsyncClient, model: ScriptedModel, enricher: Worker
) -> None:
    question = "Compare the limitations of these papers"
    unread = await ask(client, question, mode="agents")
    [step] = [s for s in unread["steps"] if s["name"] == "analyse"]
    assert (step["agent"], step["detail"]["model_calls"]) == ("analysis", 1)

    await drain(enricher)
    stored = await ask(client, "Compare the findings of these papers", mode="agents")
    [step] = [s for s in stored["steps"] if s["name"] == "analyse"]
    # Only the one paper that the research agent chose is analysed.
    assert (step["detail"]["model_calls"], step["detail"]["evidence"]) == (0, 1)


async def test_an_unreadable_tool_call_does_not_stop_the_answer(
    client: httpx.AsyncClient, model: ScriptedModel
) -> None:
    model.tool_calls = [LLMError("invalid_output")]
    run = await ask(client, "How rare is card fraud?", mode="agents")
    assert run["result"]["answer"]["status"] == "answered"
    model.tool_calls = [LLMError("connection")]
    run = await ask(client, "How rare is card fraud here?", mode="agents")
    assert run["error_code"] == "model_connection"


async def test_an_empty_library_ends_without_a_model_call(
    sign_up: SignUp, model: ScriptedModel
) -> None:
    run = await ask(await sign_up("newcomer"), "How rare is card fraud?", mode="agents")
    assert run["result"]["answer"]["status"] == "insufficient_evidence"
    assert model.calls == []
