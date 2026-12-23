import json
from typing import Any

import httpx
import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic import BaseModel, SecretStr

from researchmate.core.config import Settings
from researchmate.generation.llm import (
    ChatCompletionsModel,
    ClaudeModel,
    LanguageModel,
    LLMError,
    Usage,
    cost_usd,
    create_language_model,
)


class Reply(BaseModel):
    text: str


def model_for(kind: str, status: int, body: dict[str, Any], seen: list[Any]) -> LanguageModel:
    if kind == "claude":
        # The Anthropic SDK uses httpx2, which has the same interface as httpx.
        def answer(request: httpx2.Request) -> httpx2.Response:
            seen.append((dict(request.headers), json.loads(request.content)))
            return httpx2.Response(status, json=body)

        client = AsyncAnthropic(
            api_key="test",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(answer)),
        )
        return ClaudeModel(client, model_id="claude-opus-5-6", effort="medium")

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append((dict(request.headers), json.loads(request.content)))
        return httpx.Response(status, json=body)

    http = httpx.AsyncClient(transport=httpx.MockTransport(reply), base_url="http://llm/v1/")
    return ChatCompletionsModel(http, model_id="local")


def claude_body(text: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 3},
    }


def chat_body(text: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 13, "completion_tokens": 5},
    }


BODIES = {"claude": claude_body, "chat": chat_body}


@pytest.mark.parametrize("kind", BODIES)
async def test_clients_return_validated_output_and_token_counts(kind: str) -> None:
    seen: list[Any] = []
    model = model_for(kind, 200, BODIES[kind]('{"text": "hi"}'), seen)
    reply, usage = await model.complete(system="s", user="u", schema=Reply, max_tokens=50)
    assert reply.text == "hi"
    assert (usage.input_tokens, usage.output_tokens, usage.calls) == (13, 5, 1)
    assert '"text"' in json.dumps(seen[0][1])  # the schema was sent


async def test_the_claude_request_matches_what_the_api_accepts() -> None:
    seen: list[Any] = []
    model = model_for("claude", 200, claude_body('{"text": "hi"}'), seen)
    await model.complete(system="s", user="u", schema=Reply, max_tokens=50)
    headers, body = seen[0]
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    assert not {"temperature", "top_p", "top_k"} & body.keys()


@pytest.mark.parametrize("kind", BODIES)
async def test_failures_become_one_error_with_a_reason(kind: str) -> None:
    async def reason(status: int, body: dict[str, Any]) -> str:
        with pytest.raises(LLMError) as caught:
            await model_for(kind, status, body, []).complete(
                system="s", user="u", schema=Reply, max_tokens=50
            )
        return caught.value.reason

    assert await reason(200, BODIES[kind]("not json")) == "invalid_output"
    assert await reason(500, {"error": {"type": "x", "message": "y"}}) == "status_500"
    if kind == "claude":
        assert await reason(200, claude_body("", "refusal")) == "stopped_refusal"
        cut_off = claude_body('{"text": "h', "max_tokens")
        assert await reason(200, cut_off) == "stopped_max_tokens"


async def test_provider_is_chosen_by_settings(unit_settings: Settings) -> None:
    chosen = {
        provider: create_language_model(
            unit_settings.model_copy(
                update={"llm_provider": provider, "llm_api_key": SecretStr("k")}
            )
        )
        for provider in ("none", "anthropic", "chat_completions")
    }
    assert isinstance(chosen["anthropic"], ClaudeModel)
    assert isinstance(chosen["chat_completions"], ChatCompletionsModel)
    with pytest.raises(LLMError, match="unavailable"):
        await chosen["none"].complete(system="", user="", schema=Reply, max_tokens=1)


def test_cost_is_unknown_without_prices(unit_settings: Settings) -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=500_000)
    assert cost_usd(usage, unit_settings) is None
    priced = unit_settings.model_copy(update={"llm_input_price": 4.0, "llm_output_price": 20.0})
    assert cost_usd(usage, priced) == 14.0
