"""Language model clients. Both return validated structured output and token counts."""

import time
from typing import Any, Literal, Protocol

import anthropic
import httpx
import pydantic
from anthropic import AsyncAnthropic, transform_schema

from researchmate.core.config import Settings
from researchmate.core.errors import DependencyUnavailableError
from researchmate.domain.models import DomainModel

type Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Usage(DomainModel):
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    milliseconds: float = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            calls=self.calls + other.calls,
            milliseconds=self.milliseconds + other.milliseconds,
        )


class LLMError(DependencyUnavailableError):
    """The model did not return a usable reply. `reason` is safe to log."""

    def __init__(self, reason: str) -> None:
        super().__init__("The language model is unavailable or gave no usable answer.")
        self.reason = reason


class LanguageModel(Protocol):
    @property
    def model_id(self) -> str: ...

    async def complete[T: pydantic.BaseModel](
        self, *, system: str, user: str, schema: type[T], max_tokens: int
    ) -> tuple[T, Usage]: ...


class ClaudeModel:
    """Anthropic API. The SDK already retries temporary failures."""

    def __init__(self, client: AsyncAnthropic, *, model_id: str, effort: Effort) -> None:
        self._client = client
        self._model_id = model_id
        self._effort = effort

    @property
    def model_id(self) -> str:
        return self._model_id

    async def complete[T: pydantic.BaseModel](
        self, *, system: str, user: str, schema: type[T], max_tokens: int
    ) -> tuple[T, Usage]:
        started = time.perf_counter()
        try:
            response = await self._client.beta.messages.create(
                model=self._model_id,
                # Thinking tokens count towards this limit, so leave generous room.
                max_tokens=max(16_000, max_tokens),
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": self._effort,
                    "format": {"type": "json_schema", "schema": transform_schema(schema)},
                },
                # If a safety check declines a harmless question, another model answers it.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as error:
            raise LLMError("authentication") from error
        except anthropic.RateLimitError as error:
            raise LLMError("rate_limited") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"status_{error.status_code}") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("connection") from error
        # Check this first: a refused or cut-off reply does not match the schema.
        if response.stop_reason != "end_turn":
            raise LLMError(f"stopped_{response.stop_reason}")
        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            parsed = schema.model_validate_json(text)
        except pydantic.ValidationError as error:
            raise LLMError("invalid_output") from error
        usage = response.usage
        return parsed, Usage(
            input_tokens=usage.input_tokens
            + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0),
            output_tokens=usage.output_tokens,
            calls=1,
            milliseconds=(time.perf_counter() - started) * 1000,
        )


class ChatCompletionsModel:
    """Any server with an OpenAI-style endpoint and JSON schema support: Ollama, llama.cpp, vLLM."""

    def __init__(
        self, client: httpx.AsyncClient, *, model_id: str, extra_body: dict[str, Any] | None = None
    ) -> None:
        self._client = client
        self._extra_body = extra_body or {}
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    async def complete[T: pydantic.BaseModel](
        self, *, system: str, user: str, schema: type[T], max_tokens: int
    ) -> tuple[T, Usage]:
        started = time.perf_counter()
        body = {
            "model": self._model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": schema.model_json_schema(),
                },
            },
            **self._extra_body,
        }
        try:
            response = await self._client.post("chat/completions", json=body)
            response.raise_for_status()
            reply = response.json()
            parsed = schema.model_validate_json(reply["choices"][0]["message"]["content"])
        except httpx.HTTPStatusError as error:
            raise LLMError(f"status_{error.response.status_code}") from error
        except httpx.HTTPError as error:
            raise LLMError("connection") from error
        except (pydantic.ValidationError, KeyError, IndexError, ValueError) as error:
            raise LLMError("invalid_output") from error
        usage = reply.get("usage", {})
        return parsed, Usage(
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            calls=1,
            milliseconds=(time.perf_counter() - started) * 1000,
        )


class NoModel:
    """Used when no model is configured. Search and the library still work."""

    model_id = "none"

    async def complete[T: pydantic.BaseModel](
        self, *, system: str, user: str, schema: type[T], max_tokens: int
    ) -> tuple[T, Usage]:
        raise LLMError("not_configured")


def create_language_model(settings: Settings) -> LanguageModel:
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    if settings.llm_provider == "anthropic":
        # Without a key, the SDK looks for its own environment variables and sign-in.
        client = AsyncAnthropic(api_key=key, timeout=settings.llm_timeout_seconds)
        return ClaudeModel(client, model_id=settings.llm_model, effort=settings.llm_effort)
    if settings.llm_provider == "chat_completions":
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        http = httpx.AsyncClient(
            base_url=settings.llm_base_url.rstrip("/") + "/",
            headers=headers,
            timeout=settings.llm_timeout_seconds,
        )
        return ChatCompletionsModel(
            http, model_id=settings.llm_model, extra_body=settings.llm_extra_body
        )
    return NoModel()


def cost_usd(usage: Usage, settings: Settings) -> float | None:
    """None when no prices are configured, so an unknown cost is never shown as zero."""
    if settings.llm_input_price is None or settings.llm_output_price is None:
        return None
    return (
        usage.input_tokens * settings.llm_input_price
        + usage.output_tokens * settings.llm_output_price
    ) / 1_000_000
