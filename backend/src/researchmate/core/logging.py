"""Structured logging that keeps document content and credentials out of the logs.

Redaction works on field names, so it only protects content passed as a named field.
Never interpolate document text, questions or answers into the event message itself.
"""

import logging
import sys
from collections.abc import Mapping
from typing import Any

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

CONTENT_KEYS = frozenset(
    {"text", "content", "chunk", "chunks", "query", "question", "answer", "prompt", "claim"}
    | {"completion", "messages", "body", "input", "evidence", "reference_answer"}
)
SECRET_KEYS = frozenset(
    {"password", "token", "secret", "api_key", "authorization", "cookie", "access_token"}
)


def _redact(key: str, value: Any) -> Any:
    lowered = key.lower()
    if lowered in SECRET_KEYS or lowered.endswith(("_password", "_secret", "_api_key", "_token")):
        return "[secret]"
    if lowered in CONTENT_KEYS or lowered.endswith("_text"):
        # The size is useful for debugging and reveals nothing about the content.
        size = len(value) if hasattr(value, "__len__") else None
        return f"[redacted len={size}]"
    if isinstance(value, Mapping):
        return {k: _redact(str(k), v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_redact("", item) for item in value]
    return value


def redact_sensitive(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    return {key: _redact(key, value) for key, value in event_dict.items()}


def _shared_processors() -> list[Processor]:
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.stdlib.ExtraAdder(),
        redact_sensitive,
    ]


def configure_logging(*, level: str, json: bool) -> None:
    """Send structlog and standard-library loggers (uvicorn, SQLAlchemy) through one pipeline."""
    # Local variables in tracebacks can hold document text, so they are never included.
    json_tracebacks = structlog.processors.ExceptionRenderer(
        structlog.tracebacks.ExceptionDictTransformer(show_locals=False)
    )
    renderer: list[Processor] = (
        [json_tracebacks, structlog.processors.JSONRenderer()]
        if json
        else [structlog.dev.ConsoleRenderer(exception_formatter=structlog.dev.plain_traceback)]
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=_shared_processors(),
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, *renderer],
        )
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    # uvicorn's own access log includes query strings; RequestContextMiddleware replaces it.
    logging.getLogger("uvicorn.access").disabled = True
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True

    # At INFO, HTTP clients log full URLs, and a URL's query string can contain a question.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *_shared_processors(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
