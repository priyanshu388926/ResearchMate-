import json
import logging

import pytest
import structlog

from researchmate.core.logging import configure_logging, redact_sensitive

CONFIDENTIAL = "unpublished chargeback finding"


def test_redacts_content_and_secrets_at_any_depth() -> None:
    event = {
        "event": "retrieved",
        "document_id": "d1",
        "query": CONFIDENTIAL,
        "hits": [{"chunk_text": CONFIDENTIAL, "page": 3}],
        "client": {"openai_api_key": "sk-1"},
    }
    result = redact_sensitive(None, "info", event)
    assert CONFIDENTIAL not in str(result)
    assert "sk-1" not in str(result)
    assert result["document_id"] == "d1"
    assert result["hits"][0]["page"] == 3
    assert result["query"] == f"[redacted len={len(CONFIDENTIAL)}]"


@pytest.mark.parametrize("use_json", [True, False])
def test_tracebacks_do_not_contain_local_variables(
    capsys: pytest.CaptureFixture[str], use_json: bool
) -> None:
    configure_logging(level="INFO", json=use_json)

    def fail() -> None:
        passage = CONFIDENTIAL  # noqa: F841
        raise RuntimeError("parser failed")

    try:
        fail()
    except RuntimeError:
        structlog.get_logger("test").exception("ingestion_failed")
    output = capsys.readouterr().out
    assert "parser failed" in output
    assert CONFIDENTIAL not in output


def test_standard_library_logs_use_the_same_pipeline(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    logging.getLogger("some.library").warning("hello", extra={"prompt": CONFIDENTIAL})
    record = json.loads(capsys.readouterr().out)
    assert record["event"] == "hello"
    assert record["level"] == "warning"
    assert CONFIDENTIAL not in str(record)


@pytest.mark.parametrize("name", ["uvicorn.access", "httpx"])
def test_loggers_that_print_full_urls_are_silent(
    capsys: pytest.CaptureFixture[str], name: str
) -> None:
    configure_logging(level="DEBUG", json=True)
    logging.getLogger(name).info("GET /search?q=%s", CONFIDENTIAL)
    assert capsys.readouterr().out == ""
