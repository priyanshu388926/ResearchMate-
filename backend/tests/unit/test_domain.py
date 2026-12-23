import uuid
from typing import Any

import pytest
from pydantic import ValidationError

from researchmate.domain.ids import chunk_id, document_id
from researchmate.domain.models import AccessScope, Chunk, SearchRequest

SHA = "a" * 64
OWNER = uuid.UUID(int=1)


def make_chunk(**changes: Any) -> Chunk:
    document = uuid.UUID(int=2)
    values = {
        "id": uuid.UUID(int=3),
        "document_id": document,
        "ordinal": 0,
        "text": "Isolation forests score anomalies.",
        "page_start": 4,
        "page_end": 5,
    }
    return Chunk(**{**values, **changes})


def test_document_ids_are_stable_and_separate_owners() -> None:
    assert document_id(OWNER, SHA) == document_id(OWNER, SHA)
    assert document_id(OWNER, SHA) != document_id(uuid.UUID(int=9), SHA)
    assert document_id(OWNER, SHA) != document_id(OWNER, "b" * 64)


def test_document_id_values_never_change() -> None:
    """The evaluation dataset stores these IDs. If this fails, its labels are broken."""
    assert str(document_id(OWNER, SHA)) == "8ea0993b-c084-5009-a81f-5b38fb173541"
    assert str(chunk_id(OWNER, "v1", 0)) == "2b891153-06b5-599e-9908-0d8da16b3b88"


def test_chunk_ids_change_with_the_chunker() -> None:
    document = document_id(OWNER, SHA)
    ids = {chunk_id(document, "v1", 0), chunk_id(document, "v1", 1), chunk_id(document, "v2", 0)}
    assert len(ids) == 3


@pytest.mark.parametrize("sha", ["", "A" * 64, "a" * 63, "a" * 64 + "\n"])
def test_document_id_rejects_malformed_hashes(sha: str) -> None:
    with pytest.raises(ValueError, match="64 lowercase hex"):
        document_id(OWNER, sha)


@pytest.mark.parametrize(
    "changes",
    [{"page_start": 0}, {"page_start": 5, "page_end": 4}, {"text": "  "}, {"ordinal": -1}],
)
def test_chunk_rejects_broken_provenance(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_chunk(**changes)


def test_search_cannot_be_built_without_an_access_scope() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query="credit risk")  # type: ignore[call-arg]
    assert SearchRequest(query="credit risk", scope=AccessScope(user_id=OWNER)).top_k == 10
