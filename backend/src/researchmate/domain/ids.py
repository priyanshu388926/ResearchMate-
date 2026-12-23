"""Deterministic IDs.

The evaluation dataset refers to documents and chunks by ID. Random IDs would break those
references on every re-ingestion, so IDs are derived from what they identify.
"""

import re
import uuid

_NAMESPACE = uuid.UUID("6f0c3c1e-6a55-4d0c-9a5e-0d2b9d1f7a10")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def document_id(owner_id: uuid.UUID, file_sha256: str) -> uuid.UUID:
    """Same owner and same bytes give the same document; two owners never share one."""
    if not _SHA256.fullmatch(file_sha256):
        raise ValueError("file_sha256 must be 64 lowercase hex characters")
    return uuid.uuid5(_NAMESPACE, f"document:{owner_id}:{file_sha256}")


def chunk_id(document: uuid.UUID, chunker_fingerprint: str, ordinal: int) -> uuid.UUID:
    """The fingerprint covers chunk size, overlap and algorithm version.

    Changing the chunker therefore changes every chunk ID, so results produced with
    different chunking can never be compared by accident.
    """
    if ordinal < 0:
        raise ValueError("ordinal must not be negative")
    return uuid.uuid5(_NAMESPACE, f"chunk:{document}:{chunker_fingerprint}:{ordinal}")
