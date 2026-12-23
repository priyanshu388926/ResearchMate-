"""Load the demonstration corpus: `python -m researchmate.tools.corpus`.

The papers are downloaded from arXiv and not stored in the repository, because most of their
licences do not allow redistribution. The manifest pins each version and its SHA-256, and a
fixed owner account makes document and chunk IDs the same on every machine.
"""

import argparse
import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import structlog
from pydantic import BaseModel, TypeAdapter
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from researchmate.bootstrap import Services, open_services
from researchmate.core.config import get_settings
from researchmate.core.logging import configure_logging
from researchmate.documents.service import DocumentChanges
from researchmate.domain.models import Visibility
from researchmate.infra.db.models import UserRow

log = structlog.get_logger(__name__)

CORPUS_OWNER_ID = uuid.UUID("b1a5e0c0-0000-4000-8000-000000000001")
REPOSITORY = Path(__file__).resolve().parents[4]
MANIFEST = REPOSITORY / "corpus" / "manifest.json"
CACHE = REPOSITORY / "data" / "corpus"
# arXiv asks automated clients to wait three seconds between requests.
_DELAY_SECONDS = 3


class Paper(BaseModel):
    arxiv: str
    title: str
    authors: list[str]
    year: int
    topic: str
    licence: str
    sha256: str


def read_manifest(path: Path = MANIFEST) -> list[Paper]:
    return TypeAdapter(list[Paper]).validate_json(path.read_bytes())


async def _fetch(client: httpx.AsyncClient, paper: Paper) -> bytes:
    path = CACHE / f"{paper.arxiv}.pdf"
    if path.exists():
        data = path.read_bytes()
    else:
        response = await client.get(f"https://arxiv.org/pdf/{paper.arxiv}")
        response.raise_for_status()
        data = response.content
        await asyncio.sleep(_DELAY_SECONDS)
    if hashlib.sha256(data).hexdigest() != paper.sha256:
        raise RuntimeError(f"{paper.arxiv}: the file differs from the manifest")
    path.write_bytes(data)
    return data


async def _once(data: bytes) -> AsyncIterator[bytes]:
    yield data


async def load(services: Services) -> None:
    async with AsyncSession(services.engine) as session, session.begin():
        await session.execute(
            insert(UserRow)
            .values(
                id=CORPUS_OWNER_ID,
                email="corpus@researchmate.invalid",
                display_name="Demonstration corpus",
                password_hash="!",  # noqa: S106  # not a valid hash, so nobody can sign in
            )
            .on_conflict_do_nothing()
        )
    CACHE.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(follow_redirects=True, timeout=60) as client:
        for paper in read_manifest():
            data = await _fetch(client, paper)
            document, is_new = await services.documents.upload(
                CORPUS_OWNER_ID, f"{paper.arxiv}.pdf", _once(data)
            )
            await services.documents.update(
                CORPUS_OWNER_ID,
                document.id,
                DocumentChanges(
                    title=paper.title,
                    authors=paper.authors,
                    year=paper.year,
                    topic=paper.topic,
                    visibility=Visibility.PUBLIC,
                ),
            )
            log.info("paper_loaded", arxiv=paper.arxiv, is_new=is_new)


async def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    settings = get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json)
    async with open_services(settings) as services:
        await load(services)


if __name__ == "__main__":
    asyncio.run(main())
