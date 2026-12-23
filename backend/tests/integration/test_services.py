"""Run against the real databases started by docker compose."""

import struct
import uuid

import httpx
import pytest
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from researchmate.api.app import create_app
from researchmate.core.config import Settings
from researchmate.domain.ids import chunk_id, document_id
from researchmate.infra.db.models import ChunkRow, DocumentRow, UserRow
from researchmate.infra.resources import Resources
from support import run_alembic

pytestmark = pytest.mark.integration


async def test_api_reports_ready(settings: Settings) -> None:
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.get("/health/ready")
    assert response.status_code == 200, response.text


def test_migrations_match_the_models_and_can_be_reversed(settings: Settings) -> None:
    run_alembic("check", database=settings.postgres_db)
    run_alembic("downgrade", "base", database=settings.postgres_db)
    run_alembic("upgrade", "head", database=settings.postgres_db)


async def add_document(session: AsyncSession) -> DocumentRow:
    owner = UserRow(
        id=uuid.uuid4(), email=f"{uuid.uuid4()}@example.com", display_name="A", password_hash="x"
    )
    session.add(owner)
    await session.flush()
    sha = uuid.uuid4().hex * 2
    document = DocumentRow(
        id=document_id(owner.id, sha), owner_id=owner.id, file_sha256=sha, filename="paper.pdf"
    )
    session.add(document)
    await session.flush()
    await session.refresh(document)
    return document


async def test_documents_are_private_by_default_and_delete_their_chunks(
    resources: Resources,
) -> None:
    async with AsyncSession(resources.engine) as session:
        document = await add_document(session)
        assert document.visibility == "private"
        assert document.status == "pending"
        chunk = ChunkRow(
            id=chunk_id(document.id, "v1", 0),
            document_id=document.id,
            chunker_fingerprint="v1",
            ordinal=0,
            text="Evidence.",
            page_start=2,
            page_end=2,
            token_count=2,
        )
        session.add(chunk)
        await session.flush()
        await session.delete(document)
        await session.flush()
        assert await session.scalar(select(func.count()).select_from(ChunkRow)) == 0


async def test_database_rejects_a_chunk_without_a_valid_page(resources: Resources) -> None:
    async with AsyncSession(resources.engine) as session:
        document = await add_document(session)
        session.add(
            ChunkRow(
                id=uuid.uuid4(),
                document_id=document.id,
                chunker_fingerprint="v1",
                ordinal=0,
                text="confidential passage",
                page_start=0,
                page_end=0,
                token_count=2,
            )
        )
        with pytest.raises(IntegrityError, match="pages_in_order") as error:
            await session.flush()
    assert "PARAMETERS HIDDEN" in str(error.value).upper()


async def test_redis_supports_the_search_features_the_design_needs(resources: Resources) -> None:
    """BM25 and filtered cosine KNN on one index. This is what Phase 3 builds on."""
    redis: Redis = resources.redis
    prefix = f"test:{uuid.uuid4().hex}"
    schema = "text TEXT owner TAG v VECTOR FLAT 6 TYPE FLOAT32 DIM 2 DISTANCE_METRIC COSINE"
    await redis.execute_command(
        *f"FT.CREATE {prefix} ON HASH PREFIX 1 {prefix}: SCHEMA {schema}".split()
    )
    try:
        rows = {"1": ("fraud detection", "alice", (1.0, 0.0)), "2": ("credit", "bob", (0.9, 0.1))}
        for key, (body, owner, vector) in rows.items():
            await redis.hset(
                f"{prefix}:{key}",
                mapping={"text": body, "owner": owner, "v": struct.pack("2f", *vector)},
            )
        bm25 = await redis.execute_command(
            "FT.SEARCH", prefix, "fraud", "SCORER", "BM25STD", "NOCONTENT"
        )
        knn = await redis.execute_command(
            *("FT.SEARCH", prefix, "(@owner:{bob})=>[KNN 5 @v $q]", "NOCONTENT"),
            *("PARAMS", "2", "q", struct.pack("2f", 1.0, 0.0), "DIALECT", "2"),
        )
        assert f"{prefix}:1" in str(bm25)
        assert f"{prefix}:2" not in str(bm25)
        assert f"{prefix}:2" in str(knn)
        assert f"{prefix}:1" not in str(knn), "the owner filter must exclude Alice's chunk"
    finally:
        await redis.execute_command("FT.DROPINDEX", prefix, "DD")
