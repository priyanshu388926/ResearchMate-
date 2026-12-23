"""PostgreSQL schema: the source of truth. Redis and Neo4j can be rebuilt from it."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy import text as sql
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from researchmate.domain.models import (
    DocumentStatus,
    JobKind,
    JobStatus,
    RunStatus,
    SectionKind,
    Visibility,
)
from researchmate.graph.models import EntityKind, Extractor


class Base(DeclarativeBase):
    # Fixed names let Alembic refer to constraints in later migrations.
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    type_annotation_map = {datetime: DateTime(timezone=True)}  # noqa: RUF012


def _one_of(column: str, values: type[StrEnum]) -> CheckConstraint:
    allowed = ", ".join(f"'{value}'" for value in values)
    return CheckConstraint(f"{column} IN ({allowed})", name=f"{column}_valid")


class UserRow(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    display_name: Mapped[str] = mapped_column(String(120))
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("owner_id", "file_sha256"),
        _one_of("visibility", Visibility),
        _one_of("status", DocumentStatus),
        CheckConstraint("file_sha256 ~ '^[0-9a-f]{64}$'", name="file_sha256_format"),
        CheckConstraint("page_count >= 1", name="page_count_positive"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    file_sha256: Mapped[str] = mapped_column(String(64))
    filename: Mapped[str] = mapped_column(String(255))
    visibility: Mapped[str] = mapped_column(String(16), server_default=Visibility.PRIVATE)
    status: Mapped[str] = mapped_column(String(16), server_default=DocumentStatus.PENDING)
    # Bibliographic fields stay empty until extraction finds them; they are never guessed.
    title: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[list[str]] = mapped_column(JSONB, server_default=sql("'[]'::jsonb"))
    year: Mapped[int | None]
    doi: Mapped[str | None] = mapped_column(String(255))
    arxiv_id: Mapped[str | None] = mapped_column(String(32))
    topic: Mapped[str | None] = mapped_column(String(80))
    page_count: Mapped[int | None]
    # Section headings as [{"path": [...], "page": n}], for the reading outline.
    outline: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, server_default=sql("'[]'::jsonb"))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())


class DocumentGrantRow(Base):
    """Read access given to a user who does not own the document."""

    __tablename__ = "document_grants"
    __table_args__ = (Index(None, "user_id"),)

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class ChunkRow(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunker_fingerprint", "ordinal"),
        CheckConstraint("ordinal >= 0", name="ordinal_not_negative"),
        CheckConstraint("page_start >= 1 AND page_end >= page_start", name="pages_in_order"),
        CheckConstraint("length(trim(text)) > 0", name="text_not_empty"),
        _one_of("kind", SectionKind),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    chunker_fingerprint: Mapped[str] = mapped_column(String(64))
    ordinal: Mapped[int]
    text: Mapped[str] = mapped_column(Text)
    page_start: Mapped[int]
    page_end: Mapped[int]
    kind: Mapped[str] = mapped_column(String(16), server_default=SectionKind.BODY)
    token_count: Mapped[int]
    section_path: Mapped[list[str]] = mapped_column(JSONB, server_default=sql("'[]'::jsonb"))


class IngestionJobRow(Base):
    """One processing attempt series. Failures stay here so the library can explain them."""

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        _one_of("status", JobStatus),
        _one_of("kind", JobKind),
        CheckConstraint("attempts >= 0", name="attempts_not_negative"),
        Index(None, "document_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(16), server_default=JobKind.INGEST)
    status: Mapped[str] = mapped_column(String(16), server_default=JobStatus.QUEUED)
    stage: Mapped[str | None] = mapped_column(String(32))
    attempts: Mapped[int] = mapped_column(server_default=sql("0"))
    error_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class ResearchRunRow(Base):
    """One question and what the workflow did with it."""

    __tablename__ = "research_runs"
    __table_args__ = (
        _one_of("status", RunStatus),
        Index(None, "user_id", "created_at"),
        Index(None, "conversation_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    # Follow-up questions share the ID of the first question's conversation.
    conversation_id: Mapped[uuid.UUID]
    question: Mapped[str] = mapped_column(Text)
    settings: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(16), server_default=RunStatus.RUNNING)
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, server_default=sql("'[]'::jsonb"))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(String(64))
    # The run whose answer was reused, when the cache had one.
    cached_from: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("research_runs.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    finished_at: Mapped[datetime | None]


class GraphFactRow(Base):
    """A fact with the passage it came from. Neo4j is built from this table."""

    __tablename__ = "graph_facts"
    __table_args__ = (
        _one_of("kind", EntityKind),
        _one_of("extractor", Extractor),
        Index(None, "document_id", "kind"),
        Index(None, "entity_key"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    # Reprocessing a paper replaces its chunks, which also removes its old facts.
    chunk_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("chunks.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(16))
    entity_key: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    quote: Mapped[str] = mapped_column(Text)
    extractor: Mapped[str] = mapped_column(String(16))
    support: Mapped[float | None]
    mentions: Mapped[int] = mapped_column(server_default=sql("1"))
    attributes: Mapped[dict[str, str]] = mapped_column(JSONB, server_default=sql("'{}'::jsonb"))


class NoteRow(Base):
    __tablename__ = "notes"
    __table_args__ = (Index(None, "user_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    page: Mapped[int]
    title: Mapped[str] = mapped_column(String(300))
    text: Mapped[str] = mapped_column(Text)
    quote: Mapped[str] = mapped_column(Text, server_default="")
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class ReadingRow(Base):
    """What one reader has done with one paper."""

    __tablename__ = "readings"
    __table_args__ = (CheckConstraint("furthest_page >= 0", name="page_not_negative"),)

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    furthest_page: Mapped[int] = mapped_column(server_default=sql("0"))
    opened_at: Mapped[datetime | None]
    # On the reading list since, and finished at.
    queued_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class CollectionRow(Base):
    __tablename__ = "collections"
    __table_args__ = (UniqueConstraint("user_id", "name"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, server_default="")
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())


class CollectionPaperRow(Base):
    __tablename__ = "collection_papers"

    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), primary_key=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )


class ReviewRow(Base):
    __tablename__ = "reviews"
    __table_args__ = (_one_of("status", RunStatus), Index(None, "user_id", "updated_at"))

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(300))
    question: Mapped[str] = mapped_column(Text)
    document_ids: Mapped[list[str] | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(16), server_default=RunStatus.RUNNING)
    error_code: Mapped[str | None] = mapped_column(String(64))
    sections: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, server_default=sql("'[]'::jsonb"))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())
