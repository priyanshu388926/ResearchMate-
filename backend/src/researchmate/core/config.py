"""Typed settings, read from RM_* environment variables and an optional .env file."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

_REPO_ENV_FILE = Path(__file__).resolve().parents[4] / ".env"


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """Passwords have no defaults, so a missing one stops startup instead of being guessed."""

    model_config = SettingsConfigDict(
        env_prefix="RM_",
        env_file=_REPO_ENV_FILE,
        extra="ignore",
        frozen=True,
        # Keep rejected values, which may be passwords, out of startup errors.
        hide_input_in_errors=True,
    )

    environment: Environment = Environment.DEVELOPMENT
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "researchmate"
    postgres_user: str = "researchmate"
    postgres_password: SecretStr = Field(min_length=8)

    redis_host: str = "localhost"
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_password: SecretStr = Field(min_length=8)
    # Starts every key and index name, so tests can share a server with development.
    redis_prefix: str = Field(default="rm", pattern=r"^[a-z0-9_]+$")

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = Field(min_length=8)

    # Signs login tokens. Changing it signs everyone out.
    secret_key: SecretStr = Field(min_length=32)
    token_ttl_hours: int = Field(default=12, ge=1, le=24 * 30)
    allow_registration: bool = True

    storage_dir: Path = _REPO_ENV_FILE.parent / "data" / "files"
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    max_files_per_upload: int = Field(default=20, ge=1, le=100)
    max_pages: int = Field(default=300, ge=1)
    parse_timeout_seconds: float = Field(default=120, gt=0)

    chunk_size: int = Field(default=320, ge=64, le=500)
    chunk_overlap: int = Field(default=48, ge=0)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Must match the model. Known up front so the API can name the index without loading it.
    embedding_dimensions: int = Field(default=384, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1)
    # None picks the Apple GPU or CUDA when available, otherwise the CPU.
    model_device: Literal["cpu", "mps", "cuda"] | None = None

    reranker_model: str = "BAAI/bge-reranker-base"
    # Higher finds closer vectors but is slower.
    hnsw_ef_runtime: int = Field(default=200, ge=10, le=4096)

    # "none" keeps search and the library working without a language model.
    llm_provider: Literal["none", "anthropic", "chat_completions"] = "none"
    llm_model: str = "claude-opus-5-6"
    llm_api_key: SecretStr | None = None
    # Only for "chat_completions". The default is Ollama's address.
    llm_base_url: str = "http://localhost:11434/v1"
    # Extra fields for the request, as JSON. Qwen3 on Ollama needs {"reasoning_effort": "none"}
    # to answer without a long hidden reasoning phase.
    llm_extra_body: dict[str, Any] = Field(default_factory=dict)
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_timeout_seconds: float = Field(default=180, gt=0)
    # US dollars per million tokens. Leave empty if unknown; costs are then not reported.
    llm_input_price: float | None = Field(default=None, ge=0)
    llm_output_price: float | None = Field(default=None, ge=0)

    entailment_model: str = "cross-encoder/nli-deberta-v3-base"
    support_threshold: float = Field(default=0.5, ge=0, le=1)
    # How many passages the language model reads.
    answer_passages: int = Field(default=6, ge=1, le=30)

    # Questions one API process works on at the same time.
    research_concurrency: int = Field(default=2, ge=1)
    research_timeout_seconds: float = Field(default=900, gt=0)
    answer_cache_hours: float = Field(default=24, ge=0)
    # Cosine similarity above which two questions share an answer. See docs/decisions.md.
    semantic_cache_threshold: float = Field(default=0.96, ge=0.5, le=1)
    session_memory_hours: float = Field(default=24, gt=0)

    # Questions, labels and experiment results.
    evaluation_dir: Path = _REPO_ENV_FILE.parent / "evaluation"
    # Accounts that may change the evaluation labels and start experiments, as a JSON list.
    evaluation_reviewers: frozenset[str] = frozenset()

    job_max_attempts: int = Field(default=3, ge=1)
    # A job whose worker has been silent this long is given to another worker.
    job_reclaim_seconds: float = Field(default=60, gt=0)

    health_timeout_seconds: float = Field(default=2.0, gt=0, le=30)

    @property
    def postgres_url(self) -> URL:
        return URL.create(
            "postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()  # values come from the environment
