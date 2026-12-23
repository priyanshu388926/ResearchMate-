"""Typed settings, read from RM_* environment variables and an optional .env file."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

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

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = Field(min_length=8)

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
