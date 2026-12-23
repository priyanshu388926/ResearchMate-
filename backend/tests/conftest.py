import pytest

from researchmate.core.config import Settings


@pytest.fixture
def unit_settings() -> Settings:
    return Settings(
        _env_file=None,
        secret_key="k" * 32,
        postgres_password="test-pass",
        redis_password="test-pass",
        neo4j_password="test-pass",
        health_timeout_seconds=0.1,
    )
