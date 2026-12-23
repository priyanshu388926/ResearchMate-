import pytest
from pydantic import ValidationError

from researchmate.core.config import Settings

PASSWORDS = {
    "secret_key": "s" * 32,
    "postgres_password": "p@ss/word:1",
    "redis_password": "redis-pass",
    "neo4j_password": "neo4j-pass",
}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PASSWORDS:
        monkeypatch.delenv(f"RM_{name.upper()}", raising=False)


def test_missing_passwords_stop_startup() -> None:
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)
    assert {e["loc"][0] for e in error.value.errors()} == set(PASSWORDS)


def test_rejected_password_is_not_shown_in_the_error() -> None:
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, **{**PASSWORDS, "redis_password": "short"})
    assert "short" not in str(error.value).replace("too_short", "").replace("string_too_short", "")


def test_passwords_are_hidden_but_reach_the_url_escaped() -> None:
    settings = Settings(_env_file=None, **PASSWORDS)
    assert "p@ss" not in repr(settings)
    assert "p%40ss%2Fword%3A1" in settings.postgres_url.render_as_string(hide_password=False)


def test_environment_variables_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RM_REDIS_PORT", "7000")
    assert Settings(_env_file=None, **PASSWORDS).redis_port == 7000
