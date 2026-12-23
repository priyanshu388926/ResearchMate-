"""Where experiments keep their raw results, and what is recorded about each run."""

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from researchmate.bootstrap import Services
from researchmate.evaluation.dataset import EVALUATION, REPOSITORY


def _commit() -> str:
    def git(*arguments: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", *arguments],  # noqa: S607
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + (
        "+changes" if git("status", "--porcelain", "--", "backend/src") else ""
    )


def describe(services: Services, **extra: Any) -> dict[str, Any]:
    """Enough to explain a difference between two runs."""
    settings = services.settings
    questions = (EVALUATION / "questions.json").read_bytes()
    return {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _commit(),
        "questions_sha256": hashlib.sha256(questions).hexdigest(),
        "index": services.index.name,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "entailment_model": settings.entailment_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "hardware": f"{os.cpu_count()} CPU cores, {platform.machine()}, {platform.system()}",
        **extra,
    }


def save_run(name: str, about: dict[str, Any], rows: Iterable[dict[str, Any]]) -> Path:
    """One folder for each experiment. A new run replaces the old one; git keeps the history."""
    folder = EVALUATION / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "about.json").write_text(json.dumps(about, indent=1) + "\n")
    with (folder / "raw.jsonl").open("w") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return folder


def load_run(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    folder = EVALUATION / "results" / name
    about = json.loads((folder / "about.json").read_text())
    return about, [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
