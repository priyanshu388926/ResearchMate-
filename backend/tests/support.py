"""Shared test helpers: PDF drawing, a fast embedder and migrations."""

import hashlib
import io
import os
import re
import subprocess
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from researchmate.ingestion.worker import Worker

BACKEND = Path(__file__).parents[1]

type SignUp = Callable[[str], Awaitable[httpx.AsyncClient]]
type Page = Sequence[tuple[str, str]]


def make_pdf(pages: Sequence[Page], *, title: str = "", password: str | None = None) -> bytes:
    """Draw pages of (style, text) lines. Styles: title, heading, body, footer."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=A4, encrypt=password)
    canvas.setTitle(title)
    fonts = {
        "title": ("Helvetica-Bold", 20),
        "heading": ("Helvetica-Bold", 13),
        "body": ("Helvetica", 10),
        "footer": ("Helvetica", 8),
    }
    for page in pages:
        y = 800
        for style, text in page:
            canvas.setFont(*fonts[style])
            canvas.drawString(50, 30 if style == "footer" else y, text)
            y -= 24 if style == "title" else 14
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


FILLER = [("body", f"Filler sentence number {i} keeps the page long enough.") for i in range(6)]


def paper(marker: str | None = None) -> bytes:
    marker = marker or uuid.uuid4().hex
    return make_pdf(
        [
            [
                ("title", "Detecting Card Fraud with Forests"),
                ("heading", "1 Introduction"),
                ("body", f"Card fraud is rare in the {marker} dataset."),
                *FILLER,
            ],
            [("heading", "2 Results"), ("body", "The forest reached a recall of 0.81."), *FILLER],
            [("heading", "References"), ("body", "[1] A. Author. A cited paper. 2019."), *FILLER],
        ]
    )


async def upload(client: httpx.AsyncClient, *files: bytes) -> list[dict[str, Any]]:
    parts = [("files", (f"p{i}.pdf", data, "application/pdf")) for i, data in enumerate(files)]
    response = await client.post("/documents", files=parts)
    assert response.status_code == 202, response.text
    results: list[dict[str, Any]] = response.json()
    return results


async def drain(worker: Worker) -> None:
    while await worker.run_once(block_ms=50):
        pass


class WordEmbedder:
    """A fast stand-in for BGE: hashed bags of words, so shared words mean similar vectors."""

    model_id = "test/words"
    dimensions = 64

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(text.split()) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0  # noqa: S324
        norm = sum(x * x for x in vector) ** 0.5 or 1.0
        return [x / norm for x in vector]

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class WordOverlapReranker:
    """Scores a passage by the share of question words it contains."""

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        words = set(re.findall(r"\w+", query.lower()))
        return [len(words & set(re.findall(r"\w+", p.lower()))) / len(words) for p in passages]


def run_alembic(*arguments: str, database: str) -> None:
    subprocess.run(  # noqa: S603
        [sys.executable, "-m", "alembic", *arguments],
        cwd=BACKEND,
        check=True,
        env={**os.environ, "RM_POSTGRES_DB": database},
    )
