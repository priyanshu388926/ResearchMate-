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
from pydantic import BaseModel
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from researchmate.generation.entailment import Verdict
from researchmate.generation.llm import Usage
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
    """Run until the queue is empty."""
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


YES = Verdict(supports=0.95, contradicts=0.01)


class FixedJudge:
    """Returns the given verdicts in order and then repeats the last one."""

    def __init__(self, *verdicts: Verdict) -> None:
        self._verdicts = list(verdicts)

    async def judge(self, pairs: Sequence[tuple[str, str]]) -> list[Verdict]:
        return [
            self._verdicts.pop(0) if len(self._verdicts) > 1 else self._verdicts[0] for _ in pairs
        ]


_FINISH: dict[str, Any] = {"tool": "finish", "query": "", "sources": [1]}


class ScriptedModel:
    """A language model that quotes the first source, or replies as a test tells it to."""

    model_id = "test/scripted"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        # Replies to use before falling back to quoting. An exception is raised.
        self.replies: list[dict[str, Any] | Exception] = []
        # What the research agent does. After these, it finishes.
        self.tool_calls: list[dict[str, Any] | Exception] = []
        # One real quote and one invented one, both from the paper made by `paper()`.
        self.reading: dict[str, Any] = {
            "approach": {
                "text": "The paper detects card fraud with forests.",
                "source": 1,
                "quote": "Detecting Card Fraud with Forests",
            },
            "findings": [
                {
                    "text": "The forest reached a recall of 0.81.",
                    "source": 2,
                    "quote": "The forest reached a recall of 0.81",
                }
            ],
            "limitations": [
                {"text": "It is slow.", "source": 1, "quote": "our method is rather slow"}
            ],
            "results": [],
        }

    async def complete[T: BaseModel](
        self, *, system: str, user: str, schema: type[T], max_tokens: int
    ) -> tuple[T, Usage]:
        self.calls.append((schema.__name__, user))
        usage = Usage(input_tokens=len(user.split()), output_tokens=10, calls=1, milliseconds=1)
        if schema.__name__ == "Rewritten":
            question = user.rsplit("Last question: ", 1)[1]
            return schema.model_validate({"question": f"{question} (card fraud)"}), usage
        if schema.__name__ == "ToolCall":
            call = self.tool_calls.pop(0) if self.tool_calls else _FINISH
            if isinstance(call, Exception):
                raise call
            return schema.model_validate(call), usage
        if schema.__name__ == "Outline":
            sections = [
                {"heading": "How common fraud is", "question": "How rare is card fraud?"},
                {"heading": "Detection quality", "question": "What recall does the forest reach?"},
            ]
            return schema.model_validate({"sections": sections}), usage
        if schema.__name__ == "PaperReading":
            return schema.model_validate(self.reading), usage
        reply: dict[str, Any] | Exception = (
            self.replies.pop(0) if self.replies else self._quote(user)
        )
        if isinstance(reply, Exception):
            raise reply
        return schema.model_validate(reply), usage

    @staticmethod
    def _quote(prompt: str) -> dict[str, Any]:
        found = re.search(r'<source number="1"[^>]*>\n(.*?)\n</source>', prompt, re.DOTALL)
        assert found
        sentence = found.group(1).split(". ")[0].rstrip(".")
        citation = {"source": 1, "quote": sentence}
        claim = {"text": f"{sentence}.", "kind": "source", "citations": [citation]}
        return {"answerable": True, "claims": [claim]}
