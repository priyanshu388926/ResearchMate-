"""Splits sections into passages that keep their page range and section path."""

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from researchmate.domain.models import DomainModel, SectionKind
from researchmate.ingestion.document import Section

# Change this when the parser or the chunker gives different text for the same PDF.
ALGORITHM_VERSION = "2"
_LINE_HYPHENS = ("\ufffe", "\x02", "\u00ad")
_ABBREVIATION = re.compile(
    r"(?:\b(?:et al|e\.g|i\.e|cf|vs|figs?|eqs?|secs?|refs?|no|approx|resp|dr|prof|st|etc|tab"
    r"|vol|pp?)"
    r"|\b[A-Z])\.$",
    re.IGNORECASE,
)
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")

CountTokens = Callable[[Sequence[str]], list[int]]


class ChunkDraft(DomainModel):
    ordinal: int
    text: str
    page_start: int
    page_end: int
    section_path: tuple[str, ...]
    kind: SectionKind
    token_count: int


@dataclass(frozen=True)
class _Piece:
    text: str
    page_start: int
    page_end: int
    tokens: int


@dataclass(frozen=True)
class Chunker:
    """Packs whole sentences up to `size` tokens and repeats about `overlap` tokens.

    Chunks never cross a section, so a passage about results is not mixed with methods.
    """

    count_tokens: CountTokens
    tokenizer_id: str
    size: int = 320
    overlap: int = 48

    def __post_init__(self) -> None:
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be at least 0 and smaller than size")

    @property
    def fingerprint(self) -> str:
        settings = f"{ALGORITHM_VERSION}:{self.tokenizer_id}:{self.size}:{self.overlap}"
        return hashlib.sha256(settings.encode()).hexdigest()[:16]

    def split(self, sections: Sequence[Section]) -> list[ChunkDraft]:
        chunks: list[ChunkDraft] = []
        for section in sections:
            for group in self._pack(self._pieces(section)):
                chunks.append(
                    ChunkDraft(
                        ordinal=len(chunks),
                        text=" ".join(piece.text for piece in group),
                        page_start=group[0].page_start,
                        page_end=group[-1].page_end,
                        section_path=section.path,
                        kind=section.kind,
                        token_count=sum(piece.tokens for piece in group),
                    )
                )
        return chunks

    def _pieces(self, section: Section) -> list[_Piece]:
        text, starts = _join_lines(section)
        spans = [part for span in _sentences(text) for part in self._fit(text, span)]
        counts = self.count_tokens([text[a:b] for a, b in spans]) if spans else []

        def page_at(offset: int) -> int:
            return next(page for start, page in reversed(starts) if start <= offset)

        return [
            _Piece(text[a:b], page_at(a), page_at(b - 1), tokens)
            for (a, b), tokens in zip(spans, counts, strict=True)
        ]

    def _fit(self, text: str, span: tuple[int, int]) -> list[tuple[int, int]]:
        """Cut a sentence that is longer than a chunk, usually a table, between words."""
        start, end = span
        if end - start <= self.size or self.count_tokens([text[start:end]])[0] <= self.size:
            return [span]
        center = (start + end) // 2
        space = text.rfind(" ", start + 1, center)
        left_end, right_start = (space, space + 1) if space > start else (center, center)
        return [*self._fit(text, (start, left_end)), *self._fit(text, (right_start, end))]

    def _pack(self, pieces: Sequence[_Piece]) -> list[list[_Piece]]:
        groups: list[list[_Piece]] = []
        current: list[_Piece] = []
        fresh = 0
        for piece in pieces:
            if current and sum(p.tokens for p in current) + piece.tokens > self.size:
                groups.append(current)
                current, fresh = self._tail(current, room=self.size - piece.tokens), 0
            current.append(piece)
            fresh += 1
        if current and fresh:
            groups.append(current)
        return groups

    def _tail(self, group: Sequence[_Piece], room: int) -> list[_Piece]:
        budget = min(self.overlap, room)
        tail: list[_Piece] = []
        for piece in reversed(group):
            if piece.tokens > budget:
                break
            tail.insert(0, piece)
            budget -= piece.tokens
        return tail


def _join_lines(section: Section) -> tuple[str, list[tuple[int, int]]]:
    """Return the section text and, for each line, its start offset and page."""
    text = ""
    starts: list[tuple[int, int]] = []
    for line in section.lines:
        if (text and text[-1] in _LINE_HYPHENS) or (
            re.search(r"[a-z]-$", text) and line.text[:1].islower()
        ):
            text = text[:-1]
        elif text:
            text += " "
        starts.append((len(text), line.page))
        text += line.text
    return text.rstrip("".join(_LINE_HYPHENS)), starts


def _sentences(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        if _ABBREVIATION.search(text[start : match.start()]):
            continue
        spans.append((start, match.start() + len(match[0].rstrip())))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans
