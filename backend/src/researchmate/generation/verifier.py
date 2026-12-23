"""Checks every citation, from the cheapest test to the most expensive.

1. The source number was one the model was given. IDs, titles and pages then come from the
   database, so a made-up reference cannot appear in an answer.
2. The quote appears in the passage.
3. Every number in the claim appears in the cited passages.
4. An entailment model agrees that the evidence supports the claim. It reads the quoted
   sentence alone and with its neighbours, because long evidence hides support from it and
   short evidence can lack the subject. If no passage is enough alone, the claim's passages
   are also judged together, because a comparison needs both.

The first three are exact. The last is a model's judgement and can be wrong.
"""

import re
import unicodedata
from collections.abc import Sequence

from researchmate.generation.answers import Citation, CitationCheck, Claim, ClaimKind
from researchmate.generation.entailment import SupportJudge, Verdict
from researchmate.generation.writer import DraftClaim, Source

_MIN_QUOTE_WORDS = 3
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(•])")
# How a claim may name a passage by the number that only the model knows.
_SOURCE_NUMBER = re.compile(r"\b(?:the\s+)?sources?\s+\[?(\d+)\]?", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*%?")
_NUMBER_WORDS = {
    **{"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"},
    **{"six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"},
}


def normalize(text: str) -> str:
    """Ignore differences that come from PDF extraction, not from wording."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[‐‑‒–—−-]\s*", "-", text)  # noqa: RUF001
    text = re.sub(r"[“”\"'‘’`<>\[\]]", "", text)  # noqa: RUF001
    return re.sub(r"\s+", " ", text).strip(" .,;:")


def quote_position(quote: str, passage: str) -> int | None:
    """Offset of the quote in the normalized passage, or None. "..." may skip words."""
    haystack = normalize(passage)
    parts = [normalize(part) for part in re.split(r"\.{3}|…|\[\.\.\.\]", quote)]
    parts = [part for part in parts if part]
    if sum(len(part.split()) for part in parts) < _MIN_QUOTE_WORDS:
        return None
    first: int | None = None
    position = 0
    for part in parts:
        found = haystack.find(part, position)
        if found < 0:
            return None
        first = found if first is None else first
        position = found + len(part)
    return first


def numbers_in(text: str) -> set[str]:
    found = {n.rstrip("%").replace(",", "") for n in _NUMBER.findall(text)}
    words = {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMBER_WORDS}
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in found | words}


def _digits_only(text: str) -> set[str]:
    """Numbers written as digits. Words such as "one" are too common to insist on."""
    found = {n.rstrip("%").replace(",", "") for n in _NUMBER.findall(text)}
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in found}


def _evidence(source: Source, quote: str) -> list[str]:
    """What the judge reads: the sentences that hold the quote, then with one more on each side."""
    sentences = _SENTENCE_END.split(" ".join(source.passage.chunk.text.split()))
    # The shortest run of sentences that contains the whole quote.
    start, end = next(
        (first, first + length)
        for length in range(1, len(sentences) + 1)
        for first in range(len(sentences) - length + 1)
        if quote_position(quote, " ".join(sentences[first : first + length])) is not None
    )
    title = source.paper.title or ""
    spans = [sentences[start:end], sentences[max(0, start - 1) : end + 1]]
    return list(dict.fromkeys(f"{title}. {' '.join(span)}" for span in spans))


def name_sources(text: str, sources: dict[int, Source]) -> str:
    """Replace "source 3" with the paper's title. Readers never see the numbers."""

    def title(match: re.Match[str]) -> str:
        source = sources.get(int(match[1]))
        return f"“{source.paper.title or source.paper.filename}”" if source else match[0]

    return _SOURCE_NUMBER.sub(title, text)


class CitationVerifier:
    def __init__(self, judge: SupportJudge, *, threshold: float) -> None:
        self._judge = judge
        self._threshold = threshold

    async def verify(self, drafts: Sequence[DraftClaim], sources: Sequence[Source]) -> list[Claim]:
        by_number = {source.number: source for source in sources}
        drafts = [
            draft.model_copy(update={"text": name_sources(draft.text.strip(), by_number)})
            for draft in drafts
        ]
        checked = [self._exact_checks(claim, by_number) for claim in drafts]
        alone = iter(
            await self._judge.judge(
                [
                    (text, claim.text)
                    for claim, results in zip(drafts, checked, strict=True)
                    for _, evidence in results
                    for text in evidence
                ]
            )
        )
        claims = []
        for claim, results in zip(drafts, checked, strict=True):
            verdicts = [self._combine([next(alone) for _ in evidence]) for _, evidence in results]
            # The longest evidence of each passage.
            texts = [evidence[-1] for _, evidence in results if evidence]
            if len(texts) > 1 and all(v is None or not self._supports(v) for v in verdicts):
                [together] = await self._judge.judge([("\n".join(texts), claim.text)])
                if self._supports(together):
                    verdicts = [verdict and together for verdict in verdicts]
            kind = ClaimKind(claim.kind)
            claims.append(
                Claim(
                    text=claim.text,
                    kind=kind,
                    citations=tuple(
                        citation if verdict is None else self._apply(citation, kind, verdict)
                        for (citation, _), verdict in zip(results, verdicts, strict=True)
                    ),
                )
            )
        return claims

    def _supports(self, verdict: Verdict) -> bool:
        return verdict.supports >= self._threshold

    @staticmethod
    def _combine(verdicts: Sequence[Verdict]) -> Verdict | None:
        """The strongest support. Without support, the strongest contradiction also counts."""
        if not verdicts:
            return None
        return Verdict(
            supports=max(verdict.supports for verdict in verdicts),
            contradicts=max(verdict.contradicts for verdict in verdicts),
        )

    def _apply(self, citation: Citation, kind: ClaimKind, verdict: Verdict) -> Citation:
        if self._supports(verdict):
            check = CitationCheck.VALID
        elif kind is ClaimKind.INTERPRETATION and verdict.contradicts < self._threshold:
            check = CitationCheck.RELATED
        else:
            check = CitationCheck.NOT_SUPPORTED
        return citation.model_copy(update={"check": check, "support": round(verdict.supports, 4)})

    def _exact_checks(
        self, claim: DraftClaim, sources: dict[int, Source]
    ) -> list[tuple[Citation, list[str]]]:
        """Return each citation, with evidence for the judge if it passed the exact checks."""
        cited = [sources[c.source] for c in claim.citations if c.source in sources]
        known = set[str]()
        for source in cited:
            known |= numbers_in(source.passage.chunk.text) | numbers_in(source.paper.title or "")
            known |= {str(source.paper.year)}
        numbers_known = _digits_only(claim.text) <= known

        results: list[tuple[Citation, list[str]]] = []
        for draft in claim.citations:
            maybe_source = sources.get(draft.source)
            if maybe_source is None:
                unknown = Citation(
                    chunk_id=None,
                    document_id=None,
                    title=None,
                    quote=draft.quote,
                    check=CitationCheck.UNKNOWN_SOURCE,
                )
                results.append((unknown, []))
                continue
            chunk, paper = maybe_source.passage.chunk, maybe_source.paper
            if quote_position(draft.quote, chunk.text) is None:
                check = CitationCheck.QUOTE_NOT_FOUND
            elif not numbers_known:
                check = CitationCheck.NUMBER_NOT_IN_SOURCE
            else:
                check = CitationCheck.VALID
            citation = Citation(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                title=paper.title or paper.filename,
                authors=tuple(paper.authors),
                year=paper.year,
                section_path=chunk.section_path,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                quote=draft.quote.strip(),
                check=check,
            )
            is_exact = check is CitationCheck.VALID
            evidence = _evidence(maybe_source, draft.quote) if is_exact else []
            results.append((citation, evidence))
        return results
