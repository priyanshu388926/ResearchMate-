"""Checks every citation, from the cheapest test to the most expensive.

1. The source number was one the model was given. IDs, titles and pages then come from the
   database, so a made-up reference cannot appear in an answer.
2. The quote appears in the passage.
3. Every number in the claim appears in the cited passages.
4. An entailment model agrees that the evidence supports the claim. If no passage does so
   alone, the claim's passages are also judged together, because a comparison needs both.

The first three are exact. The last is a model's judgement and can be wrong.
"""

import re
import unicodedata
from collections.abc import Sequence

from researchmate.generation.answers import Citation, CitationCheck, Claim, ClaimKind
from researchmate.generation.entailment import SupportJudge, Verdict
from researchmate.generation.writer import Draft, DraftClaim, Source

_MIN_QUOTE_WORDS = 3
_CONTEXT_CHARACTERS = 300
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


def _evidence(source: Source, position: int, quote: str) -> str:
    """The quote with its surroundings, which often name the subject the quote refers to."""
    passage = normalize(source.passage.chunk.text)
    start = max(0, position - _CONTEXT_CHARACTERS)
    end = position + len(normalize(quote)) + _CONTEXT_CHARACTERS
    title = source.paper.title or ""
    return f"{title}. {passage[start:end]}"


class CitationVerifier:
    def __init__(self, judge: SupportJudge, *, threshold: float) -> None:
        self._judge = judge
        self._threshold = threshold

    async def verify(self, draft: Draft, sources: Sequence[Source]) -> list[Claim]:
        by_number = {source.number: source for source in sources}
        checked = [self._exact_checks(claim, by_number) for claim in draft.claims]
        alone = iter(
            await self._judge.judge(
                [
                    (evidence, claim.text)
                    for claim, results in zip(draft.claims, checked, strict=True)
                    for _, evidence in results
                    if evidence is not None
                ]
            )
        )
        claims = []
        for claim, results in zip(draft.claims, checked, strict=True):
            evidence = [text for _, text in results if text is not None]
            verdicts = [next(alone) for _ in evidence]
            if len(evidence) > 1 and max(v.supports for v in verdicts) < self._threshold:
                [together] = await self._judge.judge([("\n".join(evidence), claim.text)])
                if together.supports >= self._threshold:
                    verdicts = [together] * len(evidence)
            judged = iter(verdicts)
            kind = ClaimKind(claim.kind)
            claims.append(
                Claim(
                    text=claim.text.strip(),
                    kind=kind,
                    citations=tuple(
                        citation if text is None else self._apply(citation, kind, next(judged))
                        for citation, text in results
                    ),
                )
            )
        return claims

    def _apply(self, citation: Citation, kind: ClaimKind, verdict: Verdict) -> Citation:
        if verdict.supports >= self._threshold:
            check = CitationCheck.VALID
        elif kind is ClaimKind.INTERPRETATION and verdict.contradicts < self._threshold:
            check = CitationCheck.RELATED
        else:
            check = CitationCheck.NOT_SUPPORTED
        return citation.model_copy(update={"check": check, "support": round(verdict.supports, 4)})

    def _exact_checks(
        self, claim: DraftClaim, sources: dict[int, Source]
    ) -> list[tuple[Citation, str | None]]:
        """Return each citation, with evidence for the judge if it passed the exact checks."""
        cited = [sources[c.source] for c in claim.citations if c.source in sources]
        known = set[str]()
        for source in cited:
            known |= numbers_in(source.passage.chunk.text) | numbers_in(source.paper.title or "")
            known |= {str(source.paper.year)}
        numbers_known = _digits_only(claim.text) <= known

        results: list[tuple[Citation, str | None]] = []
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
                results.append((unknown, None))
                continue
            chunk, paper = maybe_source.passage.chunk, maybe_source.paper
            position = quote_position(draft.quote, chunk.text)
            if position is None:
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
            evidence = (
                _evidence(maybe_source, position, draft.quote)
                if check is CitationCheck.VALID and position is not None
                else None
            )
            results.append((citation, evidence))
        return results
