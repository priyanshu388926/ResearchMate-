"""Extracts text, pages, headings and basic metadata from a PDF with PDFium.

PDFium returns text in the order the PDF draws it. For papers made with LaTeX or Word that
order follows the columns, so no layout model is needed. Scanned papers have no text layer
and are rejected with a clear code, because this parser does no OCR.
"""

import ctypes
import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw

from researchmate.domain.models import SectionKind
from researchmate.ingestion.document import Line, ParsedDocument, ParseError, Section

MIN_CHARACTERS_PER_PAGE = 100
_LINE_HYPHENS = ("\ufffe", "\x02", "\u00ad")
_KNOWN_HEADINGS = frozenset(
    """
    abstract | introduction | background | related work | related works | literature review
    | methodology | method | methods | materials and methods | proposed method | data | dataset
    | datasets | experiments | experimental setup | experimental results | results
    | results and discussion | discussion | evaluation | limitations | conclusion | conclusions
    | conclusion and future work | future work | references | bibliography | appendix
    | acknowledgements | acknowledgments | acknowledgment | keywords | index terms
    """.replace("\n    ", " ")
    .strip()
    .split(" | ")
)
_NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3}|[IVX]{1,5}|[A-H])[.)]?\s+(\S.*)$")
_ARXIV = re.compile(r"arXiv:(\d{4}\.\d{4,5})(v\d+)?\s*\[[^\]]+\]\s*\d{1,2}\s+\w{3}\s+(\d{4})")
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+[^\s\"<>.,;)\]]")


@dataclass(frozen=True)
class _RawLine:
    page: int
    text: str
    size: float
    bold: bool
    position: int
    """Index on the page, counted from the end when negative."""


def _is_bold(page: pdfium.PdfTextPage, index: int) -> bool:
    if pdfium_raw.FPDFText_GetFontWeight(page, index) >= 600:
        return True
    buffer = ctypes.create_string_buffer(256)
    pdfium_raw.FPDFText_GetFontInfo(page, index, buffer, 256, ctypes.c_int())
    name = buffer.value.decode("utf-8", "replace").lower()
    # Computer Modern, the LaTeX default, calls its bold fonts CMBX and CMSSBX.
    return any(mark in name for mark in ("bold", "cmbx", "cmssbx", "-medi", "black", "demi"))


def _clean(text: str) -> str:
    # NFKC turns ligatures and full-width forms into the letters people search for.
    normalized = unicodedata.normalize("NFKC", text)
    kept = "".join(
        c if c in _LINE_HYPHENS or unicodedata.category(c)[0] != "C" else " " for c in normalized
    )
    return re.sub(r"\s+", " ", kept).strip()


def _page_lines(page: pdfium.PdfPage, number: int) -> Iterator[_RawLine]:
    text_page = page.get_textpage()
    count = text_page.count_chars()
    codes = [pdfium_raw.FPDFText_GetUnicode(text_page, i) for i in range(count)]
    lines: list[tuple[str, float, bool]] = []
    start = 0
    for end in range(count + 1):
        if end < count and codes[end] not in (10, 13):
            continue
        visible = [i for i in range(start, end) if codes[i] > 32]
        if visible:
            box = pdfium_raw.FS_RECTF()
            sizes = []
            for i in visible[:: max(1, len(visible) // 5)]:
                if pdfium_raw.FPDFText_GetLooseCharBox(text_page, i, box):
                    sizes.append(abs(box.top - box.bottom))
            text = _clean(
                "".join(chr(c) for c in codes[start:end] if c not in range(0xD800, 0xE000))
            )
            if text:
                probes = (visible[0], visible[len(visible) // 2], visible[-1])
                bold = all(_is_bold(text_page, i) for i in probes)
                lines.append((text, statistics.median(sizes) if sizes else 0.0, bold))
        start = end + 1
    for index, (text, size, bold) in enumerate(lines):
        position = index if index < len(lines) / 2 else index - len(lines)
        yield _RawLine(number, text, size, bold, position)


def _resolve_hyphens(lines: Sequence[_RawLine]) -> list[_RawLine]:
    """Replace the marks PDFium leaves where a word was split between two printed lines.

    The mark does not say whether the word has a hyphen of its own. The rest of the paper
    usually does: "introduced" appears elsewhere, and so do "graph" and "based".
    """
    words = Counter(word for line in lines for word in re.findall(r"[a-z]+", line.text.lower()))

    def resolve(match: re.Match[str]) -> str:
        left, right = match[1], match[2]
        joined = words[(left + right).lower()] > 0
        separate = len(right) > 3 and words[left.lower()] > 1 and words[right.lower()] > 1
        return f"{left}-{right}" if separate and not joined else left + right

    marks = "".join(_LINE_HYPHENS)
    split_word = re.compile(rf"([A-Za-z]+)[{marks}]\s*([A-Za-z]+)")
    stray = re.compile(rf"[{marks}](?=.)")
    return [
        replace(line, text=stray.sub("-", split_word.sub(resolve, line.text))) for line in lines
    ]


def _shape(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower())


def _without_running_text(lines: Sequence[_RawLine], page_count: int) -> list[_RawLine]:
    """Drop page numbers and headers or footers that repeat across pages."""

    def at_edge(line: _RawLine) -> bool:
        return -3 <= line.position <= 2

    seen: Counter[str] = Counter()
    for _, shape in {(line.page, _shape(line.text)) for line in lines if at_edge(line)}:
        seen[shape] += 1
    threshold = max(3, page_count * 0.3)
    return [
        line
        for line in lines
        if not _ARXIV.search(line.text)
        and not (at_edge(line) and (seen[_shape(line.text)] >= threshold or line.text.isdigit()))
    ]


def _heading(line: _RawLine, body_size: float, path: tuple[str, ...]) -> tuple[int, str] | None:
    """Return (depth, title) if the line looks like a section heading below `path`."""
    text = line.text.rstrip(".: ")
    if re.fullmatch(r"(\w )+\w", text):  # Letterspaced: "A B S T R A C T"
        text = text.replace(" ", "")
    if not 3 <= len(text) <= 90 or len(text.split()) > 14:
        return None
    emphasized = line.bold or line.size > body_size * 1.08
    match = _NUMBERED.match(text)
    if not match:
        known = text.lower() in _KNOWN_HEADINGS and (emphasized or text[0].isupper())
        return (1, text) if known else None

    label, title = match.groups()
    letters = sum(c.isalpha() for c in title)
    reads_as_title = (
        title[0].isupper()
        and letters >= max(3, 0.75 * len(title.replace(" ", "")))
        and not line.text.endswith((",", ";", "-"))
    )
    if not (reads_as_title and (emphasized or title.isupper() or title.lower() in _KNOWN_HEADINGS)):
        return None
    if label.isalpha() and label in "ABCDEFGH":
        # Before any section, "A. Author" is a name. Under "II." it is a subsection.
        if not path:
            return None
        return (2 if re.match(r"[IVX]+[.)]? ", path[0]) else 1), text
    return label.count(".") + 1, text


def _title(first_page: Sequence[_RawLine], metadata_title: str) -> str | None:
    """The largest text near the top of page one, or the embedded title as a fallback."""
    top = [line for line in first_page[:25] if len(line.text) > 3 and not _ARXIV.search(line.text)]
    if top:
        largest = max(line.size for line in top)
        body = statistics.median(line.size for line in first_page)
        start = next(i for i, line in enumerate(top) if line.size >= largest * 0.97)
        run = []
        for line in top[start : start + 5]:
            if line.size < largest * 0.97:
                break
            run.append(line.text)
        title = " ".join(run)
        if largest > body * 1.15 and 10 <= len(title) <= 300:
            return title
    cleaned = _clean(metadata_title)
    # Word processors fill this with file names, which are worse than no title.
    if len(cleaned) >= 10 and " " in cleaned and not cleaned.lower().startswith("microsoft word"):
        return cleaned
    return None


def _authors(metadata_author: str) -> tuple[str, ...]:
    names = [_clean(n) for n in re.split(r"[;,]| and ", metadata_author)]
    return tuple(n for n in names if " " in n and len(n) < 80)


def parse_pdf(path: Path, *, max_pages: int) -> ParsedDocument:
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        encrypted = "password" in str(error).lower()
        raise ParseError("pdf_encrypted" if encrypted else "pdf_unreadable") from error
    with document:
        page_count = len(document)
        if page_count == 0:
            raise ParseError("pdf_unreadable")
        if page_count > max_pages:
            raise ParseError("too_many_pages")
        lines = _resolve_hyphens(
            [line for i in range(page_count) for line in _page_lines(document[i], i + 1)]
        )
        metadata = document.get_metadata_dict()

    if sum(len(line.text) for line in lines) < MIN_CHARACTERS_PER_PAGE * page_count:
        raise ParseError("no_text_layer")

    first_page = [line for line in lines if line.page == 1]
    first_text = " ".join(line.text for line in first_page)
    stamp = _ARXIV.search(first_text)
    doi = _DOI.search(first_text)
    weights: Counter[float] = Counter()
    for line in lines:
        weights[round(line.size, 1)] += len(line.text)
    body_size = weights.most_common(1)[0][0]

    return ParsedDocument(
        page_count=page_count,
        title=_title(first_page, metadata.get("Title", "")),
        authors=_authors(metadata.get("Author", "")),
        year=int(stamp[3]) if stamp else None,
        arxiv_id=stamp[1] if stamp else None,
        doi=doi[0] if doi else None,
        sections=_sections(_without_running_text(lines, page_count), body_size),
    )


def _sections(lines: Sequence[_RawLine], body_size: float) -> tuple[Section, ...]:
    sections: list[Section] = []
    path: tuple[str, ...] = ()
    kind = SectionKind.BODY
    page = 1
    current: list[Line] = []
    seen: set[str] = set()

    def close() -> None:
        # A heading directly followed by a subheading still belongs in the outline.
        if current or path:
            sections.append(Section(path=path, page=page, kind=kind, lines=tuple(current)))

    for line in lines:
        heading = _heading(line, body_size, path)
        # A repeated unnumbered name, such as "Data", is a figure label.
        if heading is None or heading[1] in seen:
            current.append(Line(page=line.page, text=line.text))
            continue
        close()
        depth, title = heading
        seen.add(title)
        path = (*path[: depth - 1], title)
        page = line.page
        current = []
        name = re.sub(r"^\S+\s+", "", title) if _NUMBERED.match(title) else title
        if name.lower() in ("references", "bibliography"):
            kind = SectionKind.REFERENCES
        elif depth == 1:
            kind = SectionKind.BODY
    close()
    return tuple(sections)
