from pathlib import Path

import pytest

from researchmate.domain.models import SectionKind
from researchmate.ingestion.document import ParseError
from researchmate.ingestion.isolated import parse_isolated
from researchmate.ingestion.parser import _RawLine, _resolve_hyphens, parse_pdf
from support import make_pdf

BODY = [("body", f"Sentence {i} explains how anomalies are found in payments.") for i in range(8)]


def write(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "paper.pdf"
    path.write_bytes(data)
    return path


def test_extracts_title_sections_and_pages_without_running_footers(tmp_path: Path) -> None:
    def footer(number: int) -> tuple[str, str]:
        return ("footer", f"Journal of Risk, page {number}")

    path = write(
        tmp_path,
        make_pdf(
            [
                [
                    ("title", "A Study of Payment Fraud"),
                    ("body", "Ada Lovelace"),
                    ("heading", "Abstract"),
                    *BODY,
                    footer(1),
                ],
                [
                    ("heading", "I. METHODS"),
                    *BODY,
                    ("heading", "A. Data Sources"),
                    *BODY,
                    footer(2),
                ],
                [("heading", "II. RESULTS"), *BODY, footer(3)],
                [("heading", "REFERENCES"), *BODY, footer(4)],
            ]
        ),
    )
    document = parse_pdf(path, max_pages=10)
    assert document.title == "A Study of Payment Fraud"
    assert [(s.path, s.page) for s in document.sections if s.path] == [
        (("Abstract",), 1),
        (("I. METHODS",), 2),
        (("I. METHODS", "A. Data Sources"), 2),
        (("II. RESULTS",), 3),
        (("REFERENCES",), 4),
    ]
    assert document.sections[-1].kind is SectionKind.REFERENCES
    assert "Journal of Risk" not in document.model_dump_json()


def test_numbered_table_rows_are_not_headings(tmp_path: Path) -> None:
    rows = [("body", "1 Random Forest 0.93 0.81"), ("body", "2 Transactions were sampled daily.")]
    path = write(tmp_path, make_pdf([[("heading", "3 Results"), *rows, *BODY]]))
    assert [s.path for s in parse_pdf(path, max_pages=5).sections] == [("3 Results",)]


def test_embedded_filename_is_not_used_as_title(tmp_path: Path) -> None:
    path = write(tmp_path, make_pdf([BODY], title="paper_final_v3.docx"))
    assert parse_pdf(path, max_pages=5).title is None


async def test_errors_cross_the_process_boundary(tmp_path: Path) -> None:
    path = write(tmp_path, make_pdf([BODY, BODY]))
    with pytest.raises(ParseError) as error:
        await parse_isolated(path, max_pages=1, timeout_seconds=30)
    assert error.value.code == "too_many_pages"
    with pytest.raises(ParseError) as error:
        await parse_isolated(path, max_pages=5, timeout_seconds=0.001)
    assert error.value.code == "parse_timeout"
    parsed = await parse_isolated(path, max_pages=5, timeout_seconds=30)
    assert parsed.page_count == 2


def test_words_split_between_lines_are_put_back_together() -> None:
    def resolve(*texts: str) -> list[str]:
        lines = [_RawLine(page=1, text=t, size=10, bold=False, position=0) for t in texts]
        return [line.text for line in _resolve_hyphens(lines)]

    known = "heuristics were introduced; other heuristics are based on rules and based on data"
    assert resolve("we intro\x02duced it", known)[0] == "we introduced it"
    assert resolve("a heuristics\x02based system", known)[0] == "a heuristics-based system"
    assert resolve("rare over\x02fitting", known)[0] == "rare overfitting"
    assert resolve("pages 10\x0220", known)[0] == "pages 10-20"
    # The chunker joins a mark at the end of a line with the next line.
    assert resolve("it was intro\x02", known)[0] == "it was intro\x02"
