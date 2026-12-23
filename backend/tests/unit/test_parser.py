from pathlib import Path

import pytest

from researchmate.domain.models import SectionKind
from researchmate.ingestion.document import ParseError
from researchmate.ingestion.isolated import parse_isolated
from researchmate.ingestion.parser import parse_pdf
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
