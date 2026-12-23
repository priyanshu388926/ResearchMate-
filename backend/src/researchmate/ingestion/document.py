"""The parsed form of a paper: lines with pages, grouped into sections."""

from pydantic import Field

from researchmate.domain.models import DomainModel, SectionKind


class Line(DomainModel):
    page: int = Field(ge=1)
    text: str


class Section(DomainModel):
    path: tuple[str, ...]
    page: int = Field(ge=1)
    kind: SectionKind = SectionKind.BODY
    lines: tuple[Line, ...]


class ParsedDocument(DomainModel):
    page_count: int = Field(ge=1)
    title: str | None = None
    authors: tuple[str, ...] = ()
    year: int | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    sections: tuple[Section, ...]


class ParseError(Exception):
    """The file cannot be processed. `code` is stored on the job and shown to the user."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
