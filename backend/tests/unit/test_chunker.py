import pytest

from researchmate.domain.models import SectionKind
from researchmate.ingestion.chunker import Chunker
from researchmate.ingestion.document import Line, Section


def words(texts: list[str]) -> list[int]:
    return [len(text.split()) for text in texts]


def chunker(size: int = 12, overlap: int = 4) -> Chunker:
    return Chunker(count_tokens=words, tokenizer_id="words", size=size, overlap=overlap)


def section(*lines: tuple[int, str], path: str = "1 Methods") -> Section:
    return Section(
        path=(path,), page=lines[0][0], lines=tuple(Line(page=p, text=t) for p, t in lines)
    )


def test_pages_follow_the_text_across_a_page_break() -> None:
    chunks = chunker(size=6, overlap=0).split(
        [section((3, "First sentence is here."), (3, "The second one spans"), (4, "two pages."))]
    )
    assert [(c.text, c.page_start, c.page_end) for c in chunks] == [
        ("First sentence is here.", 3, 3),
        ("The second one spans two pages.", 3, 4),
    ]


def test_no_chunk_exceeds_the_limit_and_no_word_is_lost() -> None:
    table = " ".join(f"v{i}" for i in range(50))
    text = f"Short one. {table}. Another short sentence follows it. End here."
    chunks = chunker().split([section((1, text))])
    assert max(c.token_count for c in chunks) <= 12
    assert set(text.split()) <= {word for c in chunks for word in c.text.split()}


def test_overlap_repeats_whole_sentences_without_a_redundant_last_chunk() -> None:
    text = "One two three four. Five six seven eight. Nine ten eleven twelve. A b c d."
    chunks = chunker().split([section((1, text))])
    assert [c.text for c in chunks] == [
        "One two three four. Five six seven eight. Nine ten eleven twelve.",
        "Nine ten eleven twelve. A b c d.",
    ]


def test_sections_are_never_mixed() -> None:
    references = Section(
        path=("References",),
        page=2,
        kind=SectionKind.REFERENCES,
        lines=(Line(page=2, text="[1] Someone."),),
    )
    chunks = chunker().split([section((1, "Body text.")), references])
    assert [(c.text, c.kind) for c in chunks] == [
        ("Body text.", SectionKind.BODY),
        ("[1] Someone.", SectionKind.REFERENCES),
    ]
    assert [c.ordinal for c in chunks] == [0, 1]


def test_abbreviations_do_not_end_sentences_and_hyphens_are_joined() -> None:
    lines = section(
        (1, "Results by Liu et al. The model in Fig. 2 uses e.g. SMOTE over-"),
        (1, "sampling. It works."),
    )
    [first, second] = chunker(size=15, overlap=0).split([lines])
    assert first.text.startswith("Results by Liu et al. The model in Fig. 2")
    assert first.text.endswith("oversampling.")
    assert second.text == "It works."


def test_fingerprint_changes_with_settings_and_bad_settings_fail() -> None:
    assert chunker().fingerprint == chunker().fingerprint
    assert len({chunker().fingerprint, chunker(13).fingerprint, chunker(12, 5).fingerprint}) == 3
    with pytest.raises(ValueError, match="overlap"):
        chunker(size=10, overlap=10)
