from uuid import uuid4

import pytest

from researchmate.domain.models import Chunk, SectionKind
from researchmate.generation.entailment import Verdict
from researchmate.graph.extraction import citation_facts, passages_to_read, vocabulary_facts
from researchmate.graph.models import Relation
from researchmate.graph.retriever import wanted_relations
from researchmate.graph.vocabulary import find_entities
from support import YES, FixedJudge

DOCUMENT = uuid4()


def chunk(text: str, section: str = "3 Methods", kind: SectionKind = SectionKind.BODY) -> Chunk:
    return Chunk(
        id=uuid4(),
        document_id=DOCUMENT,
        ordinal=0,
        text=text,
        page_start=1,
        page_end=1,
        section_path=(section,),
        kind=kind,
    )


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("We compare RF, random forests and XGBoost.", ["Random Forest", "XGBoost"]),
        ("An extreme gradient boosting (XGB) model", ["XGBoost", "XGBoost"]),
        ("The CARE-GNN and GNN models", ["CARE-GNN", "Graph Neural Networks"]),
        ("Elliptic++ extends the Elliptic dataset", ["Elliptic++", "Elliptic"]),
        ("Results in AUC-ROC and AUC-PR", ["ROC AUC", "PR AUC"]),
        ("SMOTEENN and customer recalls", []),
        ("They gat married and drank gin", []),
    ],
)
def test_vocabulary_merges_aliases_and_ignores_lookalikes(text: str, names: list[str]) -> None:
    assert [match.name for match in find_entities(text)] == names


async def test_a_mention_is_not_a_use() -> None:
    chunks = [
        chunk("Many authors have used XGBoost for this task.", section="2 Related Work"),
        chunk("We train a random forest on all transactions."),
        chunk("Unlike CatBoost, our method needs no tuning."),
    ]
    no = Verdict(supports=0.1, contradicts=0.6)
    facts = await vocabulary_facts(chunks, FixedJudge(YES, no), threshold=0.5)
    [fact] = facts
    assert (fact.name, fact.chunk_id) == ("Random Forest", chunks[1].id)
    assert fact.quote == chunks[1].text


def test_citations_are_found_across_line_breaks_and_chunks() -> None:
    cited, other, short = uuid4(), uuid4(), uuid4()
    titles = {
        cited: "Enhancing Fraud Detectors against Camouflaged Fraudsters",
        other: "A Completely Different Paper about Credit Scoring",
        short: "Fraud Detection",
    }
    references = [
        chunk("[1] Y. Dou. Enhancing fraud detec- tors against", kind=SectionKind.REFERENCES),
        chunk("Camouflaged Fraudsters. CIKM 2020.", kind=SectionKind.REFERENCES),
        chunk("A Completely Different Paper about Credit Scoring"),
    ]
    [fact] = citation_facts(references, titles)
    assert (fact.key, fact.chunk_id) == (str(cited), references[0].id)
    assert citation_facts([], titles) == []


def test_reading_covers_the_parts_that_state_results_and_limits() -> None:
    chunks = [
        chunk("Opening text.", section="Title").model_copy(update={"ordinal": 0}),
        chunk("Lots of history.", section="1 Introduction").model_copy(update={"ordinal": 1}),
        chunk("No numbers here.", section="5 Results").model_copy(update={"ordinal": 2}),
        chunk("Recall 0.81, 0.82", section="5 Results").model_copy(update={"ordinal": 3}),
        chunk("Recall 0.83, 0.84", section="5 Results").model_copy(update={"ordinal": 4}),
        chunk("We leave speed to future work.", section="6 End").model_copy(update={"ordinal": 5}),
    ]
    assert [c.ordinal for c in passages_to_read(chunks)] == [0, 3, 4, 5]


def test_questions_are_mapped_to_the_kind_of_fact_they_want() -> None:
    assert wanted_relations("Which datasets do GNN papers use?") == [Relation.EVALUATES_ON_DATASET]
    assert wanted_relations("What are the limitations?") == [Relation.IDENTIFIES_LIMITATION]
    assert wanted_relations("Who are you?") == []
