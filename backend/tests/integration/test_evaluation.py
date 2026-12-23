import json
from pathlib import Path
from typing import Any

import pytest

from researchmate.core.config import Settings
from researchmate.evaluation.runs import save_run
from researchmate.ingestion.worker import Worker
from support import SignUp, drain, paper, upload

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def settings(settings: Settings, tmp_path_factory: pytest.TempPathFactory) -> Settings:
    folder: Path = tmp_path_factory.mktemp("evaluation")
    return settings.model_copy(
        update={
            "evaluation_dir": folder,
            "evaluation_reviewers": frozenset({"reviewer@example.com"}),
        }
    )


def write_questions(settings: Settings, passage: dict[str, Any]) -> None:
    judgement = {
        "chunk_id": passage["chunk_id"],
        "document_id": passage["document_id"],
        "page": 1,
        "grade": 1,
    }
    questions = [
        {"id": "q1", "type": "fact", "question": "Rare?", "judgements": [judgement]},
        {"id": "q2", "type": "unanswerable", "question": "Weather?"},
    ]
    (settings.evaluation_dir / "questions.json").write_text(json.dumps(questions))


async def test_report_without_any_experiments(sign_up: SignUp) -> None:
    report = (await (await sign_up("alice")).get("/evaluation")).json()
    assert (report["questions"], report["retrieval"]) == (0, None)


async def test_only_reviewers_confirm_labels_and_metrics_follow_them(
    sign_up: SignUp, worker: Worker, settings: Settings
) -> None:
    alice, reviewer = await sign_up("alice"), await sign_up("someone")
    await upload(alice, paper())
    await drain(worker)
    found = await alice.post("/search", json={"query": "fraud", "top_k": 1})
    [passage] = found.json()["passages"]
    write_questions(settings, passage)
    row = {"system": "bm25", "question": "q1", "ranked": [passage["chunk_id"]]}
    save_run("retrieval", {}, [row | {"timings_ms": [{"total": 5.0}]}], settings.evaluation_dir)

    report = (await alice.get("/evaluation")).json()
    assert (report["labels"], report["reviewed"], report["may_review"]) == (1, 0, False)
    assert report["retrieval"]["results"][0]["metrics"]["recall@5"]["mean"] == 1
    question = (await alice.get("/evaluation/questions/q1")).json()
    assert question["passages"][0]["text"] == passage["text"]

    review = {"reference_answer": "No.", "grades": {passage["chunk_id"]: 0}}
    assert (await alice.put("/evaluation/questions/q1", json=review)).status_code == 403
    account = {"email": "reviewer@example.com", "password": "correct horse battery"}
    await reviewer.post("/auth/register", json=account | {"display_name": "Rae"})
    # The reviewer cannot read Alice's paper, so its text and title stay hidden.
    question = (await reviewer.get("/evaluation/questions/q1")).json()
    assert (question["passages"], question["hidden"]) == ([], 1)
    changed = (await reviewer.put("/evaluation/questions/q1", json=review)).json()
    assert changed["reviewed_by"] == "Rae"

    report = (await alice.get("/evaluation")).json()
    assert (report["reviewed"], report["may_review"]) == (1, False)
    assert report["retrieval"]["results"][0]["metrics"]["recall@5"]["mean"] == 0
    assert (await alice.get("/evaluation/questions/q9")).status_code == 404
