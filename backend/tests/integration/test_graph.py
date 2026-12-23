from typing import Any
from uuid import UUID

import httpx
import pytest

from researchmate.bootstrap import Services
from researchmate.graph.models import EntityKind
from researchmate.ingestion.worker import Worker
from support import FILLER, SignUp, drain, make_pdf, paper, upload

pytestmark = pytest.mark.integration


def study(title: str, model: str, dataset: str, cites: str = "") -> bytes:
    return make_pdf(
        [
            [
                ("title", title),
                ("heading", "1 Methods"),
                ("body", f"We train {model} to find unusual payments in this study."),
                *FILLER,
            ],
            [
                ("heading", "2 Experiments"),
                ("body", f"All tests were run on the {dataset} for this study."),
                *FILLER,
            ],
            [("heading", "References"), ("body", f"[1] A. Author. {cites} 2019."), *FILLER],
        ]
    )


async def add(
    client: httpx.AsyncClient, worker: Worker, enricher: Worker, *files: bytes
) -> list[str]:
    results = await upload(client, *files)
    await drain(worker)
    await drain(enricher)
    return [str(result["document"]["id"]) for result in results]


async def graph(client: httpx.AsyncClient, **params: Any) -> dict[str, Any]:
    response = await client.get("/graph", params=params)
    assert response.status_code == 200, response.text
    view: dict[str, Any] = response.json()
    return view


async def search(client: httpx.AsyncClient, query: str) -> list[dict[str, Any]]:
    config = {"bm25_weight": 0, "dense_weight": 0, "graph_weight": 1, "rerank": False}
    response = await client.post("/search", json={"query": query, "config": config})
    assert response.status_code == 200, response.text
    passages: list[dict[str, Any]] = response.json()["passages"]
    return passages


async def test_facts_keep_their_evidence_and_invented_ones_are_dropped(
    sign_up: SignUp, worker: Worker, enricher: Worker
) -> None:
    client = await sign_up("alice")
    [document_id] = await add(client, worker, enricher, paper("oystercatcher"))
    # The paper is ready before enrichment, and enrichment is not shown as its job.
    view = (await client.get(f"/documents/{document_id}")).json()
    assert (view["status"], view["job"]["stage"]) == ("ready", "indexing")

    [result] = (await client.get("/graph/facts", params={"document_ids": document_id})).json()
    by_kind = {fact["kind"]: fact for fact in result["facts"]}
    assert "limitation" not in by_kind  # its quote is not in the paper
    finding = by_kind["finding"]
    assert (finding["extractor"], finding["page_start"]) == ("language_model", 2)
    assert by_kind["metric"]["name"] == "Recall"
    assert by_kind["metric"]["extractor"] == "vocabulary"


async def test_graph_search_follows_a_method_to_the_datasets_of_its_papers(
    sign_up: SignUp, worker: Worker, enricher: Worker
) -> None:
    client = await sign_up("alice")
    boosted, forest = await add(
        client,
        worker,
        enricher,
        study("Payment Risk with Boosted Trees", "XGBoost", "PaySim data"),
        study("Payment Risk with Random Forests", "a random forest", "Lending Club data"),
    )
    hits = await search(client, "Which datasets do XGBoost papers use?")
    assert {hit["document_id"] for hit in hits} == {boosted}
    assert any("PaySim" in hit["text"] for hit in hits)
    assert hits[0]["found_by"] == {"graph": 1}
    everything = await search(client, "Which datasets are used?")
    assert {hit["document_id"] for hit in everything} == {boosted, forest}
    assert await search(client, "Who wrote this?") == []


async def test_citations_link_papers_in_either_upload_order(
    sign_up: SignUp, worker: Worker, enricher: Worker
) -> None:
    client = await sign_up("alice")
    title = "Unusual Payments and How to Find Them Quickly"
    [citing] = await add(
        client, worker, enricher, study("A Later Study of Payments", "XGBoost", "PaySim", title)
    )
    [cited] = await add(client, worker, enricher, study(title, "XGBoost", "PaySim"))
    view = await graph(client, kinds=["paper", "model"], min_papers=2)
    edges = {(e["source"], e["target"], e["relation"]) for e in view["edges"]}
    assert (citing, cited, "PAPER_CITES_PAPER") in edges
    assert (cited, "model:xgboost", "PAPER_USES_MODEL") in edges


async def test_the_graph_shows_only_readable_papers(
    sign_up: SignUp, worker: Worker, enricher: Worker, services: Services
) -> None:
    alice, bob = await sign_up("alice"), await sign_up("bob")
    title = "Confidential Methods for Unusual Payments"
    [secret] = await add(alice, worker, enricher, study(title, "CatBoost", "BankSim"))
    [own] = await add(
        bob, worker, enricher, study("My Own Payment Study", "CatBoost", "PaySim", title)
    )
    assert "Confidential" not in str(await graph(bob))
    assert "BankSim" not in str(await graph(bob))
    [facts] = (await bob.get("/graph/facts", params={"document_ids": own})).json()
    assert "Confidential" not in str(facts)
    assert (await bob.get("/graph/facts", params={"document_ids": secret})).status_code == 404
    hits = await search(bob, "Which datasets do CatBoost papers use?")
    assert {hit["document_id"] for hit in hits} == {own}

    await alice.delete(f"/documents/{secret}")
    everyone = [UUID(secret), UUID(own)]
    view = await services.graph.view(everyone, [EntityKind.DATASET], min_papers=1)
    assert "BankSim" not in str(view)


async def test_the_graph_can_be_rebuilt(
    sign_up: SignUp, worker: Worker, enricher: Worker, services: Services
) -> None:
    client = await sign_up("alice")
    await add(client, worker, enricher, study("Payments Seen from Above", "LightGBM", "PaySim"))
    before = await graph(client)
    await services.resources.neo4j.execute_query(
        "MATCH (e:Entity {space: $space}) DETACH DELETE e", space=services.settings.redis_prefix
    )
    assert (await graph(client))["nodes"] == []
    await services.graph.rebuild()
    after = await graph(client)
    assert {n["id"] for n in after["nodes"]} == {n["id"] for n in before["nodes"]}
