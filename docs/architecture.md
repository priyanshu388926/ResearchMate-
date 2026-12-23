# Architecture

ResearchMate AI answers research questions from a library of papers, shows the page behind each claim,
and measures how well it does so. This document describes the parts
and how they work together. [Decisions](decisions.md) explains why.

## System overview

```mermaid
flowchart LR
    UI[React frontend] --> API[FastAPI]
    API --> WF[LangGraph workflow]
    WF --> RET[Retrieval pipeline]
    WF --> LLM[LLM API or local model]
    RET --> R[(Redis: BM25, vectors, cache, queue)]
    RET --> N[(Neo4j: knowledge graph)]
    API --> P[(PostgreSQL: source of truth)]
    API -- job --> R
    R -- job --> W[Ingestion worker]
    W --> P
    W --> R
    W --> N
    W --> LLM
    E[Evaluation runner] --> RET
    E --> WF
```

| Store | Holds | If lost |
| --- | --- | --- |
| PostgreSQL | Users, documents, permissions, chunks, job status, experiment records | Restore from backup |
| Redis | Search index, vectors, job queues, answer cache, session memory | Rebuild the index; sessions are lost |
| Neo4j | Papers, methods, datasets, metrics, findings, limitations | Rebuild from chunks |

## How a paper is ingested

1. The API validates the PDF, stores it, creates the document and job rows, and queues the job.
2. The worker extracts text with page numbers and detects section headings.
3. The chunker splits within sections. Size and overlap are settings.
4. Chunks go to PostgreSQL first, then embeddings and text go to Redis.
5. Reading facts for the graph is a separate job, so a paper is searchable within seconds even when a local
   model needs minutes to read it.

Each step is recorded on the job. A step can be repeated safely because IDs are derived from content.

## How a question is answered

```mermaid
flowchart TD
    Q[Question] --> CA{Answered before, for this user?}
    CA -- yes --> O
    CA -- no --> RS[Resolve follow-up questions]
    RS --> S[BM25 + dense + graph, in parallel]
    S --> F[Weighted RRF] --> X[Cross-encoder reranking]
    X --> AS{Research agent: enough?}
    AS -- no --> S
    AS -- comparison --> AN[Analysis agent: facts per paper]
    AS -- yes --> W
    AN --> W[Write claims with quotes]
    W --> V[Review agent: check every citation]
    V -- some rejected, first time --> W
    V -- nothing left, one search so far --> S
    V -- done --> O[Answer, or insufficient evidence]
```

The direct workflow follows the same path without the research and analysis agents. Both have fixed limits
on searches and repairs, and save every step with its duration.

A citation is checked from cheapest to most expensive:

1. The source number is one the model was given. Title and page come from the database.
2. The quote is in the passage.
3. Every number in the claim is in the cited passages.
4. An entailment model agrees that the passage supports the claim.

Steps 1 to 3 are exact. Step 4 is a model judgement and can be wrong.

## Knowledge graph

Every relationship stores its passage, page, supporting quote, extractor and confidence. One whose quote is
not found in the passage is rejected. The graph finds passages; answers cite the passages and never the graph itself.

## Access control and caching

- Search filters by permission inside Redis and Neo4j. Permissions are checked again in PostgreSQL before
  any text reaches a model or the user.
- Cache keys include the user's access scope and the corpus version. Changing a document or a permission
  changes the version, so older entries can no longer match.
- Semantic cache entries are only compared within one access scope, and cited documents are checked again
  on every hit.

## Security

- Paper text is untrusted. It is passed to models as delimited data, and the tools the agents can call
  are read-only, so injected instructions cannot change anything. `make evaluate-answers` plants instructions
  in passages and counts how often answers follow them.
- Logs drop document text, questions, answers and credentials, and omit query strings and traceback
  variables. This works by field name, so developers must not put content in log messages.
- A hosted language model receives the passages it reads. With a local model, nothing leaves the computer.

## Evaluation

Experiments E1 to E5 use the same `Retriever` interface with different settings. Each run saves its
settings, code version, dataset version, model versions, hardware and per-question output. Tables and
charts are generated only from those files.

| | BM25 | Dense | RRF | Reranking | Graph |
| --- | --- | --- | --- | --- | --- |
| E1 | yes | | | | |
| E2 | | yes | | | |
| E3 | yes | yes | yes | | |
| E4 | yes | yes | yes | yes | |
| E5 | yes | yes | yes | yes | yes |

Three rules keep the comparison fair:

- Nothing was tuned on these questions: fusion weights are equal and other parameters keep common defaults.
- Differences are reported with confidence intervals, because a small question set is noisy.
- Labels are pooled from all retrievers, so passages found only by one method are still judged.

Answers are measured separately: supported claims, citation precision and recall, declined questions, tokens,
latency, cost, Ragas scores and planted instructions. The results are in
[the report](../evaluation/report.md).

## Folder structure

```text
researchmate-ai/
├── docker-compose.yml, Makefile
├── corpus/                  list of demonstration papers with checksums
├── docs/
├── evaluation/              questions, labels, raw results, report and charts
├── backend/
│   ├── migrations/          database schema history
│   ├── src/researchmate/
│   │   ├── domain/          types, IDs and interfaces; no infrastructure imports
│   │   ├── core/            configuration, logging, errors
│   │   ├── infra/           PostgreSQL and Redis adapters
│   │   ├── api/             HTTP routes and middleware
│   │   ├── security/        passwords and login tokens
│   │   ├── documents/       papers, sharing and permissions
│   │   ├── ingestion/       parsing, chunking, embedding, worker
│   │   ├── retrieval/       BM25, dense search, fusion, reranking
│   │   ├── generation/      language model clients, claims, citation checks
│   │   ├── graph/           fact extraction, Neo4j, graph retrieval
│   │   ├── research/        direct and agent workflows, cache, conversations
│   │   ├── reviews/         literature reviews
│   │   ├── workspace/       notes, reading progress, collections
│   │   ├── evaluation/      metrics, experiments, report
│   │   └── tools/           corpus loader, API description
│   └── tests/               unit and integration
└── frontend/
    ├── src/                 api (generated types), lib, components, pages
    └── e2e/                 browser and accessibility tests
```

## Dependencies

Exact versions are in `backend/uv.lock` and `frontend/package-lock.json`.

| Need | Choice | Version |
| --- | --- | --- |
| API and validation | FastAPI, Pydantic | 0.168, 2.14 |
| PostgreSQL access | SQLAlchemy (async), asyncpg, Alembic | 2.1, 0.32, 1.20 |
| Search, cache, queue | Redis 8, redis-py | 8.12, 8.2 |
| Graph | Neo4j Community, Python driver | 5.26, 6.4 |
| Models | PyTorch, Transformers, Sentence Transformers | 2.16, 5.27, 6.3 |
| Agents | LangGraph | 1.3 |
| Evaluation | Ragas, pandas, NumPy, Matplotlib; scikit-learn to check our NDCG | Ragas 0.4 |
| Logging | structlog | 26.1 |
| Frontend | React, Vite, Tailwind CSS, TanStack Query, pdf.js | 19, 8, 4, 5, 6 |

## Hardware trade-offs

The system is meant to run on one laptop.

- **Embeddings:** start with `BAAI/bge-small-en-v1.5` (384 dimensions). It is quick on a laptop.
  Larger BGE models are a settings change plus an index rebuild.
- **Reranker:** `BAAI/bge-reranker-base`, the slowest part of search on a CPU. `RM_RERANKER_MODEL` accepts
  another, such as the larger `bge-reranker-v2-m3`, which has not been measured here.
- **LLM:** one interface for a hosted API and for a local model through Ollama. A small local model costs
  nothing per query but is likely to be weaker at graph extraction and claim checking.
- **Ragas:** its metrics call the language model many times per answer, so they run as a separate step.

## Milestones

A phase is finished when its check passes, not when its code exists.

| Phase | Delivers | Finished when |
| --- | --- | --- |
| 1 | Architecture, services, schema, health checks | Tests pass against real databases |
| 2 | Upload, parsing, chunking, embedding, worker | Real papers ingest with correct pages, and a killed worker recovers |
| 3 | BM25 and dense search with permissions | A user can never retrieve another user's private paper |
| 4 | Weighted RRF and reranking | E1 to E4 run from settings on a first labelled set |
| 5 | Grounded answers and citation checks | Fabricated citations in the tests are all caught by checks 1 to 3 |
| 6 | Knowledge graph and graph retrieval | Every relationship traces to a quote, and E5 runs |
| 7 | LangGraph workflow | Limits, failures and routing are tested, and every step is traced |
| 8 | Full evaluation | Tables regenerate from raw results with one command |
| 9 | Frontend, end-to-end tests, deployment | A new machine can run the demo from the README |
