# Architecture

ResearchMate AI answers research questions from a library of papers, shows the page behind each claim,
and measures how well it does so. This document covers the whole planned system. Only Phase 1 is built.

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
    E[Evaluation runner] --> RET
    E --> WF
```

| Store | Holds | If lost |
| --- | --- | --- |
| PostgreSQL | Users, documents, permissions, chunks, job status, experiment records | Restore from backup |
| Redis | Search index, vectors, job queue, caches, session memory | Rebuild the index; sessions are lost |
| Neo4j | Papers, methods, datasets, metrics, findings, limitations | Rebuild from chunks |

## How a paper is ingested

1. The API validates the PDF, stores it, creates the document and job rows, and queues the job.
2. The worker extracts text with page numbers and detects section headings.
3. The chunker splits within sections. Size and overlap are settings.
4. Chunks go to PostgreSQL first, then embeddings and text go to Redis.
5. Graph extraction runs last, so a paper becomes searchable before its graph is ready.

Each step is recorded on the job. A step can be repeated safely because IDs are derived from content.

## How a question is answered

```mermaid
flowchart TD
    Q[Question and user] --> PL{Simple or multi-step?}
    PL -- simple --> S
    PL -- multi-step --> D[Split into sub-questions] --> S
    S[BM25 + dense + graph, in parallel] --> F[Weighted RRF, duplicates removed]
    F --> X[Cross-encoder reranking]
    X --> G{Enough evidence?}
    G -- no, tries left --> RW[Rewrite query] --> S
    G -- no, limit reached --> I[Insufficient-evidence reply]
    G -- yes --> A[Analysis: structured claims with chunk IDs]
    A --> V[Review: verify each claim]
    V -- unsupported claims --> RP[Remove or repair once] --> V
    V -- supported --> O[Answer with citations]
```

**Retrieval agent.** Fusion, deduplication and reranking are plain functions. The model only chooses
tools and rewrites queries.

**Analysis agent.** Returns structured claims, each with chunk IDs and a label: stated by the source, or
interpreted by the model. It also extracts methods, datasets, metrics and limitations.

**Review agent.** Checks each citation from cheapest to most expensive:

1. The chunk exists, was retrieved for this question, and the user may read it.
2. The cited title and page match the stored chunk.
3. The quoted text appears in the chunk.
4. The chunk supports the claim, judged by an entailment model or an LLM.

Steps 1 to 3 are exact. Step 4 is a model judgement, so its accuracy is itself measured against human
labels. The workflow has fixed iteration limits, and each step is recorded in a trace.

## Knowledge graph

Every relationship extracted by a model stores its chunk ID, page, supporting quote, extractor version
and confidence, and is marked `extracted`. A relationship whose quote is not found in the chunk is
rejected. The graph finds passages; answers cite the passages and never the graph itself.

## Access control and caching

- Search filters by permission inside Redis and Neo4j. Permissions are checked again in PostgreSQL before
  any text reaches a model or the user.
- Cache keys include the user's access scope and the corpus version. Changing a document or a permission
  changes the version, so older entries can no longer match.
- Semantic cache entries are only compared within one access scope, and cited documents are checked again
  on every hit.

## Security

- Paper text is untrusted. It is passed to models as delimited data, and the tools the agents can call
  are read-only, so injected instructions cannot change anything. Phase 8 includes a set of poisoned PDFs.
- Logs drop document text, questions, answers and credentials, and omit query strings and traceback
  variables. This works by field name, so developers must not put content in log messages.
- Sending text to a hosted LLM shares it with that provider. A document can be marked local-only, which
  restricts it to a local model.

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

- Questions are split into a tuning set and a test set. Weights and parameters are chosen on the first.
- Differences are reported with confidence intervals, because a small question set is noisy.
- Labels are pooled from all retrievers, so passages found only by one method are still judged.

Relevance labels need a person. Models may draft questions, but a label counts only after human review.
Labelling starts in Phase 3, so it does not hold up Phase 8.

## Folder structure

```text
researchmate-ai/
├── docker-compose.yml
├── Makefile
├── docs/
├── backend/
│   ├── migrations/          database schema history
│   ├── src/researchmate/
│   │   ├── domain/          types, IDs and interfaces; no infrastructure imports
│   │   ├── core/            configuration, logging, errors
│   │   ├── infra/           PostgreSQL, Redis and Neo4j adapters
│   │   ├── api/             HTTP routes and middleware
│   │   ├── ingestion/       Phase 2: parsing, chunking, embedding, worker
│   │   ├── retrieval/       Phases 3-4: BM25, dense, fusion, reranking
│   │   ├── generation/      Phase 5: LLM client, answers, citation checks
│   │   ├── graph/           Phase 6: extraction and graph retrieval
│   │   ├── agents/          Phase 7: LangGraph workflow
│   │   └── evaluation/      Phase 8: metrics and experiment runner
│   └── tests/               unit and integration
└── frontend/                Phase 9: React, TypeScript, Tailwind CSS
```

Folders marked with a later phase do not exist yet.

## Dependencies

All of these resolve together in `backend/uv.lock`, including the ones installed in later phases.

| Need | Choice | Version |
| --- | --- | --- |
| API and validation | FastAPI, Pydantic | 0.168, 2.14 |
| PostgreSQL access | SQLAlchemy (async), asyncpg, Alembic | 2.1, 0.32, 1.20 |
| Search, cache, queue | Redis 8, redis-py | 8.12, 8.2 |
| Graph | Neo4j Community, Python driver | 5.26, 6.4 |
| Models | PyTorch, Transformers, Sentence Transformers | 2.16, 5.27, 6.3 |
| Agents | LangGraph | 1.3 |
| Evaluation | Ragas, pandas, NumPy, scikit-learn | Ragas 0.4 |
| Logging | structlog | 26.1 |

## Hardware trade-offs

The development machine is an Apple Silicon Mac. Its memory size is not known yet.

- **Embeddings:** start with `BAAI/bge-small-en-v1.5` (384 dimensions). It is quick on a laptop.
  Larger BGE models are a settings change plus an index rebuild, and make a useful extra experiment.
- **Reranker:** start with `BAAI/bge-reranker-base`. `bge-reranker-v2-m3` is larger and slower. Phase 4
  will measure both.
- **LLM:** one interface for a hosted API and for a local model through Ollama. A small local model costs
  nothing per query but is likely to be weaker at graph extraction and claim checking.
- **Ragas:** its generation metrics call an LLM many times per question, so the cost is estimated before
  each full run.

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
