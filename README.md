# ResearchMate AI

A research assistant for academic papers. It answers questions from your own library, shows the page
behind every statement, removes statements that its sources do not support, and measures how well all of
this works.

![An answer with its evidence in the Research Room](docs/images/room.png)

## What it does

- **Hybrid retrieval:** BM25 and BGE vectors in Redis, weighted reciprocal rank fusion, and a
  cross-encoder reranker.
- **Knowledge graph:** methods, datasets, metrics, findings and citations in Neo4j, each with the quote that
  proves it. The graph is a third retriever.
- **Checked answers:** a model writes claims with quotes. Four checks decide what the reader sees, and an
  unanswerable question gets "insufficient evidence".
- **Agents:** a LangGraph workflow with research, analysis and review agents, fixed limits and a visible trace.
- **Workspace:** PDF reader that highlights quotes, notes, paper comparison, literature reviews with
  citations, and an interactive map.
- **Evaluation:** five retrieval experiments, answer quality, Ragas, latency, cost and planted instructions,
  all generated from raw results.
- **Privacy:** papers are private until shared, permissions are part of every query, and a local model keeps
  everything on your computer.

![The knowledge map, with the sentence behind each connection](docs/images/map.png)

## Run it

**Everything in Docker.** Needs Docker with 8 GB of memory and about 15 GB of disk space.

```bash
make env              # creates .env with random local passwords
make up-all           # http://localhost:3000
make corpus-docker    # optional: loads 28 arXiv papers on fraud and credit risk
```

**On your computer**, which is faster on a Mac because the models use its GPU. Needs Docker,
[uv](https://docs.astral.sh/uv/), Node.js 24 and `make`.

```bash
make env up install migrate
make api              # http://localhost:8000/docs
make worker           # second terminal: processes papers
make web              # third terminal: http://localhost:5173
make corpus           # optional: loads the 28 papers
```

The first paper downloads the embedding model from Hugging Face, and the first question the reranker and
the entailment model, about 2.5 GB in total.

**Add a language model** to get answers, comparisons and reviews. `.env` lists the settings for Claude and
for a local model through Ollama. Without one, search, the library and the retrieval experiments still work.

## Results

![Accuracy of the five retrieval systems with 95% intervals](evaluation/charts/retrieval.svg)

**Search.** Five systems answered 26 questions about 28 papers. Hybrid search scored highest on NDCG@5 and
the full system on MRR@5, but most differences are too small to be sure of with this many questions.
Reranking takes seconds on a CPU and did not clearly pay off here. Adding the graph to the reranked system
gave a small improvement.

**Answers.** Ten questions were answered by Qwen3 4B, a small model running on a CPU. It declined every
unanswerable question, but it also failed to answer several answerable ones, and the checks removed many of
its statements. The agent workflow did not beat the simple one with this model, and used more tokens and
time. None of the instructions planted in papers was followed. With this model, literature reviews come out
nearly empty for the same reason. A stronger model has not been measured yet.

**These results are provisional.** A language model drafted the relevance labels, and a person has yet to
confirm them. The [full report](evaluation/report.md) has every table and the conditions of each run.

## Test it

```bash
make check              # style, strict types and unit tests; needs no services
make up test-integration   # real Redis, PostgreSQL and Neo4j
make test-browser       # a real browser, including accessibility checks
make evaluate           # experiments E1 to E5 on the 28 papers, then the report
make evaluate-answers   # answers, Ragas and planted instructions; needs a language model
```

Tests create and drop their own databases, so they do not touch your data.

## Documentation

- [Architecture](docs/architecture.md): components, data flow, security, folder structure
- [Decisions](docs/decisions.md): what was chosen, why, and what was given up
- [Evaluation report](evaluation/report.md): all tables, charts and conditions
- API reference: `http://localhost:8000/docs` while the API runs
