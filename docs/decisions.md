# Decisions

Each entry gives the choice, the reason and the cost. Versions were checked on 2026-12-23.

## 1. Redis 8 instead of the `redis-stack` image

The specification asks for Redis Stack. Redis
[stopped maintenance releases for Redis Stack in December 2025](https://hub.docker.com/r/redis/redis-stack)
and [merged its features into Redis 8](https://redis.io/docs/latest/develop/whats-new/8-0/).
We use `redis:8.12.2`, which has the same search commands. An integration test runs BM25 search and
filtered cosine vector search against it.

**Cost:** none found for this project.

## 2. PostgreSQL is the source of truth

Documents, permissions, chunks and job status live in PostgreSQL. The Redis index and the Neo4j graph
are derived and can be rebuilt from it. A corrupted index or a new embedding model is then a rebuild,
not data loss.

**Cost:** chunk text is stored twice.

## 3. BM25 parameters and weighted fusion live in our code

The specification asks for configurable BM25 parameters and retrieval weights. Redis covers neither:

- `FT.SEARCH ... SCORER BM25STD` scores with BM25 but rejects `K1` and `B` arguments. We tested this on
  8.12.2, and the [scoring documentation](https://redis.io/docs/latest/develop/ai/search-and-query/advanced-concepts/scoring/)
  lists no such setting.
- [`FT.HYBRID`](https://redis.io/docs/latest/commands/ft.hybrid/) fuses with RRF, but takes only a
  constant and a window, with no weight per retriever.

So fusion is a small pure function in Python. It also takes graph results as a third list, which
`FT.HYBRID` cannot. BM25 has two implementations of the same `Retriever` interface: Redis `BM25STD`, and
an in-memory sparse matrix that applies `k1` and `b` at query time. The second is the default. It is
rebuilt when the corpus version changes and suits a corpus of this size; the Redis version is for larger
ones.

**Cost:** two Redis round trips, run concurrently, instead of one.

## 4. Redis Streams for background jobs

Streams with consumer groups give at-least-once delivery, retries and recovery of jobs from a crashed
worker. The usual asyncio library, arq 0.28, requires `redis<6`, which would hold the whole project on
an old client. Celery is not asyncio-native.

**Cost:** we own a small worker loop and must test its crash recovery (Phase 2).

## 5. Models run outside Docker during development

PyTorch in a macOS container cannot use the Apple GPU, so embedding and reranking there would run on
the CPU. `make up` therefore starts only the databases, and the API and worker run natively, where
PyTorch can use the GPU. The full Docker setup remains available for demonstrations.

**Cost:** development needs `uv` on the host.

## 6. IDs are derived from content

A document ID is a hash of owner and file. A chunk ID is a hash of document, chunker settings and
position. The evaluation dataset can then refer to chunks and stay valid when the corpus is ingested
again on another machine. Changing the chunker changes every chunk ID, so results from different
chunking cannot be mixed by accident. A unit test pins the values.

**Cost:** labels must be mapped to new chunks when chunking changes. Labels will also store document,
page and quoted text, so the mapping can be automated.

## 7. Every search carries an access scope

`SearchRequest` cannot be created without the user it is for. Permissions become part of the query and
not a filter applied afterwards, which could leak through result counts, caches or forgotten call sites.

**Cost:** background jobs and experiments must name a user explicitly.

## 8. PDFs are parsed with PDFium, in a separate process

PyMuPDF is licensed under AGPL or a paid licence, which restricts reuse of a public repository, so we
use PDFium through `pypdfium2`. Headings are found from font size, weight and numbering. Uploaded files
are untrusted, so each is parsed in its own process with a time limit, and a memory limit on Linux.

We checked page numbers on the 28-paper corpus against a different extractor (Poppler). For 399 of 400
sampled chunks, at least 80% of the words were on the stated pages and no other page range matched
better. For the remaining chunk, the stated pages were still the best match, with 75% of the words.

**Cost:** no OCR, so scanned papers are rejected with a clear message. Italic subheadings are missed, and
tables become plain text.

## 9. Bibliographies are stored but not searched

A reference list matches almost any keyword and supports no claim. Its chunks are kept, marked
`references`, for the citation graph in Phase 6.

**Cost:** a question about which papers are cited has to be answered from the graph.

## 10. The demonstration corpus is a manifest, not files

Most of the 28 arXiv papers have licences that do not allow redistribution. The repository stores each
version and checksum, and `make corpus` downloads the files. A fixed owner account gives every machine
the same document and chunk IDs, which the evaluation labels rely on.

**Cost:** loading needs a network connection. If arXiv regenerates a PDF, its checksum changes and
loading stops with an error.

## 11. A failed component degrades search, except in experiments

If one retriever or the reranker fails, the others still answer, and the response names what was
missing. Experiments run in strict mode, where any failure stops the run, so a degraded result can never
be recorded as a measurement.

**Cost:** callers must show the `unavailable` field.

## 12. HNSW with a high search depth

The vector index is approximate. With `EF_RUNTIME` at 100 it returned 95% of the true 50 nearest passages
on the demonstration corpus (24 sampled queries), so the default is 200. An exact index would also work at
this size, but not for a large collection.

**Cost:** slightly slower vector search.

## 13. An answer is a list of claims, each checked against its source

The model returns claims with a source number and a word-for-word quote, never a title or page. Those come
from the database, so an invented reference cannot appear. Each citation is then checked: the source was
given to the model, the quote is in it, the numbers in the claim are in it, and an entailment model
(`nli-deberta-v3-base`) agrees that it supports the claim. A claim that fails gets one repair attempt and
is then removed, and the reader can see what was removed. An answer with no claims left is reported as
insufficient evidence.

The entailment model reads the quoted sentence twice: alone, and with the sentences around it. The first
version read a fixed stretch of text, cut in the middle of sentences, and in a trial run it rejected
correct claims such as "LSTM outperformed SVM". `evaluation/claims.json` holds 16 true and 16 false
statements that measure this check, and the report shows the result.

**Cost:** the last check is a model's opinion. It rejects some correct claims and can accept wrong ones, for
example when a sentence lists several metrics and the claim mixes them up. The 32 statements were written
while fixing the check, so they show that it works and not how often it fails on new text. The knowledge
graph was read with the first version, which kept fewer facts. Evidence comes only from the user's library.

## 14. The answer cache is separate for each user

Exact and semantic cache keys contain the user, the corpus version, the settings, the model and the prompt
version. Redis holds only run IDs, and permissions are checked again before an answer is reused. The
semantic cache reuses an answer above a cosine similarity of 0.96, chosen on ten question pairs, and never
when numbers or negations differ.

**Cost:** any change to any paper or permission empties the cache for everyone. That is simple and safe, but
in a busy library the cache would rarely help. Ten pairs are few, so the threshold is a cautious guess.

## 15. Graph facts need evidence, and most come without a language model

Known methods, models, datasets and metrics are found by vocabulary, and an entailment model must agree that
the sentence says the paper uses them. Citations between papers come from bibliographies. The language model
adds only what needs reading: approach, findings, limitations and results, each with a quote that passes the
checks in decision 13. Facts are saved in PostgreSQL with chunk, page, quote and extractor. Neo4j is built
from them and can be rebuilt.

**Cost:** an entity outside the vocabulary is missed unless the language model names it.

## 16. Agents decide little

The LangGraph workflow has a research agent that chooses the next search tool, an analysis agent that
reads facts from each paper for comparisons, and a review agent that checks claims and sends rejected ones
back once. Routing, limits and permissions are ordinary code. A model choice that cannot be read ends the
search instead of the run. Every step is saved with its duration. A fixed sequence without agents answers
simple questions, and the evaluation compares the two.

**Cost:** the agents make more model calls for each question. The report shows how many.

## 17. Two kinds of language model

`anthropic` uses Claude with structured output. If a safety check declines a harmless question, the request
falls back to another Claude model. Claude Opus 5.6 needs 30-day data retention at Anthropic.
`chat_completions` works with Ollama and similar servers, so papers never leave the computer. LangSmith
tracing and Ragas usage reports are switched off in code, because both would send data out.

**Cost:** two clients to maintain. The Claude client has been tested against recorded reply shapes only, not
the real service, because no API key was available during development.

## 18. Drafted labels are called drafts

A language model drafted the questions, reference answers and relevance grades by reading the pooled
passages, without seeing which system found them. The report and the interface call the results provisional
until a person has confirmed the labels on the Experiments screen. Raw results contain rankings and not
scores, so metrics follow every corrected label without running the experiments again.

**Cost:** until then, the labels may share the drafting model's mistakes. Pooling also misses relevant
passages that no system found, so recall is an upper estimate. The last ten passages were
judged after the graph was built, knowing that the graph had found them, which could favour E5 slightly.

## 19. The interface shares the API's address

The browser reaches the API under `/api` on the same address, through Vite during development and nginx in
Docker. The session cookie can then be strict and unreadable to scripts. TypeScript types are generated from
the API's own description, so a changed field fails the type check. The design's sample names and numbers
were not copied: a screen shows real data or says that there is none.

**Cost:** the frontend and API cannot be hosted on unrelated domains without changing the cookie.

## 20. The Docker image is large

The backend image is about 10 GB, because on Linux the PyTorch package from PyPI brings the CUDA
libraries. A CPU-only build exists on PyTorch's own index and would be a fraction of that size, but it would
need a second lock file.

**Cost:** a slow first build. Running the models natively (decision 5) avoids it and is faster on a Mac.
