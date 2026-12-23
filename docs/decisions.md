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
