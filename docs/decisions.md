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
`FT.HYBRID` cannot. For BM25, Phase 3 will build two implementations of the same `Retriever` interface:
Redis `BM25STD`, and one with tunable `k1` and `b`. The experiments will decide the default.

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

## 8. PDF parsing avoids PyMuPDF by default

PyMuPDF is fast and accurate, but is licensed under AGPL or a paid licence, which restricts reuse of a
public repository. Phase 2 starts with a permissively licensed parser behind an interface.

**Cost:** probably slower and weaker on two-column papers. Phase 2 will measure that on real papers.
