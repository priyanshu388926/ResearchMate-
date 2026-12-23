# ResearchMate AI

A research assistant for academic papers that combines hybrid retrieval, a knowledge graph and
an agentic workflow, and checks every citation against its source. The first research domains are
fraud detection, financial risk, credit risk and transaction anomaly detection.

**Status: in development.** See the [milestones](docs/architecture.md#milestones) for what is planned
and finished.

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make env          # creates .env with random local passwords
make up           # starts Redis, PostgreSQL and Neo4j
make install
make migrate
make api          # http://localhost:8000/docs
make worker       # in a second terminal: processes uploaded papers
make corpus       # in a third: loads 28 arXiv papers on fraud and credit risk
```

The first upload downloads the BGE embedding model (about 130 MB) from Hugging Face.

`curl localhost:8000/health/ready` should report all three databases as `true`.
To run the API in Docker as well, use `make env && make up-all` instead.

## Test it

```bash
make check              # style, strict types and unit tests; needs no services
make test-integration   # real Redis, PostgreSQL and Neo4j; needs `make up`
```

Integration tests create and drop their own PostgreSQL database, so they do not touch your data.

## Documentation

- [Architecture](docs/architecture.md): components, data flow, folder structure, milestones
- [Decisions](docs/decisions.md): what was chosen, why, and what was given up

## Results

No experiments have been run yet. Results will appear here only when they can be regenerated from
raw run files.
