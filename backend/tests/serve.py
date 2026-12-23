"""The API and a worker with stand-ins for the models, for the browser tests.

Uses a database of its own, which is deleted when the server stops.
"""

import asyncio
import contextlib
import signal
import sys
import tempfile
from pathlib import Path

import uvicorn

from researchmate.api.app import create_app
from researchmate.bootstrap import open_services
from researchmate.core.config import Settings
from researchmate.ingestion.worker import run_workers
from support import (
    YES,
    FixedJudge,
    ScriptedModel,
    WordEmbedder,
    WordOverlapReranker,
    isolated_settings,
    paper,
)


async def serve(settings: Settings, port: int) -> None:
    app = create_app(
        settings,
        embedder=WordEmbedder(),
        reranker=WordOverlapReranker(),
        model=ScriptedModel(),
        judge=FixedJudge(YES),
    )
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))

    def shut_down(*_: object) -> None:
        server.should_exit = True

    # The signal can arrive twice and must not interrupt the clean-up. Uvicorn would re-raise it.
    server.capture_signals = contextlib.nullcontext  # type: ignore[method-assign,assignment]
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, shut_down)
    stop = asyncio.Event()
    async with open_services(
        settings,
        embedder=WordEmbedder(),
        reranker=WordOverlapReranker(),
        model=ScriptedModel(),
        judge=FixedJudge(YES),
    ) as services:
        worker = asyncio.create_task(run_workers(services, stop))
        await server.serve()
        stop.set()
        await worker


if __name__ == "__main__":
    _, port, papers = sys.argv
    Path(papers).mkdir(parents=True, exist_ok=True)
    for name in ("one", "two"):
        (Path(papers) / f"{name}.pdf").write_bytes(paper(name))
    with tempfile.TemporaryDirectory() as storage, isolated_settings(Path(storage)) as settings:
        asyncio.run(serve(settings, int(port)))
