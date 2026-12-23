"""Application factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from researchmate.api.errors import register_error_handlers
from researchmate.api.middleware import RequestContextMiddleware
from researchmate.api.routes import auth, documents, health
from researchmate.bootstrap import open_services
from researchmate.core.config import Settings, get_settings
from researchmate.core.logging import configure_logging
from researchmate.domain.ports import LocalEmbedder


def create_app(
    settings: Settings | None = None, *, embedder: LocalEmbedder | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_services(settings, embedder=embedder) as services:
            app.state.services = services
            yield

    app = FastAPI(title="ResearchMate AI", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)
    for module in (health, auth, documents):
        app.include_router(module.router)
    return app
