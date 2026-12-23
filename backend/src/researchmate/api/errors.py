"""Converts exceptions into one error format."""

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from researchmate.core.errors import ResearchMateError

log = structlog.get_logger(__name__)


class FieldError(BaseModel):
    location: list[str | int]
    message: str


class ErrorResponse(BaseModel):
    code: str
    message: str
    fields: list[FieldError] = []


def _respond(status: int, body: ErrorResponse) -> JSONResponse:
    return JSONResponse(status_code=status, content=body.model_dump())


async def _application_error(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, ResearchMateError)  # noqa: S101
    return _respond(error.status_code, ErrorResponse(code=error.code, message=error.message))


async def _http_error(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, HTTPException)  # noqa: S101
    return _respond(error.status_code, ErrorResponse(code="http_error", message=error.detail))


async def _validation_error(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestValidationError)  # noqa: S101
    # FastAPI's default echoes the rejected input, which may be confidential.
    fields = [FieldError(location=list(e["loc"]), message=e["msg"]) for e in error.errors()]
    return _respond(
        422, ErrorResponse(code="invalid_request", message="Invalid request.", fields=fields)
    )


async def _unexpected_error(_: Request, error: Exception) -> JSONResponse:
    log.error("unhandled_error", error=type(error).__name__)
    return _respond(500, ErrorResponse(code="internal_error", message="Something went wrong."))


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ResearchMateError, _application_error)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(Exception, _unexpected_error)
