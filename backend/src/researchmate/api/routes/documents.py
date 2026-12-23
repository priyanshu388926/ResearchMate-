"""The paper library."""

from collections.abc import AsyncIterator, Sequence
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from researchmate.api.dependencies import CurrentUser, ServicesDep
from researchmate.api.routes.auth import Email
from researchmate.core.errors import ConflictError
from researchmate.documents.service import DocumentChanges, DocumentPage, DocumentView
from researchmate.domain.models import DocumentStatus
from researchmate.infra.storage import UploadRejected

router = APIRouter(prefix="/documents", tags=["papers"])


class UploadResult(BaseModel):
    """One result per file, so a bad file does not reject the others."""

    filename: str
    document: DocumentView | None = None
    is_new: bool = False
    error_code: str | None = None


class Share(BaseModel):
    email: Email


async def _read(file: UploadFile) -> AsyncIterator[bytes]:
    while chunk := await file.read(1024 * 1024):
        yield chunk


@router.post("", status_code=202)
async def upload(
    files: list[UploadFile], user: CurrentUser, services: ServicesDep
) -> list[UploadResult]:
    """Upload one or more PDFs. They are processed in the background; poll their status."""
    if len(files) > services.settings.max_files_per_upload:
        raise ConflictError(f"Upload at most {services.settings.max_files_per_upload} files.")
    results = []
    for file in files:
        name = file.filename or "paper.pdf"
        try:
            document, is_new = await services.documents.upload(user.id, name, _read(file))
        except UploadRejected as error:
            results.append(UploadResult(filename=name, error_code=error.code))
        else:
            results.append(UploadResult(filename=name, document=document, is_new=is_new))
    return results


@router.get("")
async def list_documents(
    user: CurrentUser,
    services: ServicesDep,
    text: Annotated[str | None, Query(max_length=200)] = None,
    topic: Annotated[str | None, Query(max_length=80)] = None,
    status: DocumentStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentPage:
    return await services.documents.search_library(
        user.id, text=text, topic=topic, status=status, limit=limit, offset=offset
    )


@router.get("/{document_id}")
async def get_document(document_id: UUID, user: CurrentUser, services: ServicesDep) -> DocumentView:
    return await services.documents.get(user.id, document_id)


@router.get("/{document_id}/file", response_class=FileResponse)
async def get_file(document_id: UUID, user: CurrentUser, services: ServicesDep) -> FileResponse:
    path = await services.documents.file_path(user.id, document_id)
    return FileResponse(
        path,
        media_type="application/pdf",
        content_disposition_type="inline",
        filename=f"{document_id}.pdf",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"},
    )


@router.patch("/{document_id}")
async def update_document(
    document_id: UUID, changes: DocumentChanges, user: CurrentUser, services: ServicesDep
) -> DocumentView:
    return await services.documents.update(user.id, document_id, changes)


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: UUID, user: CurrentUser, services: ServicesDep) -> None:
    await services.documents.delete(user.id, document_id)


@router.post("/{document_id}/retry", status_code=202)
async def retry(document_id: UUID, user: CurrentUser, services: ServicesDep) -> DocumentView:
    return await services.documents.retry(user.id, document_id)


@router.get("/{document_id}/readers")
async def list_readers(
    document_id: UUID, user: CurrentUser, services: ServicesDep
) -> Sequence[str]:
    return await services.documents.readers(user.id, document_id)


@router.post("/{document_id}/readers", status_code=204)
async def share(document_id: UUID, body: Share, user: CurrentUser, services: ServicesDep) -> None:
    await services.documents.share(user.id, document_id, body.email)


@router.delete("/{document_id}/readers/{email}", status_code=204)
async def unshare(document_id: UUID, email: str, user: CurrentUser, services: ServicesDep) -> None:
    await services.documents.unshare(user.id, document_id, email.strip().lower())
