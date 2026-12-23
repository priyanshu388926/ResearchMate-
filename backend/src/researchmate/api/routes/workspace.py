"""Notes, reading progress, collections and recent activity."""

from uuid import UUID

from fastapi import APIRouter, status

from researchmate.api.dependencies import CurrentUser, ServicesDep
from researchmate.workspace.service import (
    Activity,
    CollectionView,
    NewCollection,
    NewNote,
    NoteView,
    ReadingChanges,
    ReadingView,
)

router = APIRouter(tags=["workspace"])


@router.get("/notes")
async def list_notes(
    user: CurrentUser, services: ServicesDep, document_id: UUID | None = None
) -> list[NoteView]:
    return await services.workspace.notes(user.id, document_id=document_id)


@router.post("/notes", status_code=status.HTTP_201_CREATED)
async def add_note(body: NewNote, user: CurrentUser, services: ServicesDep) -> NoteView:
    return await services.workspace.add_note(user.id, body)


@router.delete("/notes/{note_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_note(note_id: UUID, user: CurrentUser, services: ServicesDep) -> None:
    await services.workspace.delete_note(user.id, note_id)


@router.get("/readings")
async def list_readings(user: CurrentUser, services: ServicesDep) -> list[ReadingView]:
    return await services.workspace.readings(user.id)


@router.patch("/readings/{document_id}")
async def update_reading(
    document_id: UUID, body: ReadingChanges, user: CurrentUser, services: ServicesDep
) -> ReadingView:
    """Record a page as read, or change the reading list."""
    return await services.workspace.update_reading(user.id, document_id, body)


@router.get("/collections")
async def list_collections(user: CurrentUser, services: ServicesDep) -> list[CollectionView]:
    return await services.workspace.collections(user.id)


@router.post("/collections", status_code=status.HTTP_201_CREATED)
async def add_collection(
    body: NewCollection, user: CurrentUser, services: ServicesDep
) -> CollectionView:
    return await services.workspace.save_collection(user.id, body)


@router.put("/collections/{collection_id}")
async def replace_collection(
    collection_id: UUID, body: NewCollection, user: CurrentUser, services: ServicesDep
) -> CollectionView:
    return await services.workspace.save_collection(user.id, body, collection_id)


@router.delete("/collections/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_collection(collection_id: UUID, user: CurrentUser, services: ServicesDep) -> None:
    await services.workspace.delete_collection(user.id, collection_id)


@router.get("/activity")
async def list_activity(user: CurrentUser, services: ServicesDep) -> list[Activity]:
    return await services.workspace.activity(user.id)
