"""The one definition of who may read a document."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import ColumnElement, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from researchmate.domain.models import Visibility
from researchmate.infra.db.models import DocumentGrantRow, DocumentRow
from researchmate.infra.search_index import PUBLIC_READER


def readable_by(user_id: UUID) -> ColumnElement[bool]:
    granted = select(DocumentGrantRow.document_id).where(DocumentGrantRow.user_id == user_id)
    return or_(
        DocumentRow.owner_id == user_id,
        DocumentRow.visibility == Visibility.PUBLIC,
        DocumentRow.id.in_(granted),
    )


async def index_readers(session: AsyncSession, document: DocumentRow) -> Sequence[str]:
    """The same rule as `readable_by`, written as tags for the search index."""
    if document.visibility == Visibility.PUBLIC:
        return [PUBLIC_READER]
    granted = await session.scalars(
        select(DocumentGrantRow.user_id).where(DocumentGrantRow.document_id == document.id)
    )
    return [document.owner_id.hex, *(user_id.hex for user_id in granted)]
