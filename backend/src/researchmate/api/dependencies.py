"""Request dependencies."""

from typing import Annotated
from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from researchmate.bootstrap import Services
from researchmate.core.errors import UnauthorizedError
from researchmate.infra.db.models import UserRow
from researchmate.security.tokens import read_token

SESSION_COOKIE = "rm_session"


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


async def get_current_user(request: Request, services: ServicesDep) -> UserRow:
    """Accept the browser's cookie or an `Authorization: Bearer` header."""
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        token = request.cookies.get(SESSION_COOKIE, "")
    if not token:
        raise UnauthorizedError("Please sign in.")
    user_id: UUID = read_token(token, services.settings)
    async with AsyncSession(services.engine) as session:
        user = await session.get(UserRow, user_id)
    if user is None:
        raise UnauthorizedError("Please sign in.")
    return user


CurrentUser = Annotated[UserRow, Depends(get_current_user)]
