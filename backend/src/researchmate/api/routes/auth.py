"""Accounts and sign-in."""

import hashlib
import re
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Response
from pydantic import AfterValidator, BaseModel, Field, SecretStr
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from researchmate.api.dependencies import SESSION_COOKIE, CurrentUser, ServicesDep
from researchmate.core.config import Environment, Settings
from researchmate.core.errors import (
    ConflictError,
    NotFoundError,
    TooManyRequestsError,
    UnauthorizedError,
)
from researchmate.domain.models import NonEmptyStr
from researchmate.infra.db.models import UserRow
from researchmate.security.passwords import hash_password, verify_password
from researchmate.security.tokens import issue_token

router = APIRouter(prefix="/auth", tags=["accounts"])

_ATTEMPTS = 10
_WINDOW_SECONDS = 300


def _normalize_email(value: str) -> str:
    value = value.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
        raise ValueError("Enter a valid email address.")
    return value


Email = Annotated[str, Field(max_length=320), AfterValidator(_normalize_email)]


class Credentials(BaseModel):
    email: Email
    password: SecretStr = Field(min_length=10, max_length=128)


class Registration(Credentials):
    display_name: NonEmptyStr = Field(max_length=120)


class UserView(BaseModel):
    id: UUID
    email: str
    display_name: str


class SignedIn(BaseModel):
    user: UserView
    access_token: str


def _view(user: UserRow) -> UserView:
    return UserView(id=user.id, email=user.email, display_name=user.display_name)


def _sign_in(user: UserRow, response: Response, settings: Settings) -> SignedIn:
    token = issue_token(user.id, settings)
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=settings.token_ttl_hours * 3600,
        httponly=True,
        # Strict stops other sites from making requests with the user's session.
        samesite="strict",
        secure=settings.environment is Environment.PRODUCTION,
    )
    return SignedIn(user=_view(user), access_token=token)


@router.post("/register", status_code=201)
async def register(body: Registration, response: Response, services: ServicesDep) -> SignedIn:
    if not services.settings.allow_registration:
        raise NotFoundError("Registration is closed.")
    user = UserRow(
        email=body.email,
        display_name=body.display_name,
        password_hash=await hash_password(body.password.get_secret_value()),
    )
    try:
        async with AsyncSession(services.engine, expire_on_commit=False) as session:
            session.add(user)
            await session.commit()
    except IntegrityError as error:
        raise ConflictError("An account with this email already exists.") from error
    return _sign_in(user, response, services.settings)


@router.post("/login")
async def login(body: Credentials, response: Response, services: ServicesDep) -> SignedIn:
    # Counted per account, which also stops guessing spread over many addresses.
    digest = hashlib.sha256(body.email.encode()).hexdigest()
    key = f"{services.settings.redis_prefix}:login:{digest}"
    redis = services.resources.redis
    attempts = await redis.incr(key)
    if attempts == 1:
        await redis.expire(key, _WINDOW_SECONDS)
    if attempts > _ATTEMPTS:
        raise TooManyRequestsError("Too many attempts. Try again in a few minutes.")
    async with AsyncSession(services.engine) as session:
        user = await session.scalar(select(UserRow).where(UserRow.email == body.email))
    stored = user.password_hash if user else None
    if not await verify_password(body.password.get_secret_value(), stored) or user is None:
        raise UnauthorizedError("The email or password is incorrect.")
    await redis.delete(key)
    return _sign_in(user, response, services.settings)


@router.post("/logout", status_code=204)
async def logout(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE)


@router.get("/me")
async def me(user: CurrentUser) -> UserView:
    return _view(user)
