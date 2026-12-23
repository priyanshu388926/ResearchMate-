"""Recent turns of a conversation, so that follow-up questions can be understood."""

from collections.abc import Sequence
from uuid import UUID

from redis.asyncio import Redis

from researchmate.domain.models import DomainModel
from researchmate.generation.writer import Turn

_ANSWER_CHARACTERS = 1200


class RememberedTurn(DomainModel):
    turn: Turn
    # Checked against current permissions each time the turn is used.
    document_ids: tuple[UUID, ...]


class SessionMemory:
    """A copy of the latest turns. PostgreSQL has the full conversation if this expires."""

    def __init__(self, redis: Redis, *, prefix: str, ttl_seconds: int, turns: int = 4) -> None:
        self._redis = redis
        self._prefix = prefix
        self._ttl = ttl_seconds
        self.turns = turns

    def _key(self, user_id: UUID, conversation_id: UUID) -> str:
        return f"{self._prefix}:session:{user_id.hex}:{conversation_id.hex}"

    async def recall(self, user_id: UUID, conversation_id: UUID) -> list[RememberedTurn] | None:
        """None means that Redis has nothing, not that the conversation is empty."""
        rows = await self._redis.lrange(self._key(user_id, conversation_id), 0, -1)
        return [RememberedTurn.model_validate_json(row) for row in rows] or None

    async def remember(
        self, user_id: UUID, conversation_id: UUID, turns: Sequence[RememberedTurn]
    ) -> None:
        key = self._key(user_id, conversation_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, *(turn.model_dump_json() for turn in turns))
            pipe.ltrim(key, -self.turns, -1)
            pipe.expire(key, self._ttl)
            await pipe.execute()

    async def forget(self, user_id: UUID, conversation_id: UUID) -> None:
        await self._redis.delete(self._key(user_id, conversation_id))


def shorten(text: str) -> str:
    return text if len(text) <= _ANSWER_CHARACTERS else text[:_ANSWER_CHARACTERS] + "…"
