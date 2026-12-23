"""Stores uploaded PDFs on disk under names that never come from the user."""

import asyncio
import hashlib
import os
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path


class UploadRejected(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class StagedFile:
    path: Path
    sha256: str


@dataclass(frozen=True)
class FileStorage:
    root: Path

    def path_for(self, document_id: uuid.UUID) -> Path:
        name = document_id.hex
        return self.root / name[:2] / f"{name}.pdf"

    async def stage(self, chunks: AsyncIterator[bytes], max_bytes: int) -> StagedFile:
        """Write to a temporary file while hashing. Nothing is visible until `commit`."""
        directory = self.root / "incoming"
        await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
        path = directory / uuid.uuid4().hex
        digest = hashlib.sha256()
        size = 0
        try:
            with path.open("wb") as file:  # small buffered writes
                async for chunk in chunks:
                    if size == 0 and not chunk.startswith(b"%PDF-"):
                        raise UploadRejected("not_a_pdf")
                    size += len(chunk)
                    if size > max_bytes:
                        raise UploadRejected("file_too_large")
                    digest.update(chunk)
                    await asyncio.to_thread(file.write, chunk)
            if size == 0:
                raise UploadRejected("not_a_pdf")
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return StagedFile(path, digest.hexdigest())

    def commit(self, staged: StagedFile, document_id: uuid.UUID) -> None:
        target = self.path_for(document_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged.path, target)

    def discard(self, staged: StagedFile) -> None:
        staged.path.unlink(missing_ok=True)

    def delete(self, document_id: uuid.UUID) -> None:
        self.path_for(document_id).unlink(missing_ok=True)
