"""Parses a PDF in a separate process.

Uploaded PDFs are untrusted. A crash, an endless loop or a memory bomb then ends the child
process and fails one job, instead of taking down the worker.
"""

import asyncio
import json
import resource
import sys
from pathlib import Path

from researchmate.ingestion.document import ParsedDocument, ParseError

_MEMORY_LIMIT_BYTES = 2 * 1024**3
_PARSE_ERROR_EXIT = 3


async def parse_isolated(path: Path, *, max_pages: int, timeout_seconds: float) -> ParsedDocument:
    process = await asyncio.create_subprocess_exec(
        *(sys.executable, "-m", __name__, str(path), str(max_pages)),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            output, _ = await process.communicate()
    except TimeoutError as error:
        raise ParseError("parse_timeout") from error
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode == _PARSE_ERROR_EXIT:
        raise ParseError(json.loads(output)["code"])
    if process.returncode != 0:
        raise ParseError("parser_crashed")
    return ParsedDocument.model_validate_json(output)


def _main() -> int:
    from researchmate.ingestion.parser import parse_pdf

    if sys.platform == "linux":  # macOS does not enforce this limit
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_LIMIT_BYTES, _MEMORY_LIMIT_BYTES))
    try:
        document = parse_pdf(Path(sys.argv[1]), max_pages=int(sys.argv[2]))
    except ParseError as error:
        sys.stdout.write(json.dumps({"code": error.code}))
        return _PARSE_ERROR_EXIT
    sys.stdout.write(document.model_dump_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
