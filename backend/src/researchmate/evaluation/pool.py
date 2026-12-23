"""Collects the passages to judge for each question."""

import json
import random
from pathlib import Path

from researchmate.bootstrap import Services
from researchmate.domain.models import AccessScope, SearchRequest
from researchmate.evaluation.dataset import EVALUATION, POOL_DEPTH, read_questions
from researchmate.retrieval.config import PRESETS
from researchmate.tools.corpus import CORPUS_OWNER_ID

# Contains text from the papers, so it is not committed.
POOL_FILE = "pool.local.jsonl"


async def build_pool(services: Services, folder: Path = EVALUATION) -> int:
    """Write the passages that still need a judgement, in random order and without scores."""
    count = 0
    with (folder / POOL_FILE).open("w") as output:
        for question in read_questions(folder):
            if not question.is_answerable:
                continue
            found = {}
            for config in PRESETS.values():
                request = SearchRequest(
                    query=question.question,
                    scope=AccessScope(user_id=CORPUS_OWNER_ID),
                    top_k=POOL_DEPTH,
                )
                result = await services.retrieval.search(request, config, strict=True)
                found.update({hit.chunk.id: hit.chunk for hit in result.passages})
            waiting = [chunk for chunk in found.values() if chunk.id not in question.grades]
            waiting.sort(key=lambda chunk: chunk.id)
            random.Random(question.id).shuffle(waiting)  # noqa: S311
            papers = await services.documents.summaries({c.document_id for c in waiting})
            for chunk in waiting:
                line = {
                    "question": question.id,
                    "chunk_id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "title": papers[chunk.document_id].title,
                    "page": chunk.page_start,
                    "text": chunk.text,
                }
                output.write(json.dumps(line, ensure_ascii=False) + "\n")
                count += 1
    return count
