"""Experiments E1 to E5: the same questions with one retrieval component added at a time."""

import asyncio
import time
from typing import Any

from researchmate.bootstrap import Services
from researchmate.domain.models import AccessScope, SearchRequest
from researchmate.evaluation.dataset import POOL_DEPTH, read_questions
from researchmate.evaluation.runs import describe, save_run
from researchmate.retrieval.config import PRESETS
from researchmate.tools.corpus import CORPUS_OWNER_ID


def _request(question: str) -> SearchRequest:
    return SearchRequest(
        query=question, scope=AccessScope(user_id=CORPUS_OWNER_ID), top_k=POOL_DEPTH
    )


async def run_retrieval(services: Services, *, repeats: int = 3, clients: int = 4) -> None:
    """Rankings and latency for each question, then throughput with several clients.

    The first pass over the questions only warms up models and caches and is not recorded.
    """
    questions = [q for q in read_questions() if q.is_answerable]
    rows: list[dict[str, Any]] = []
    throughput = {}
    for name, config in PRESETS.items():
        for question in questions:
            await services.retrieval.search(_request(question.question), config, strict=True)
        for question in questions:
            timings = []
            for _ in range(repeats):
                result = await services.retrieval.search(
                    _request(question.question), config, strict=True
                )
                timings.append(result.timings_ms)
            rows.append(
                {
                    "system": name,
                    "question": question.id,
                    "ranked": [str(hit.chunk.id) for hit in result.passages],
                    "timings_ms": timings,
                }
            )

        waiting = iter(questions)

        async def client(
            waiting: Any = waiting, config: Any = config
        ) -> None:  # bound now, because the loop moves on
            for question in waiting:
                await services.retrieval.search(_request(question.question), config, strict=True)

        started = time.perf_counter()
        await asyncio.gather(*(client() for _ in range(clients)))
        throughput[name] = len(questions) / (time.perf_counter() - started)
    configs = {name: config.model_dump(mode="json") for name, config in PRESETS.items()}
    about = describe(
        services,
        repeats=repeats,
        clients=clients,
        throughput_per_second=throughput,
        configs=configs,
        depth=POOL_DEPTH,
    )
    save_run("retrieval", about, rows)
