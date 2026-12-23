"""Experiments E1 to E5: the same questions with one retrieval component added at a time."""

import asyncio
import re
import time
from collections.abc import Callable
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
    questions = [q for q in read_questions(services.settings.evaluation_dir) if q.is_answerable]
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
        services.settings,
        index=services.index.name,
        repeats=repeats,
        clients=clients,
        throughput_per_second=throughput,
        configs=configs,
        depth=POOL_DEPTH,
    )
    save_run("retrieval", about, rows, services.settings.evaluation_dir)


def _typos(question: str) -> str:
    """Swap two inner letters in every third long word, the same way on every run."""
    words = question.split()
    long = [i for i, word in enumerate(words) if len(word) > 5]
    for i in long[::3]:
        word = words[i]
        middle = len(word) // 2
        words[i] = word[: middle - 1] + word[middle] + word[middle - 1] + word[middle + 1 :]
    return " ".join(words)


_FILLER = re.compile(
    r"an?|and|are|at|be|by|can|do|does|for|from|how|in|instead|into|is|its?|of|on|or|that|the|"
    r"their|they|this|to|used|what|when|which|why|with",
    re.IGNORECASE,
)


def _keywords(question: str) -> str:
    words = [word.strip("?.,") for word in question.split()]
    return " ".join(word for word in words if not _FILLER.fullmatch(word))


def _chatty(question: str) -> str:
    return (
        "Hi! I am new to this topic and preparing a seminar talk for next week, so please help. "
        f"{question} Thanks a lot in advance!"
    )


# Ways in which real questions differ from carefully written ones.
VARIANTS: dict[str, Callable[[str], str]] = {
    "original": str,
    "typos": _typos,
    "keywords": _keywords,
    "chatty": _chatty,
}


async def run_robustness(services: Services) -> None:
    """The rankings for reworded questions. The relevance labels stay the same."""
    folder = services.settings.evaluation_dir
    rows = [
        {
            "system": name,
            "variant": variant,
            "question": question.id,
            "query": change(question.question),
            "ranked": [
                str(hit.chunk.id)
                for hit in (
                    await services.retrieval.search(
                        _request(change(question.question)), config, strict=True
                    )
                ).passages
            ],
        }
        for name, config in PRESETS.items()
        for variant, change in VARIANTS.items()
        for question in read_questions(folder)
        if question.is_answerable
    ]
    save_run(
        "robustness",
        describe(services.settings, index=services.index.name, depth=POOL_DEPTH),
        rows,
        folder,
    )
