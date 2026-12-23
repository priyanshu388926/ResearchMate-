"""Runs whole workflows and records every claim, citation, token and second."""

import time
from typing import Any

import structlog

from researchmate.bootstrap import Services
from researchmate.core.errors import ResearchMateError
from researchmate.evaluation.dataset import read_questions
from researchmate.evaluation.runs import describe, finished_rows, save_run
from researchmate.generation.llm import cost_usd
from researchmate.research.models import Mode, ResearchSettings, ResearchTask, Step
from researchmate.retrieval.config import PRESETS, PresetName
from researchmate.tools.corpus import CORPUS_OWNER_ID

log = structlog.get_logger(__name__)

# Each workflow with the retrieval it is meant to be used with.
SYSTEMS: dict[str, tuple[Mode, PresetName]] = {
    "direct": ("direct", "hybrid_rerank"),
    "agents": ("agents", "hybrid_rerank_graph"),
}


async def run_answers(
    services: Services, *, only: list[str] | None = None, resume: bool = False
) -> None:
    """Results are saved after every question, so a long run can be stopped and resumed."""
    folder = services.settings.evaluation_dir
    questions = [q for q in read_questions(folder) if only is None or q.id in only]
    about = describe(
        services.settings,
        index=services.index.name,
        language_model=services.settings.llm_model,
        systems={name: list(system) for name, system in SYSTEMS.items()},
    )
    rows: list[dict[str, Any]] = finished_rows("answers", folder, resume=resume)
    done = {(row["system"], row["question"]) for row in rows if "error" not in row}
    rows = [row for row in rows if (row["system"], row["question"]) in done]
    for question in questions:
        for name, (mode, preset) in SYSTEMS.items():
            if (name, question.id) in done:
                continue
            steps: list[Step] = []

            async def on_step(step: Step, steps: list[Step] = steps) -> None:
                steps.append(step)

            task = ResearchTask(
                user_id=CORPUS_OWNER_ID,
                question=question.question,
                settings=ResearchSettings(
                    mode=mode,
                    retrieval=PRESETS[preset],
                    passages=services.settings.answer_passages,
                ),
            )
            started = time.perf_counter()
            row: dict[str, Any] = {"system": name, "question": question.id}
            try:
                result = await services.research.run_once(task, on_step)
            except ResearchMateError as error:
                row["error"] = error.code
            else:
                row |= {
                    "status": result.answer.status,
                    "claims": [_claim(c) for c in result.answer.claims],
                    "removed_claims": [_claim(c) for c in result.answer.removed_claims],
                    "sources": [str(source.chunk_id) for source in result.sources],
                    "usage": result.answer.usage.model_dump(),
                    "cost_usd": cost_usd(result.answer.usage, services.settings),
                    "unavailable": list(result.unavailable),
                }
            row["seconds"] = round(time.perf_counter() - started, 2)
            row["steps"] = [step.model_dump(mode="json") for step in steps]
            rows.append(row)
            save_run("answers", about, rows, folder)
            log.info("question_answered", system=name, question_id=question.id, s=row["seconds"])


def _claim(claim: Any) -> dict[str, Any]:
    return {
        "text": claim.text,
        "kind": claim.kind,
        "citations": [
            {
                "chunk_id": str(citation.chunk_id) if citation.chunk_id else None,
                "check": citation.check,
                "support": citation.support,
                "quote_words": len(citation.quote.split()),
            }
            for citation in claim.citations
        ],
    }
