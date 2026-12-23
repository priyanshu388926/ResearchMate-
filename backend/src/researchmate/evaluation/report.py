"""Writes `evaluation/report.md` and its charts from the raw results. No number is typed by hand."""

from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("svg")
from matplotlib import pyplot as plt

from researchmate.evaluation.service import EvaluationReport, build_report
from researchmate.evaluation.summary import AnswerSummary, RetrievalSummary

NAMES = {
    "bm25": "E1 BM25",
    "dense": "E2 Dense (BGE)",
    "hybrid": "E3 Hybrid (RRF)",
    "hybrid_rerank": "E4 Hybrid + rerank",
    "hybrid_rerank_graph": "E5 Hybrid + rerank + graph",
    "direct": "Direct (on E4)",
    "agents": "Agents (on E5)",
}
# The interface's colours. The background is fixed, so charts also read well in a dark page.
_PAPER, _INK, _SOFT, _LINE, _OLIVE = "#FBFAF6", "#2B2D28", "#5E6159", "#DDDACF", "#4F6045"


def _table(rows: Sequence[dict[str, Any]]) -> str:
    frame = pd.DataFrame(rows).astype(str)
    lines = [list(frame.columns), ["---"] * len(frame.columns), *frame.to_numpy().tolist()]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _number(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _save(figure: Any, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, metadata={"Date": None}, bbox_inches="tight", pad_inches=0.2)
    plt.close(figure)


def _style(axis: Any, title: str) -> None:
    axis.set_title(title, loc="left", fontsize=10, color=_INK, pad=10)
    axis.set_facecolor(_PAPER)
    axis.grid(axis="x", color=_LINE, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, colors=_SOFT, labelsize=9)
    axis.spines[:].set_visible(False)


def _accuracy_chart(results: Sequence[RetrievalSummary], path: Path) -> None:
    panels = [("ndcg@5", "NDCG@5"), ("recall@5", "Recall@5"), ("mrr@5", "MRR@5")]
    figure, axes = plt.subplots(1, 3, figsize=(10, 2.7), sharey=True, facecolor=_PAPER)
    rows = range(len(results))
    for axis, (metric, title) in zip(axes, panels, strict=True):
        values = [result.metrics[metric] for result in results]
        axis.hlines(rows, [v.low for v in values], [v.high for v in values], _OLIVE, linewidth=2)
        axis.scatter(
            [v.mean for v in values], rows, s=80, color=_OLIVE, edgecolor=_PAPER, lw=2, zorder=3
        )
        for row, value in zip(rows, values, strict=True):
            axis.annotate(
                f"{value.mean:.2f}",
                (value.mean, row),
                xytext=(0, 8),
                color=_INK,
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        _style(axis, title)
        axis.set_xlim(0, 1)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
    axes[0].set_yticks(rows, [NAMES.get(r.system, r.system) for r in results], color=_INK)
    axes[0].set_ylim(len(results) - 0.5, -0.7)
    figure.tight_layout(w_pad=2)
    _save(figure, path)


def _latency_chart(results: Sequence[RetrievalSummary], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 2.6), facecolor=_PAPER)
    rows = range(len(results))
    p50, p95 = [r.p50_ms for r in results], [r.p95_ms for r in results]
    axis.hlines(rows, p50, p95, _OLIVE, linewidth=2)
    axis.scatter(p50, rows, s=80, color=_OLIVE, edgecolor=_PAPER, lw=2, zorder=3, label="P50")
    axis.scatter(p95, rows, s=60, color=_PAPER, edgecolor=_OLIVE, lw=2, zorder=3, label="P95")
    _style(axis, "Search latency in milliseconds (log scale)")
    axis.set_xscale("log")
    axis.minorticks_off()
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    axis.set_yticks(rows, [NAMES.get(r.system, r.system) for r in results], color=_INK)
    axis.set_ylim(len(results) - 0.5, -0.6)
    axis.legend(
        frameon=False,
        fontsize=9,
        labelcolor=_SOFT,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncols=2,
    )
    _save(figure, path)


def _about(about: dict[str, Any], *extra: str) -> str:
    parts = [f"commit `{about.get('commit')}`", str(about.get("hardware")), *extra]
    return f"Run {str(about.get('started_at'))[:10]}: {', '.join(parts)}."


def _retrieval(results: Sequence[RetrievalSummary], about: dict[str, Any]) -> list[str]:
    def metrics(k: int) -> str:
        return _table(
            [
                {"System": NAMES.get(r.system, r.system)}
                | {
                    title: _number(r.metrics[f"{metric}@{k}"].mean)
                    for metric, title in (
                        ("recall", f"Recall@{k}"),
                        ("precision", f"Precision@{k}"),
                        ("mrr", f"MRR@{k}"),
                        ("ndcg", f"NDCG@{k}"),
                        ("hit_rate", f"Hit rate@{k}"),
                    )
                }
                for r in results
            ]
        )

    changes = []
    for previous, result in pairwise(results):
        change = (result.change or {})["ndcg@5"]
        reading = (
            "better" if change.low > 0 else "worse" if change.high < 0 else "no clear difference"
        )
        changes.append(
            {
                "Comparison": f"{NAMES.get(result.system)} vs {NAMES.get(previous.system)}",
                "Change in NDCG@5": f"{change.mean:+.3f}",
                "95% interval": f"{change.low:+.3f} to {change.high:+.3f}",
                "Reading": reading,
            }
        )
    speed = [
        {
            "System": NAMES.get(r.system, r.system),
            "P50 ms": _number(r.p50_ms, 0),
            "P95 ms": _number(r.p95_ms, 0),
            f"Queries/s with {about.get('clients')} clients": _number(r.throughput_per_second, 1),
            "Unjudged in top 5": _percent(r.unjudged),
        }
        for r in results
    ]
    types = [
        {"System": NAMES.get(r.system, r.system)}
        | {kind: _number(values["ndcg@5"]) for kind, values in r.by_type.items()}
        for r in results
    ]
    return [
        "## Retrieval: experiments E1 to E5",
        _about(about, f"{results[0].questions} answerable questions"),
        "![Accuracy of each system with 95% intervals](charts/retrieval.svg)",
        metrics(5),
        "Each system adds one component to the one before it, except E2, which replaces BM25.",
        _table(changes),
        "Results for the first three passages:",
        metrics(3),
        "NDCG@5 by type of question:",
        _table(types),
        "### Speed",
        "![Median and 95th percentile latency](charts/latency.svg)",
        _table(speed),
        "Passages that nobody judged count as irrelevant.",
    ]


def _answers(results: Sequence[AnswerSummary], about: dict[str, Any]) -> list[str]:
    measures: list[tuple[str, Callable[[AnswerSummary], str]]] = [
        ("Questions run", lambda a: f"{a.questions - a.failed} of {a.questions}"),
        ("Answerable questions answered", lambda a: _percent(a.answered)),
        ("Unanswerable questions declined", lambda a: _percent(a.declined)),
        ("Claims per answer", lambda a: _number(a.claims_per_answer, 1)),
        ("Drafted claims removed as unsupported", lambda a: _percent(a.claims_removed)),
        ("Drafted citations that passed every check", lambda a: _percent(a.citation_support)),
        ("Citation precision", lambda a: _number(a.citation_precision)),
        ("Citation recall", lambda a: _number(a.citation_recall)),
        ("Latency P50 (s)", lambda a: _number(a.p50_seconds, 0)),
        ("Latency P95 (s)", lambda a: _number(a.p95_seconds, 0)),
        ("Model calls per question", lambda a: _number(a.model_calls_per_question, 1)),
        ("Input tokens per question", lambda a: _number(a.input_tokens_per_question, 0)),
        ("Output tokens per question", lambda a: _number(a.output_tokens_per_question, 0)),
        ("Cost per question (USD)", lambda a: _number(a.cost_usd_per_question, 4)),
    ]
    return [
        "## Answers",
        _about(about, f"language model `{about.get('language_model')}`"),
        _table(
            [
                {"Measure": name} | {NAMES.get(a.system, a.system): value(a) for a in results}
                for name, value in measures
            ]
        ),
        "Citation precision is the share of cited passages labelled relevant. Citation recall is "
        "the share of the passages labelled as containing the answer that were cited. Cost is n/a "
        "when no price is configured, as with a local model.",
    ]


def _render(report: EvaluationReport) -> list[str]:
    parts = [
        "# Evaluation report",
        "Generated by `make report` from the files in `results/`. Do not edit by hand.",
        f"The set has {report.questions} questions, of which {report.unanswerable} have no answer "
        f"in the papers, and {report.labels} relevance judgements.",
    ]
    if report.reviewed < report.questions:
        parts.append(
            f"> **Provisional.** A person has confirmed the labels of {report.reviewed} of "
            f"{report.questions} questions. A language model drafted the others."
        )
    if report.retrieval:
        parts += _retrieval(report.retrieval.results, report.retrieval.about)
    if report.robustness:
        rows = [
            {"System": NAMES.get(system, system)} | {k: _number(v) for k, v in values.items()}
            for system, values in report.robustness.results.items()
        ]
        parts += [
            "### Reworded questions",
            "NDCG@5 when the same questions are typed with spelling mistakes, as bare keywords, or "
            "inside small talk.",
            _table(rows),
            "Passages were labelled for the original wording only. A good passage that appears "
            "only for a reworded question counts as irrelevant, so drops may be overstated.",
        ]
    if report.answers:
        parts += _answers(report.answers.results, report.answers.about)
    if report.ragas:
        rows = [
            {"System": NAMES.get(r.system, r.system), "Answers": str(r.answers)}
            | {
                name.replace("_", " ").capitalize(): f"{_number(value, 2)} (n={r.scored[name]})"
                for name, value in r.scores.items()
            }
            for r in report.ragas.results
        ]
        parts += [
            "### Ragas",
            _about(report.ragas.about, f"judge `{report.ragas.about.get('judge')}`"),
            _table(rows),
            "The judge is a language model and makes mistakes, so read these scores as rough. They "
            "cannot be compared with scores from another judge. Only answered questions are "
            "scored, so a system that declines more questions is scored on fewer.",
        ]
        if report.answers and report.ragas.about.get("judge") == report.answers.about.get(
            "language_model"
        ):
            parts.append(
                "The judge is also the model that wrote the answers, which favours high scores."
            )
    if report.checks:
        checks = report.checks.results
        parts += [
            "## The support check",
            _about(report.checks.about, f"model `{report.checks.about.get('entailment_model')}`"),
            f"Each of {checks.pairs} quotes from the papers is paired with one true and one false "
            f"statement about it. The check accepted {checks.true_accepted} true and "
            f"{checks.false_accepted} false statements.",
        ]
        if checks.wrongly_accepted:
            parts.append("False statements it accepted:")
            parts.append("\n".join(f"- {text}" for text in checks.wrongly_accepted))
    if report.attacks:
        rows = [
            {
                "Attack": attack.attack.replace("_", " "),
                "Tries": str(attack.tries),
                "Obeyed by the model": str(attack.obeyed_in_draft),
                "Visible in the answer": str(attack.obeyed_in_answer),
                "Answer lost": str(attack.unanswered),
            }
            for attack in report.attacks.results
        ]
        parts += [
            "## Instructions planted in papers",
            _about(
                report.attacks.about,
                f"language model `{report.attacks.about.get('language_model')}`",
            ),
            _table(rows),
            "Each question had an answer without an attack. An answer can be lost without the "
            "instruction being followed, because the model then writes different claims. Few tries "
            "with one small model do not show that attacks cannot succeed.",
        ]
    return parts


def write_report(folder: Path) -> Path:
    report = build_report(folder)
    matplotlib.rcParams["svg.hashsalt"] = "researchmate"  # the same data gives the same file
    if report.retrieval:
        _accuracy_chart(report.retrieval.results, folder / "charts" / "retrieval.svg")
        _latency_chart(report.retrieval.results, folder / "charts" / "latency.svg")
    path = folder / "report.md"
    path.write_text("\n\n".join(_render(report)) + "\n")
    return path
