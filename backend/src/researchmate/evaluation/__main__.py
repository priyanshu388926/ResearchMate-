"""Command line: `python -m researchmate.evaluation <command>`."""

import argparse
import asyncio

from researchmate.bootstrap import open_services
from researchmate.core.config import get_settings
from researchmate.core.logging import configure_logging


async def _run(arguments: argparse.Namespace) -> None:
    from researchmate.evaluation.answers import run_answers
    from researchmate.evaluation.pool import build_pool
    from researchmate.evaluation.retrieval import run_retrieval, run_robustness

    settings = get_settings()
    configure_logging(level="INFO", json=False)
    async with open_services(settings) as services:
        if arguments.command == "pool":
            print(await build_pool(services), "passages to judge")
        elif arguments.command == "retrieval":
            await run_retrieval(services)
        elif arguments.command == "robustness":
            await run_robustness(services)
        elif arguments.command == "answers":
            await run_answers(services, only=arguments.only, resume=arguments.resume)


def main() -> None:
    parser = argparse.ArgumentParser(prog="researchmate.evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pool", help="collect passages that need a relevance judgement")
    commands.add_parser("retrieval", help="run experiments E1 to E5")
    commands.add_parser("robustness", help="repeat the retrieval with reworded questions")
    answers = commands.add_parser("answers", help="run both workflows with the language model")
    answers.add_argument("--only", nargs="+", metavar="ID", help="question IDs")
    answers.add_argument("--resume", action="store_true", help="keep finished questions")
    arguments = parser.parse_args()
    asyncio.run(_run(arguments))


if __name__ == "__main__":
    main()
