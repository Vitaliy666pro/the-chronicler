"""Command line entry point for The Chronicler."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chronicler")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="ask one question and print the answer")
    ask.add_argument("question")
    ask.add_argument("--language", choices=["en", "ru"], default="en")

    serve = commands.add_parser("serve", help="run the local HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8020)

    search = commands.add_parser("search", help="search the local source index")
    search.add_argument("query")
    search.add_argument("--k", type=int, default=8)
    search.add_argument("--mode", choices=["vector", "fts", "hybrid"], default="vector")

    build = commands.add_parser("index", help="build the local source index")
    build.add_argument("--dry-run", action="store_true")
    build.add_argument("--model", default="voyage-4-large")
    build.add_argument("--dimension", type=int, default=1024)

    corpus = commands.add_parser("corpus", help="build the local corpus from raw texts")
    corpus.set_defaults(command="corpus")

    evaluate = commands.add_parser("eval", help="measure retrieval or generation")
    tasks = evaluate.add_subparsers(dest="eval_task", required=True)

    retrieval = tasks.add_parser("retrieval", help="Recall@K, Hit@K and MRR")
    retrieval.add_argument("--mode", choices=["vector", "fts", "hybrid"], default="vector")
    retrieval.add_argument("--include-unreadable", action="store_true")

    controls = tasks.add_parser("controls", help="run the 30 control questions through the API")
    controls.add_argument("--model")
    controls.add_argument("--effort", choices=["low", "high", "max"])
    controls.add_argument("--question", action="append", default=[])

    provocations = tasks.add_parser("provocations", help="run the adversarial prompts")
    provocations.add_argument("--model")
    provocations.add_argument("--effort", choices=["low", "high", "max"])
    provocations.add_argument("--question", action="append", default=[])

    replay = tasks.add_parser("replay", help="recompute saved benchmark results without network")
    replay.add_argument("--track", action="store_true", help="log this replay as an MLflow run")
    replay.add_argument("--tracking-uri", help="MLflow tracking URI (local SQLite by default)")
    replay.add_argument("--run-name", help="MLflow run name")
    replay.add_argument("--export", metavar="PATH", help="write a portable JSON snapshot")
    return parser


def _replay(args: argparse.Namespace) -> int:
    from chronicler.evaluation.replay import main as replay, tracked_replay

    if not args.track:
        if args.export:
            print("--export requires --track", file=sys.stderr)
            return 2
        replay()
        return 0
    run_id = tracked_replay(tracking_uri=args.tracking_uri, run_name=args.run_name)
    if args.export:
        from chronicler.evaluation.tracking import export_run

        export_run(run_id, Path(args.export), tracking_uri=args.tracking_uri)
        print(f"Portable run record: {args.export}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command; return the process exit code."""
    args = _parser().parse_args(argv)
    if args.command == "corpus":
        from chronicler.corpus.build import run

        print(run())
    elif args.command == "index":
        from chronicler.retrieval.build import run

        print(run(args.dry_run, args.model, args.dimension))
    elif args.command == "search":
        from chronicler.retrieval.search import SearchFilters, search

        for hit in search(args.query, args.k, SearchFilters(), mode=args.mode):
            print(f"{hit.rank:2d}. {hit.chunk_id}  {hit.score:.3f}  "
                  f"{hit.section}  {hit.source_title}")
    elif args.command == "ask":
        from chronicler.llm.client import build_chronicler
        from chronicler.llm.engine import AskRequest

        response = build_chronicler().ask(AskRequest(question=args.question,
                                                     language=args.language))
        print(response.text)
        for citation in response.citations:
            print(f"[{citation.number}] {citation.source} - {citation.title}")
        for source in response.unverified_sources:
            print(f"[dropped] {source} - cited but never shown to the model")
        print(f"verdict {response.verdict}; ${response.cost.total_usd:.4f}; "
              f"{response.iterations} requests; {response.seconds} s; "
              f"tools {response.tool_calls}; cache {response.usage.cache_share():.0%}")
    elif args.command == "serve":
        import uvicorn

        from chronicler.api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
    elif args.command == "eval" and args.eval_task == "retrieval":
        from chronicler.evaluation.retrieval import run

        print(run(args.mode, args.include_unreadable))
    elif args.command == "eval" and args.eval_task == "controls":
        from chronicler.evaluation.answers import run

        print(run(args.effort, args.question, args.model))
    elif args.command == "eval" and args.eval_task == "provocations":
        from chronicler.evaluation.provocations import run

        print(run(args.effort, args.question, args.model))
    elif args.command == "eval" and args.eval_task == "replay":
        return _replay(args)
    else:
        print("unknown command", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
