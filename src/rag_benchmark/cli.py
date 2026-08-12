"""Command-line entrypoint for one resumable benchmark experiment."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rag_benchmark.benchmark.experiments import EXPERIMENT_FILES
from rag_benchmark.benchmark.runner import create_runner
from rag_benchmark.governance import require_full_benchmark_approval
from rag_benchmark.settings import PROJECT_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=tuple(EXPERIMENT_FILES))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, default=None)
    selection.add_argument("--full", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--state-path",
        type=Path,
        default=PROJECT_ROOT / "data/state/import_state.json",
    )
    parser.add_argument("--qa-path", type=Path)
    parser.add_argument("--corpus-path", type=Path)
    parser.add_argument("--require-full-approval", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.start_index < 0:
        raise SystemExit("--start-index must not be negative")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if args.full:
        require_full_benchmark_approval(cli_approved=args.require_full_approval)
        limit = 2556
    else:
        limit = args.limit if args.limit is not None else 5
        if limit >= 2556 and args.start_index == 0:
            require_full_benchmark_approval(cli_approved=args.require_full_approval)
    output = args.output or PROJECT_ROOT / "results" / f"{args.experiment}.jsonl"
    runner = create_runner(
        args.experiment,
        output_path=output,
        qa_path=args.qa_path,
        corpus_path=args.corpus_path,
        state_path=args.state_path,
    )
    try:
        summary = runner.run(
            limit=limit,
            start_index=args.start_index,
            resume=args.resume,
        )
    finally:
        runner.bailian.close()
        if runner.ragflow is not None:
            runner.ragflow.close()
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    return 0 if summary.failed_samples == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
