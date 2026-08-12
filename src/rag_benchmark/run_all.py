"""Stage-gated benchmark, evaluation, and reporting orchestration."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rag_benchmark.benchmark.runner import create_runner
from rag_benchmark.evaluation.cli import evaluate_experiment
from rag_benchmark.governance import require_full_benchmark_approval
from rag_benchmark.reporting.report import generate_report
from rag_benchmark.settings import PROJECT_ROOT, load_yaml

ALL_EXPERIMENTS = ("e0_closed", "e1_vector", "e2_hybrid", "e3_reranker", "oracle")
STAGES = {
    "smoke": (5, ("e2_hybrid",)),
    "validation": (30, ALL_EXPERIMENTS),
    "small": (100, ALL_EXPERIMENTS),
    "full": (2556, ALL_EXPERIMENTS),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGES), default="smoke")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-evaluate", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--worker-python", default=os.getenv("RAGCHECKER_PYTHON"))
    parser.add_argument("--require-full-approval", action="store_true")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    limit, experiments = STAGES[args.stage]
    approved_budget: float | None = None
    if args.stage == "full":
        approved_budget = require_full_benchmark_approval(
            cli_approved=args.require_full_approval
        )
    if not args.skip_evaluate and not args.retrieval_only and not args.worker_python:
        raise RuntimeError("RAGCHECKER_PYTHON is required for end-to-end stage evaluation")

    stage_dir = args.output_root / args.stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    result_paths: dict[str, Path] = {}
    runs: list[dict[str, Any]] = []
    failures = 0
    prepared: list[tuple[str, Path, Any]] = []
    try:
        # Construct every runner before the first paid request. This catches a
        # missing imported dataset or native reranker ID without burning the
        # earlier closed/vector/hybrid experiment calls first.
        for experiment in experiments:
            output = stage_dir / f"{experiment}.jsonl"
            prepared.append((experiment, output, create_runner(experiment, output_path=output)))
        for experiment, output, runner in prepared:
            summary = runner.run(limit=limit, resume=args.resume)
            runs.append(asdict(summary))
            result_paths[experiment] = output
            failures += summary.failed_samples
            if summary.failed_samples:
                break
    finally:
        for _, _, runner in prepared:
            runner.bailian.close()
            if runner.ragflow is not None:
                runner.ragflow.close()

    evaluations: dict[str, Any] = {}
    ragchecker_paths: dict[str, Path] = {}
    if failures == 0 and not args.skip_evaluate:
        benchmark = load_yaml("configs/benchmark.yaml")
        for experiment, result_path in result_paths.items():
            evaluation = evaluate_experiment(
                experiment,
                [result_path],
                output_dir=stage_dir / "ragchecker",
                retrieval_only=args.retrieval_only,
                resume=args.resume,
                stability_repeats=int(benchmark["judge_stability"]["repeats"]),
                stability_sample_size=int(benchmark["judge_stability"]["sample_size"]),
                worker_python=args.worker_python,
            )
            evaluations[experiment] = evaluation
            if evaluation["ragchecker"] is not None:
                ragchecker_paths[experiment] = (
                    stage_dir / "ragchecker" / f"{experiment}.ragchecker.json"
                )

    report: dict[str, Any] | None = None
    if failures == 0 and not args.skip_report:
        report = generate_report(
            result_paths,
            ragchecker_artifacts=ragchecker_paths,
            output_dir=PROJECT_ROOT / "reports" / args.stage,
            region=os.getenv("BAILIAN_REGION") or None,
            metadata={
                "stage": args.stage,
                "approved_full_budget_cny": approved_budget,
            },
        )
    output = {
        "stage": args.stage,
        "limit": limit,
        "experiments": list(experiments),
        "runs": runs,
        "evaluations": evaluations,
        "report": report,
        "failed_samples": failures,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ALL_EXPERIMENTS", "STAGES", "main"]
