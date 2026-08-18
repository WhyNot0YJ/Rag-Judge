"""Stage-gated benchmark, evaluation, and reporting orchestration."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rag_benchmark.benchmark.runner import create_runner
from rag_benchmark.evaluation.cli import evaluate_experiment
from rag_benchmark.governance import require_full_benchmark_approval
from rag_benchmark.pipeline import (
    validate_stage_completion,
    validate_stage_scientific_contract,
    write_stage_completion,
)
from rag_benchmark.reporting.report import generate_report
from rag_benchmark.settings import PROJECT_ROOT, load_local_env, load_yaml
from rag_benchmark.setup_eval import resolve_eval_python

ALL_EXPERIMENTS = ("e0_closed", "e1_vector", "e2_hybrid", "e3_reranker", "oracle")
STAGES = {
    "smoke": (5, ("e2_hybrid",)),
    "validation": (30, ALL_EXPERIMENTS),
    "small": (100, ALL_EXPERIMENTS),
    "full": (2556, ALL_EXPERIMENTS),
}
STAGE_PREREQUISITES = {
    "validation": "smoke",
    "small": "validation",
    "full": "small",
}

# DashScope billing-exhaustion signatures embedded in worker errors. Only these
# trigger a judge fallback; throttling (429/Throttling) stays with normal retries.
QUOTA_ERROR_SIGNATURES = ("AllocationQuota", "Arrearage")


def _is_quota_failure(exc: BaseException) -> bool:
    """True when the exception chain carries a DashScope quota/arrears error."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if any(signature in str(current) for signature in QUOTA_ERROR_SIGNATURES):
            return True
        current = current.__cause__ or current.__context__
    return False


def _judge_fallback_chain() -> list[str]:
    """Ordered judge models: JUDGE_MODEL first, then JUDGE_FALLBACK_MODELS."""
    chain = [os.getenv("JUDGE_MODEL", "").strip()]
    chain += [m.strip() for m in os.getenv("JUDGE_FALLBACK_MODELS", "").split(",") if m.strip()]
    deduped: list[str] = []
    for model in chain:
        if model and model not in deduped:
            deduped.append(model)
    return deduped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGES), default="smoke")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-evaluate", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--worker-python", default=resolve_eval_python())
    parser.add_argument("--require-full-approval", action="store_true")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_local_env()
    args = build_parser().parse_args(argv)
    limit, experiments = STAGES[args.stage]
    approved_budget: float | None = None
    if args.stage == "full":
        approved_budget = require_full_benchmark_approval(
            cli_approved=args.require_full_approval
        )
    if args.skip_evaluate or args.skip_report or args.retrieval_only:
        raise RuntimeError(
            "Staged execution must run benchmark, RAGChecker evaluation, and report together; "
            "use the component CLIs for diagnostic partial runs"
        )
    prerequisite: dict[str, Any] | None = None
    prerequisite_stage = STAGE_PREREQUISITES.get(args.stage)
    if prerequisite_stage is not None:
        prerequisite_limit, prerequisite_experiments = STAGES[prerequisite_stage]
        prerequisite = validate_stage_completion(
            prerequisite_stage,
            limit=prerequisite_limit,
            experiments=prerequisite_experiments,
            output_root=args.output_root,
        )
    if not args.worker_python:
        raise RuntimeError("RAGCHECKER_PYTHON is required for end-to-end stage evaluation")

    stage_dir = args.output_root / args.stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    lock_path = stage_dir / ".run.lock"
    try:
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Refusing to start: a '{args.stage}' stage run lock already exists at {lock_path}. "
            "Another process may be running this stage concurrently (this would duplicate paid "
            "generation/judge calls). Confirm no other run_all process is active before deleting "
            "the stale lock file and retrying."
        ) from exc
    os.write(lock_fd, str(os.getpid()).encode("ascii"))
    os.close(lock_fd)
    try:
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
                prepared.append(
                    (experiment, output, create_runner(experiment, output_path=output))
                )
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
            validate_stage_scientific_contract(
                args.stage,
                limit=limit,
                experiments=experiments,
                output_root=args.output_root,
                result_paths=result_paths,
                prerequisite=prerequisite,
            )
            benchmark = load_yaml("configs/benchmark.yaml")
            judge_chain = _judge_fallback_chain()
            judge_attempt = 0
            while True:
                try:
                    evaluations = {}
                    ragchecker_paths = {}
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
                            strict=True,
                            expected_count=limit,
                        )
                        evaluations[experiment] = evaluation
                        if evaluation["ragchecker"] is not None:
                            ragchecker_paths[experiment] = (
                                stage_dir / "ragchecker" / f"{experiment}.ragchecker.json"
                            )
                    break
                except Exception as exc:
                    next_index = judge_attempt + 1
                    if not _is_quota_failure(exc) or next_index >= len(judge_chain):
                        raise
                    judge_attempt = next_index
                    previous_model = judge_chain[judge_attempt - 1]
                    next_model = judge_chain[judge_attempt]
                    # A stage must be judged by exactly one model (report gate
                    # enforces it), so switch the env var and re-evaluate every
                    # experiment from scratch; generation results are reused.
                    os.environ["JUDGE_MODEL"] = next_model
                    shutil.rmtree(stage_dir / "ragchecker", ignore_errors=True)
                    print(
                        f"[judge-fallback] judge quota failure on {previous_model!r}; "
                        f"switching to {next_model!r} and re-evaluating all experiments",
                        flush=True,
                    )

        report: dict[str, Any] | None = None
        if failures == 0 and not args.skip_report:
            report_dir = PROJECT_ROOT / "reports" / args.stage
            report = generate_report(
                result_paths,
                ragchecker_artifacts=ragchecker_paths,
                output_dir=report_dir,
                region=os.getenv("BAILIAN_REGION") or None,
                metadata={
                    "stage": args.stage,
                    "approved_full_budget_cny": approved_budget,
                },
                strict=True,
                expected_experiments=experiments,
                expected_count=limit,
                canonical_output_dir=(
                    PROJECT_ROOT / "reports"
                    if args.stage in {"small", "full"}
                    else None
                ),
            )
        completion_manifest: str | None = None
        if (
            failures == 0
            and not args.skip_evaluate
            and not args.skip_report
            and not args.retrieval_only
            and report is not None
        ):
            completion_manifest = str(
                write_stage_completion(
                    args.stage,
                    limit=limit,
                    experiments=experiments,
                    output_root=args.output_root,
                    result_paths=result_paths,
                    evaluations=evaluations,
                    report=report,
                    approved_budget_cny=approved_budget,
                    prerequisite=prerequisite,
                ).resolve()
            )
        output = {
            "stage": args.stage,
            "limit": limit,
            "experiments": list(experiments),
            "runs": runs,
            "evaluations": evaluations,
            "report": report,
            "completion_manifest": completion_manifest,
            "failed_samples": failures,
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if failures == 0 else 1
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ALL_EXPERIMENTS", "STAGES", "STAGE_PREREQUISITES", "main"]
