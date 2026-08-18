"""Run MultiHop retrieval evaluation and RAGChecker on benchmark artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rag_benchmark.evaluation.ragchecker import evaluate_ragchecker
from rag_benchmark.evaluation.retrieval import evaluate_results
from rag_benchmark.io import atomic_write_json, iter_jsonl
from rag_benchmark.reporting.report import discover_result_artifacts
from rag_benchmark.settings import PROJECT_ROOT, load_local_env, load_yaml
from rag_benchmark.setup_eval import resolve_eval_python


def _latest_records(path: Path) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for record in iter_jsonl(path):
        if record.get("id") in (None, ""):
            raise ValueError(f"Benchmark row in {path} has no id")
        latest[str(record["id"])] = record
    return list(latest.values())


def evaluate_experiment(
    experiment: str,
    paths: list[Path],
    *,
    output_dir: Path,
    retrieval_only: bool = False,
    resume: bool,
    stability_repeats: int,
    stability_sample_size: int,
    worker_python: str | None,
    strict: bool = False,
    expected_count: int | None = None,
) -> dict[str, Any]:
    directories = {path.resolve().parent for path in paths}
    if len(directories) != 1:
        raise RuntimeError(f"{experiment}: expected artifacts from exactly one stage/run directory")
    latest: dict[str, dict[str, Any]] = {}
    for path in paths:
        for record in _latest_records(path):
            actual = record.get("experiment")
            if actual not in (None, "", experiment):
                raise RuntimeError(
                    f"{experiment}: artifact row {record.get('id')!r} declares {actual!r}"
                )
            if strict and actual != experiment:
                raise RuntimeError(
                    f"{experiment}: strict evaluation requires every row to declare its experiment"
                )
            latest[str(record["id"])] = record
    all_records = list(latest.values())
    failed = [record for record in all_records if record.get("status", "ok") != "ok"]
    records = [record for record in all_records if record.get("status", "ok") == "ok"]
    if not records:
        raise RuntimeError(f"No successful benchmark rows found for {experiment}")
    if strict:
        if expected_count is None or expected_count <= 0:
            raise RuntimeError("Strict evaluation requires a positive expected_count")
        if failed:
            raise RuntimeError(f"{experiment}: strict evaluation refuses {len(failed)} failed rows")
        if len(records) != expected_count:
            raise RuntimeError(
                f"{experiment}: strict evaluation expected {expected_count} rows, found {len(records)}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    retrieval = evaluate_results(records) if experiment not in {"e0_closed", "oracle"} else None
    retrieval_path = output_dir / f"{experiment}.retrieval.json"
    atomic_write_json(
        retrieval_path,
        retrieval
        or {
            "schema_version": 1,
            "status": "not_applicable",
            "reason": "Experiment bypasses the retriever.",
        },
    )
    result: dict[str, Any] = {
        "experiment": experiment,
        "records": len(records),
        "retrieval_artifact": str(retrieval_path.resolve()),
        "ragchecker": None,
    }
    if not retrieval_only:
        benchmark = load_yaml("configs/benchmark.yaml")
        models = load_yaml("configs/models.yaml")
        ragchecker_path = output_dir / f"{experiment}.ragchecker.json"
        result["ragchecker"] = evaluate_ragchecker(
            records,
            experiment=experiment,
            output_path=ragchecker_path,
            judge_model=str(models["bailian"]["judge"]["model"]),
            resume=resume,
            stability_repeats=stability_repeats,
            stability_sample_size=stability_sample_size,
            stability_seed=int(benchmark["judge_stability"]["seed"]),
            worker_python=worker_python,
        )
        ragchecker = result["ragchecker"]
        if strict and (
            not isinstance(ragchecker, dict)
            or ragchecker.get("metadata", {}).get("query_count") != expected_count
        ):
            raise RuntimeError(f"{experiment}: RAGChecker did not evaluate the complete query set")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/ragchecker")
    parser.add_argument("--experiment", action="append", default=[])
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--stability-repeats", type=int, default=None)
    parser.add_argument("--stability-sample-size", type=int, default=None)
    parser.add_argument("--worker-python", default=resolve_eval_python())
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--expected-count", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    # RAGCHECKER_PYTHON may intentionally live only in the gitignored .env.
    # It must be loaded before argparse captures environment-backed defaults.
    load_local_env()
    args = build_parser().parse_args(argv)
    discovered = discover_result_artifacts(args.results_dir)
    selected = set(args.experiment)
    if selected:
        discovered = {name: paths for name, paths in discovered.items() if name in selected}
        missing = selected - set(discovered)
        if missing:
            raise RuntimeError(f"No result artifacts found for: {', '.join(sorted(missing))}")
    if not discovered:
        raise RuntimeError(f"No benchmark JSONL artifacts found under {args.results_dir}")
    if args.strict and not selected:
        raise RuntimeError("Strict evaluation requires explicit --experiment selections")
    if args.strict and args.retrieval_only:
        raise RuntimeError("Strict evaluation requires RAGChecker; remove --retrieval-only")
    if args.strict and (args.expected_count is None or args.expected_count <= 0):
        raise RuntimeError("Strict evaluation requires --expected-count with a positive value")
    if not args.retrieval_only and not args.worker_python:
        raise RuntimeError("RAGCHECKER_PYTHON is required unless --retrieval-only is used")

    benchmark = load_yaml("configs/benchmark.yaml")
    stability = benchmark["judge_stability"]
    repeats = (
        args.stability_repeats
        if args.stability_repeats is not None
        else int(stability["repeats"])
    )
    sample_size = (
        args.stability_sample_size
        if args.stability_sample_size is not None
        else int(stability["sample_size"])
    )
    summaries = [
        evaluate_experiment(
            name,
            paths,
            output_dir=args.output_dir,
            retrieval_only=args.retrieval_only,
            resume=not args.no_resume,
            stability_repeats=repeats,
            stability_sample_size=sample_size,
            worker_python=args.worker_python,
            strict=args.strict,
            expected_count=args.expected_count,
        )
        for name, paths in sorted(discovered.items())
    ]
    print(json.dumps({"evaluations": summaries}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["evaluate_experiment", "main"]
