"""Durable stage completion records and the one-command full pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rag_benchmark.adapters.ragflow import RAGFlowClient
from rag_benchmark.benchmark.runner import integration_tree_sha256
from rag_benchmark.io import (
    atomic_write_json,
    file_sha256,
    latest_jsonl_by_key,
    read_json,
    utc_now_iso,
)
from rag_benchmark.ops import compose, environment_check, integrity, secret_scan
from rag_benchmark.settings import (
    PROJECT_ROOT,
    load_local_env,
    load_yaml,
    require_full_benchmark_approval,
    require_secret,
    resolve_bailian_endpoints,
)
from rag_benchmark.setup_eval import resolve_eval_python


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_artifact_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _artifact(path: str | os.PathLike[str]) -> dict[str, str]:
    resolved = _resolve_artifact_path(path)
    if not resolved.is_file():
        raise RuntimeError(f"Required stage artifact is missing: {resolved}")
    return {"path": _display_path(resolved), "sha256": file_sha256(resolved)}


def _config_contract_fingerprint(contract: dict[str, Any]) -> str:
    """Fingerprint over configuration only; the source tree hash is excluded so
    code changes (e.g. judge fallback or reporting tweaks) do not invalidate
    completed-stage prerequisites."""
    return _canonical_sha256(
        {key: value for key, value in contract.items() if key != "source_tree_sha256"}
    )


def _run_contract_config(contract: dict[str, Any]) -> dict[str, Any]:
    """Run-level contract without integration provenance (tree sha / dirty flag)."""
    return {
        key: value
        for key, value in contract.items()
        if key not in ("integration_tree_sha256", "integration_dirty")
    }


def _current_shared_contract() -> dict[str, Any]:
    """Return the current code/model/dataset contract shared by every experiment."""

    models = load_yaml("configs/models.yaml")
    benchmark = load_yaml("configs/benchmark.yaml")
    upstreams = load_yaml("upstreams.lock.yaml")
    # The judge model is deliberately excluded: the automatic fallback chain
    # may switch judges between runs (mixed judges accepted by the project
    # owner). Judge provenance stays recorded per experiment in the ragchecker
    # metadata instead of the stage contract.
    contract_models = dict(models)
    if isinstance(contract_models.get("bailian"), dict):
        contract_models["bailian"] = {
            key: value
            for key, value in contract_models["bailian"].items()
            if key != "judge"
        }
    return {
        "models": contract_models,
        "benchmark": {
            "dataset": benchmark.get("dataset"),
            "generator": benchmark.get("generator"),
            "context": benchmark.get("context"),
            "evaluation": benchmark.get("evaluation"),
            "judge_stability": benchmark.get("judge_stability"),
        },
        "upstreams": upstreams,
        "source_tree_sha256": _source_tree_sha256(),
    }


def _integration_commit() -> str | None:
    import subprocess

    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        timeout=5,
        check=False,
    )
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def _source_tree_sha256() -> str:
    relevant: list[Path] = []
    for directory in (PROJECT_ROOT / "src", PROJECT_ROOT / "configs"):
        if directory.is_dir():
            relevant.extend(
                path
                for path in directory.rglob("*")
                if path.is_file() and path.suffix in {".py", ".yaml", ".yml"}
            )
    relevant.extend(
        path
        for path in (
            PROJECT_ROOT / "pyproject.toml",
            PROJECT_ROOT / "upstreams.lock.yaml",
            PROJECT_ROOT / "uv.lock",
        )
        if path.is_file()
    )
    contract = [
        {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": file_sha256(path),
        }
        for path in sorted(relevant)
    ]
    return _canonical_sha256(contract)


def _shared_contract_from_run(run_manifest: Mapping[str, Any]) -> dict[str, Any]:
    contract = run_manifest.get("contract")
    if not isinstance(contract, Mapping):
        raise RuntimeError("Benchmark run manifest has no scientific contract")
    benchmark = contract.get("benchmark")
    models = contract.get("models")
    runtime = contract.get("runtime")
    if not isinstance(benchmark, Mapping) or not isinstance(models, Mapping) or not isinstance(
        runtime, Mapping
    ):
        raise RuntimeError("Benchmark run manifest has an incomplete scientific contract")
    contract_fingerprint = run_manifest.get("run_fingerprint_sha256")
    if contract_fingerprint != _canonical_sha256(contract):
        raise RuntimeError("Benchmark run manifest scientific fingerprint is invalid")
    integration_commit = runtime.get("integration_commit")
    integration_dirty = runtime.get("integration_dirty")
    tree_sha256 = runtime.get("integration_tree_sha256")
    if not isinstance(integration_commit, str) or not integration_commit:
        raise RuntimeError("Benchmark run has no integration commit provenance")
    if integration_dirty is not False:
        raise RuntimeError("Release stages must be benchmarked from a clean integration worktree")
    # The tree sha is recorded for provenance; it is NOT compared against the
    # current tree here - code may legitimately evolve between generation and
    # stage completion (e.g. judge-fallback or reporting changes). Cross-run
    # consistency is enforced by _merge_shared_run_contract instead.
    return {
        "benchmark": dict(benchmark),
        "models": {
            "generator": models.get("generator"),
            "embedding_model": models.get("embedding_model"),
        },
        "dataset_provenance": runtime.get("dataset_provenance"),
        "bailian_region": runtime.get("bailian_region"),
        "integration_tree_sha256": tree_sha256,
        "integration_dirty": integration_dirty,
    }


def _merge_shared_run_contract(
    shared: dict[str, Any] | None,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    if shared is None:
        return candidate
    left_dataset = shared.get("dataset_provenance")
    right_dataset = candidate.get("dataset_provenance")
    left_common = {key: value for key, value in shared.items() if key != "dataset_provenance"}
    right_common = {
        key: value for key, value in candidate.items() if key != "dataset_provenance"
    }
    if left_common != right_common:
        raise RuntimeError(
            "Stage experiments do not share one model, prompt, region, and code contract"
        )
    if left_dataset and right_dataset and left_dataset != right_dataset:
        raise RuntimeError("Stage retrieval experiments do not share one dataset contract")
    return {**shared, "dataset_provenance": left_dataset or right_dataset}


def stage_manifest_path(output_root: Path, stage: str) -> Path:
    return output_root / stage / "stage-completion.json"


def _verify_artifact(record: Mapping[str, Any], *, label: str) -> Path:
    raw_path = record.get("path")
    expected = record.get("sha256")
    if not isinstance(raw_path, str) or not isinstance(expected, str):
        raise RuntimeError(f"Stage completion has an invalid artifact record for {label}")
    path = _resolve_artifact_path(raw_path)
    if not path.is_file():
        raise RuntimeError(f"Stage prerequisite artifact is missing for {label}: {path}")
    actual = file_sha256(path)
    if actual != expected:
        raise RuntimeError(f"Stage prerequisite artifact changed for {label}: {path}")
    return path


def validate_stage_completion(
    stage: str,
    *,
    limit: int,
    experiments: Sequence[str],
    output_root: Path,
) -> dict[str, Any]:
    """Fail closed unless a stage and all artifacts in its scientific record are intact."""

    path = stage_manifest_path(output_root, stage)
    if not path.is_file():
        raise RuntimeError(
            f"The {stage!r} stage is not complete; run "
            f"python -m rag_benchmark.run_all --stage {stage} first"
        )
    value = read_json(path)
    if not isinstance(value, dict):
        raise RuntimeError(f"Invalid stage completion manifest: {path}")
    if (
        value.get("status") != "completed"
        or value.get("stage") != stage
        or value.get("limit") != limit
        or value.get("experiments") != list(experiments)
    ):
        raise RuntimeError(f"Stage completion contract does not match {stage!r}: {path}")
    current_contract = _current_shared_contract()
    recorded_config_fingerprint = value.get("config_contract_fingerprint_sha256")
    if isinstance(recorded_config_fingerprint, str):
        # Config-only comparison: code evolution between stages is accepted.
        if recorded_config_fingerprint != _config_contract_fingerprint(current_contract):
            raise RuntimeError(
                f"Stage prerequisite {stage!r} was produced by a different model, "
                "benchmark, dataset lock, or configuration; rerun the stage"
            )
    elif value.get("current_contract_fingerprint_sha256") != _canonical_sha256(current_contract):
        # Legacy record without the config fingerprint: strict comparison.
        raise RuntimeError(
            f"Stage prerequisite {stage!r} was produced by different code, model, "
            "benchmark, dataset lock, or configuration; rerun the stage"
        )
    report_artifacts = (value.get("artifacts") or {}).get("report")
    if not isinstance(report_artifacts, Mapping):
        raise RuntimeError(f"Stage completion has no report artifact records: {path}")
    for label, record in report_artifacts.items():
        _verify_artifact(record, label=f"report.{label}")
    prerequisite = value.get("prerequisite")
    if isinstance(prerequisite, Mapping):
        _verify_artifact(prerequisite.get("manifest_artifact", {}), label="prerequisite.manifest")

    benchmark = value.get("benchmark")
    if not isinstance(benchmark, Mapping) or set(benchmark) != set(experiments):
        raise RuntimeError(f"Stage completion is missing benchmark experiments: {path}")
    for experiment in experiments:
        item = benchmark[experiment]
        if not isinstance(item, Mapping) or item.get("successful_records") != limit:
            raise RuntimeError(
                f"Stage completion has an incomplete {experiment!r} benchmark: {path}"
            )
        result_record = item.get("result_artifact")
        if not isinstance(result_record, Mapping):
            raise RuntimeError(f"Stage completion has no result artifact for {experiment!r}")
        result_path = _verify_artifact(result_record, label=f"benchmark.{experiment}.result")
        run_manifest_record = item.get("run_manifest_artifact")
        if not isinstance(run_manifest_record, Mapping):
            raise RuntimeError(f"Stage completion has no run manifest for {experiment!r}")
        run_manifest_path = _verify_artifact(
            run_manifest_record,
            label=f"benchmark.{experiment}.run_manifest",
        )
        run_manifest = read_json(run_manifest_path)
        if (
            not isinstance(run_manifest, Mapping)
            or run_manifest.get("status") != "completed"
            or run_manifest.get("run_fingerprint_sha256")
            != item.get("run_fingerprint_sha256")
        ):
            raise RuntimeError(f"Benchmark run contract no longer matches {experiment!r}")
        rows = latest_jsonl_by_key(result_path)
        successful = sum(row.get("status", "ok") == "ok" for row in rows.values())
        if len(rows) != limit or successful != limit:
            raise RuntimeError(
                f"Stage result rows no longer satisfy {experiment!r}: "
                f"expected {limit} successful unique rows, found {successful}/{len(rows)}"
            )
    evaluation = value.get("evaluation")
    if not isinstance(evaluation, Mapping) or set(evaluation) != set(experiments):
        raise RuntimeError(f"Stage completion is missing evaluation experiments: {path}")
    for experiment in experiments:
        item = evaluation[experiment]
        if not isinstance(item, Mapping) or not isinstance(item.get("artifacts"), Mapping):
            raise RuntimeError(f"Stage completion has no evaluation artifacts for {experiment!r}")
        for label, record in item["artifacts"].items():
            _verify_artifact(record, label=f"evaluation.{experiment}.{label}")
    return value


def _evaluation_artifacts(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    artifacts: dict[str, Any] = {"retrieval": _artifact(str(evaluation["retrieval_artifact"]))}
    ragchecker = evaluation.get("ragchecker")
    if not isinstance(ragchecker, Mapping):
        raise RuntimeError("A complete stage requires a successful RAGChecker evaluation")
    artifacts["ragchecker"] = _artifact(str(ragchecker["artifact"]))
    artifacts["ragchecker_metadata"] = _artifact(str(ragchecker["metadata_artifact"]))
    stability = ragchecker.get("stability_artifact")
    if stability:
        artifacts["judge_stability"] = _artifact(str(stability))
    return artifacts


def _contains_measurement(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, Mapping):
        return any(_contains_measurement(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_measurement(item) for item in value)
    return False


def _report_artifacts(report: Mapping[str, Any]) -> dict[str, Any]:
    artifacts: dict[str, Any] = {
        name: _artifact(str(report[name]))
        for name in ("report", "summary", "results", "bad_cases")
    }
    figures = report.get("figures")
    if not isinstance(figures, Mapping) or not figures:
        raise RuntimeError("A complete stage report must contain generated figures")
    artifacts.update(
        {f"figure.{name}": _artifact(str(path)) for name, path in figures.items()}
    )
    canonical = report.get("canonical")
    if isinstance(canonical, Mapping):
        canonical_figures = canonical.get("figures")
        if not isinstance(canonical_figures, Mapping) or not canonical_figures:
            raise RuntimeError("Canonical report bundle has no generated figures")
        artifacts.update(
            {
                f"canonical.{name}": _artifact(str(canonical[name]))
                for name in ("report", "summary", "results", "bad_cases")
            }
        )
        artifacts.update(
            {
                f"canonical.figure.{name}": _artifact(str(path))
                for name, path in canonical_figures.items()
            }
        )
    return artifacts


def validate_stage_scientific_contract(
    stage: str,
    *,
    limit: int,
    experiments: Sequence[str],
    output_root: Path,
    result_paths: Mapping[str, Path],
    prerequisite: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate all run contracts before evaluation or canonical publication."""

    if set(result_paths) != set(experiments):
        raise RuntimeError("Cannot validate a stage with missing benchmark experiments")
    shared_run_contract: dict[str, Any] | None = None
    for experiment in experiments:
        result_path = result_paths[experiment]
        run_manifest_path = result_path.with_suffix(".manifest.json")
        run_manifest = read_json(run_manifest_path)
        if not isinstance(run_manifest, Mapping) or run_manifest.get("status") != "completed":
            raise RuntimeError(f"Benchmark run manifest is not complete: {run_manifest_path}")
        shared_run_contract = _merge_shared_run_contract(
            shared_run_contract,
            _shared_contract_from_run(run_manifest),
        )
        rows = latest_jsonl_by_key(result_path)
        successful = sum(row.get("status", "ok") == "ok" for row in rows.values())
        if len(rows) != limit or successful != limit:
            raise RuntimeError(
                f"Cannot validate {stage}: {experiment} has {successful}/{len(rows)} "
                f"successful/unique rows, expected {limit}"
            )
    if shared_run_contract is None:
        raise RuntimeError("Cannot validate an empty stage scientific contract")
    if prerequisite is not None:
        prerequisite_contract = prerequisite.get("shared_run_contract")
        if isinstance(prerequisite_contract, Mapping):
            # Config-only comparison: code evolution between the prerequisite
            # stage and this stage is accepted; model/prompt/dataset/region
            # contracts must still match exactly.
            prerequisite_config = _canonical_sha256(
                _run_contract_config(dict(prerequisite_contract))
            )
            current_config = _canonical_sha256(_run_contract_config(shared_run_contract))
            mismatch = prerequisite_config != current_config
        else:
            mismatch = prerequisite.get("shared_run_contract_fingerprint_sha256") != (
                _canonical_sha256(shared_run_contract)
            )
        if mismatch:
            raise RuntimeError(
                "Current stage model, prompt, dataset, or region contract differs "
                "from its prerequisite stage"
            )
    return shared_run_contract


def write_stage_completion(
    stage: str,
    *,
    limit: int,
    experiments: Sequence[str],
    output_root: Path,
    result_paths: Mapping[str, Path],
    evaluations: Mapping[str, Mapping[str, Any]],
    report: Mapping[str, Any],
    approved_budget_cny: float | None,
    prerequisite: Mapping[str, Any] | None,
) -> Path:
    """Write the final marker only after benchmark, RAGChecker, and report succeeded."""

    if set(result_paths) != set(experiments) or set(evaluations) != set(experiments):
        raise RuntimeError("Cannot complete a stage with missing experiments or evaluations")
    if report.get("experiment_count") != len(experiments):
        raise RuntimeError("Generated report experiment count does not match the stage")
    shared_run_contract = validate_stage_scientific_contract(
        stage,
        limit=limit,
        experiments=experiments,
        output_root=output_root,
        result_paths=result_paths,
        prerequisite=prerequisite,
    )
    benchmark: dict[str, Any] = {}
    evaluation_records: dict[str, Any] = {}
    for experiment in experiments:
        result_path = result_paths[experiment]
        run_manifest_path = result_path.with_suffix(".manifest.json")
        run_manifest = read_json(run_manifest_path)
        if not isinstance(run_manifest, Mapping) or run_manifest.get("status") != "completed":
            raise RuntimeError(f"Benchmark run manifest is not complete: {run_manifest_path}")
        rows = latest_jsonl_by_key(result_path)
        successful = sum(row.get("status", "ok") == "ok" for row in rows.values())
        if len(rows) != limit or successful != limit:
            raise RuntimeError(
                f"Cannot complete {stage}: {experiment} has {successful}/{len(rows)} "
                f"successful/unique rows, expected {limit}"
            )
        result_artifact = _artifact(result_path)
        run_manifest_artifact = _artifact(run_manifest_path)
        benchmark[experiment] = {
            "record_count": len(rows),
            "successful_records": successful,
            "run_fingerprint_sha256": run_manifest.get("run_fingerprint_sha256"),
            "result_artifact": result_artifact,
            "run_manifest_artifact": run_manifest_artifact,
        }

        evaluation = evaluations[experiment]
        if evaluation.get("records") != limit:
            raise RuntimeError(f"Evaluation for {experiment!r} did not cover all {limit} rows")
        ragchecker_summary = evaluation.get("ragchecker")
        if not isinstance(ragchecker_summary, Mapping) or not _contains_measurement(
            ragchecker_summary.get("metrics")
        ):
            raise RuntimeError(
                f"RAGChecker evaluation for {experiment!r} contains no measured metric"
            )
        evaluation_records[experiment] = {
            "records": evaluation["records"],
            "artifacts": _evaluation_artifacts(evaluation),
        }

    report_artifacts = _report_artifacts(report)
    report_payload = read_json(_resolve_artifact_path(str(report["results"])))
    if not isinstance(report_payload, Mapping):
        raise RuntimeError("Generated report results artifact is not a JSON object")
    report_experiments = report_payload.get("experiments")
    if not isinstance(report_experiments, Mapping) or set(report_experiments) != set(experiments):
        raise RuntimeError("Generated report does not contain the complete stage experiment set")
    incomplete_report_experiments = [
        experiment
        for experiment in experiments
        if not isinstance(report_experiments[experiment], Mapping)
        or report_experiments[experiment].get("status") != "complete"
        or not isinstance(report_experiments[experiment].get("ragchecker"), Mapping)
        or report_experiments[experiment]["ragchecker"].get("status") != "ok"
    ]
    if incomplete_report_experiments:
        raise RuntimeError(
            "Generated report contains incomplete experiment summaries: "
            + ", ".join(incomplete_report_experiments)
        )
    metrics = {
        experiment: {
            "answer_quality": report_experiments[experiment].get("answer_quality"),
            "retrieval": report_experiments[experiment].get("retrieval"),
            "ragchecker": report_experiments[experiment].get("ragchecker"),
            "latency": report_experiments[experiment].get("latency"),
        }
        for experiment in experiments
    }

    prerequisite_record: dict[str, Any] | None = None
    if prerequisite is not None:
        prerequisite_stage = str(prerequisite["stage"])
        prerequisite_path = stage_manifest_path(output_root, prerequisite_stage)
        prerequisite_record = {
            "stage": prerequisite_stage,
            "manifest_artifact": _artifact(prerequisite_path),
        }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": "benchmark_stage_completion",
        "stage": stage,
        "status": "completed",
        "completed_at": utc_now_iso(),
        "limit": limit,
        "experiments": list(experiments),
        "approved_full_budget_cny": approved_budget_cny,
        "shared_run_contract": shared_run_contract,
        "shared_run_contract_fingerprint_sha256": _canonical_sha256(shared_run_contract),
        "current_contract_fingerprint_sha256": _canonical_sha256(
            _current_shared_contract()
        ),
        "config_contract_fingerprint_sha256": _config_contract_fingerprint(
            _current_shared_contract()
        ),
        "prerequisite": prerequisite_record,
        "benchmark": benchmark,
        "evaluation": evaluation_records,
        "report": dict(report),
        "metrics": metrics,
        "artifacts": {"report": report_artifacts},
    }
    destination = stage_manifest_path(output_root, stage)
    atomic_write_json(destination, manifest)
    return destination


def _preflight_full_configuration() -> None:
    load_local_env()
    require_secret("DASHSCOPE_API_KEY")
    require_secret("RAGFLOW_API_KEY")
    e3 = load_yaml("configs/e3_reranker.yaml")
    rerank_mode = str((e3.get("retrieval") or {}).get("rerank_mode") or "none")
    if rerank_mode == "ragflow_native" and not os.getenv("RAGFLOW_RERANK_ID", "").strip():
        raise RuntimeError("RAGFLOW_RERANK_ID is required for the full five-experiment run")
    resolve_bailian_endpoints(require=True)
    worker = resolve_eval_python() or ""
    if not worker:
        raise RuntimeError(
            "RAGChecker worker is unavailable; run make install-eval or set RAGCHECKER_PYTHON"
        )
    if not Path(worker).is_file() and shutil.which(worker) is None:
        raise RuntimeError(f"RAGCHECKER_PYTHON does not exist or resolve on PATH: {worker}")


def wait_for_ragflow_health(
    *,
    timeout_seconds: float = 180.0,
    poll_seconds: float = 2.0,
    client_factory: Callable[[], RAGFlowClient] = RAGFlowClient,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_details: dict[str, Any] = {}
    with client_factory() as client:
        while True:
            health = client.health()
            last_details = health.details
            if health.ok:
                return {
                    "ok": True,
                    "latency_ms": health.latency_ms,
                    "details": health.details,
                }
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"RAGFlow did not become healthy within {timeout_seconds:g}s: {last_details}"
                )
            sleep(min(poll_seconds, remaining))


def run_full_pipeline(*, cli_approved: bool, output_root: Path) -> dict[str, Any]:
    """Run the full, paid path with approval and prerequisite checks before import."""

    # These checks must precede Compose/import: ingestion itself can incur embedding cost.
    load_local_env()
    approved_budget = require_full_benchmark_approval(cli_approved=cli_approved)
    from rag_benchmark.run_all import STAGES
    from rag_benchmark.run_all import main as run_stage

    small_limit, small_experiments = STAGES["small"]
    validate_stage_completion(
        "small",
        limit=small_limit,
        experiments=small_experiments,
        output_root=output_root,
    )
    _preflight_full_configuration()

    environment = environment_check()
    if not environment.get("ready"):
        failed_checks = [
            name
            for name, check in (environment.get("checks") or {}).items()
            if isinstance(check, Mapping) and not check.get("ok")
        ]
        raise RuntimeError(
            "Strict environment check failed before full execution: "
            + ", ".join(failed_checks or ["unknown check"])
        )

    final_integrity: dict[str, Any] | None = None
    final_secrets: dict[str, Any] | None = None
    primary_error: BaseException | None = None
    stage_status: int | None = None
    health: dict[str, Any] | None = None
    try:
        compose("up")
        health = wait_for_ragflow_health()
        from rag_benchmark.ingestion.importer import main as import_corpus

        if import_corpus([]) != 0:
            raise RuntimeError("Corpus import did not complete successfully")
        stage_status = run_stage(
            [
                "--stage",
                "full",
                "--require-full-approval",
                "--output-root",
                str(output_root),
            ]
        )
        if stage_status != 0:
            raise RuntimeError(f"Full benchmark stage failed with status {stage_status}")
    except BaseException as exc:
        primary_error = exc
    finally:
        final_integrity = integrity()
        final_secrets = secret_scan()

    if primary_error is not None:
        raise primary_error
    if not final_integrity["all_clean_and_locked"]:
        raise RuntimeError("Final upstream integrity check failed")
    if final_secrets["finding_count"]:
        raise RuntimeError("Final secret scan found potential credentials")
    return {
        "status": "completed",
        "approved_full_budget_cny": approved_budget,
        "health": health,
        "stage_status": stage_status,
        "upstream_integrity": final_integrity,
        "secret_scan": final_secrets,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the approved one-command full pipeline")
    parser.add_argument("--require-full-approval", action="store_true")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args(argv)
    output = run_full_pipeline(
        cli_approved=args.require_full_approval,
        output_root=args.output_root,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "run_full_pipeline",
    "stage_manifest_path",
    "validate_stage_completion",
    "validate_stage_scientific_contract",
    "wait_for_ragflow_health",
    "write_stage_completion",
]
