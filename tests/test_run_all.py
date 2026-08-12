from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from rag_benchmark.benchmark.runner import integration_tree_sha256
from rag_benchmark.io import append_jsonl, atomic_write_json
from rag_benchmark.pipeline import (
    run_full_pipeline,
    validate_stage_completion,
    validate_stage_scientific_contract,
    write_stage_completion,
)


def _completed_artifacts(
    tmp_path: Path,
    *,
    stage: str = "smoke",
    experiment: str = "e2_hybrid",
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    result_path = tmp_path / "results" / stage / f"{experiment}.jsonl"
    append_jsonl(
        result_path,
        {
            "id": "query-1",
            "status": "ok",
            "experiment": experiment,
            "response": "answer",
        },
    )
    contract = {
                "benchmark": {
                    "generator": {"prompt_version": "v1"},
                    "context": {"max_chunks": 8},
                },
                "models": {
                    "generator": {"model": "qwen3-8b"},
                    "embedding_model": "embedding@test",
                    "reranker": None,
                },
                "runtime": {
                    "dataset_provenance": (
                        {}
                        if experiment in {"e0_closed", "oracle"}
                        else {"documents_sha256": "b" * 64}
                    ),
                    "bailian_region": "cn-beijing",
                    "integration_commit": "c" * 40,
                    "integration_dirty": False,
                    "integration_tree_sha256": integration_tree_sha256(),
                },
            }
    fingerprint = hashlib.sha256(
        json.dumps(
            contract,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    atomic_write_json(
        result_path.with_suffix(".manifest.json"),
        {
            "status": "completed",
            "run_fingerprint_sha256": fingerprint,
            "contract": contract,
        },
    )

    evaluation_dir = tmp_path / "evaluation"
    retrieval = evaluation_dir / f"{experiment}.retrieval.json"
    ragchecker = evaluation_dir / f"{experiment}.ragchecker.json"
    metadata = evaluation_dir / f"{experiment}.ragchecker.metadata.json"
    atomic_write_json(retrieval, {"metrics": {"Hits@4": 1.0}})
    atomic_write_json(ragchecker, {"metrics": {"overall_metrics": {"f1": 100.0}}})
    atomic_write_json(metadata, {"query_count": 1})
    evaluation = {
        "records": 1,
        "retrieval_artifact": str(retrieval),
        "ragchecker": {
            "artifact": str(ragchecker),
            "metadata_artifact": str(metadata),
            "stability_artifact": None,
            "metrics": {"overall_metrics": {"f1": 100.0}},
        },
    }

    report_dir = tmp_path / "reports" / stage
    figure = report_dir / "figures" / "quality.png"
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b"real-png-placeholder")
    report_result = report_dir / "results.json"
    atomic_write_json(
        report_result,
        {
            "experiments": {
                experiment: {
                    "status": "complete",
                    "answer_quality": {"exact_match": 1.0},
                    "retrieval": {"official": {"metrics": {"Hits@4": 1.0}}},
                    "ragchecker": {
                        "status": "ok",
                        "metrics": {"overall_metrics": {"f1": 100.0}},
                    },
                    "latency": {"total": {"p50": 10.0}},
                }
            }
        },
    )
    report_files = {
        "report": report_dir / "final_report.md",
        "summary": report_dir / "summary.csv",
        "bad_cases": report_dir / "bad_cases.json",
    }
    report_files["report"].write_text("# Real report\n", encoding="utf-8")
    report_files["summary"].write_text("experiment,f1\n", encoding="utf-8")
    atomic_write_json(report_files["bad_cases"], {"cases": {}})
    report = {
        **{name: str(path) for name, path in report_files.items()},
        "results": str(report_result),
        "figures": {"quality": str(figure)},
        "experiment_count": 1,
    }
    return result_path, evaluation, report


def test_stage_completion_captures_and_validates_all_artifacts(tmp_path: Path) -> None:
    result_path, evaluation, report = _completed_artifacts(tmp_path)
    output_root = tmp_path / "results"

    manifest_path = write_stage_completion(
        "smoke",
        limit=1,
        experiments=("e2_hybrid",),
        output_root=output_root,
        result_paths={"e2_hybrid": result_path},
        evaluations={"e2_hybrid": evaluation},
        report=report,
        approved_budget_cny=None,
        prerequisite=None,
    )

    completed = validate_stage_completion(
        "smoke",
        limit=1,
        experiments=("e2_hybrid",),
        output_root=output_root,
    )
    assert manifest_path.is_file()
    assert completed["benchmark"]["e2_hybrid"]["successful_records"] == 1
    assert completed["metrics"]["e2_hybrid"]["ragchecker"]["metrics"]
    assert completed["completion_fingerprint_sha256"]


def test_scientific_contract_is_validated_before_report_publication(tmp_path: Path) -> None:
    result_path, _, _ = _completed_artifacts(tmp_path)

    shared = validate_stage_scientific_contract(
        "smoke",
        limit=1,
        experiments=("e2_hybrid",),
        output_root=tmp_path / "results",
        result_paths={"e2_hybrid": result_path},
        prerequisite=None,
    )

    assert shared["models"]["generator"]["model"] == "qwen3-8b"


def test_stage_completion_hashes_canonical_report_bundle(tmp_path: Path) -> None:
    result_path, evaluation, report = _completed_artifacts(tmp_path)
    canonical_dir = tmp_path / "reports" / "canonical"
    canonical_figure = canonical_dir / "figures" / "quality.png"
    canonical_figure.parent.mkdir(parents=True)
    canonical_figure.write_bytes(b"canonical-png")
    canonical: dict[str, Any] = {
        "figures": {"quality": str(canonical_figure)},
        "experiment_count": 1,
    }
    for name, filename in {
        "report": "final_report.md",
        "summary": "summary.csv",
        "results": "results.json",
        "bad_cases": "bad_cases.json",
    }.items():
        path = canonical_dir / filename
        path.write_text("{}", encoding="utf-8")
        canonical[name] = str(path)
    report["canonical"] = canonical

    manifest_path = write_stage_completion(
        "smoke",
        limit=1,
        experiments=("e2_hybrid",),
        output_root=tmp_path / "results",
        result_paths={"e2_hybrid": result_path},
        evaluations={"e2_hybrid": evaluation},
        report=report,
        approved_budget_cny=None,
        prerequisite=None,
    )
    manifest = __import__("json").loads(manifest_path.read_text(encoding="utf-8"))

    assert "canonical" in manifest["artifacts"]["report"]


def test_stage_completion_rejects_artifact_tampering(tmp_path: Path) -> None:
    result_path, evaluation, report = _completed_artifacts(tmp_path)
    output_root = tmp_path / "results"
    write_stage_completion(
        "smoke",
        limit=1,
        experiments=("e2_hybrid",),
        output_root=output_root,
        result_paths={"e2_hybrid": result_path},
        evaluations={"e2_hybrid": evaluation},
        report=report,
        approved_budget_cny=None,
        prerequisite=None,
    )
    append_jsonl(result_path, {"id": "query-2", "status": "ok"})

    with pytest.raises(RuntimeError, match="artifact changed"):
        validate_stage_completion(
            "smoke",
            limit=1,
            experiments=("e2_hybrid",),
            output_root=output_root,
        )


def test_stage_completion_binds_the_prerequisite_manifest(tmp_path: Path) -> None:
    output_root = tmp_path / "results"
    smoke_result, smoke_evaluation, smoke_report = _completed_artifacts(tmp_path)
    smoke = write_stage_completion(
        "smoke",
        limit=1,
        experiments=("e2_hybrid",),
        output_root=output_root,
        result_paths={"e2_hybrid": smoke_result},
        evaluations={"e2_hybrid": smoke_evaluation},
        report=smoke_report,
        approved_budget_cny=None,
        prerequisite=None,
    )
    smoke_value = validate_stage_completion(
        "smoke",
        limit=1,
        experiments=("e2_hybrid",),
        output_root=output_root,
    )

    validation_result, validation_evaluation, validation_report = _completed_artifacts(
        tmp_path,
        stage="validation",
        experiment="e2_hybrid",
    )
    write_stage_completion(
        "validation",
        limit=1,
        experiments=("e2_hybrid",),
        output_root=output_root,
        result_paths={"e2_hybrid": validation_result},
        evaluations={"e2_hybrid": validation_evaluation},
        report=validation_report,
        approved_budget_cny=None,
        prerequisite=smoke_value,
    )
    smoke.write_text(smoke.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="artifact changed"):
        validate_stage_completion(
            "validation",
            limit=1,
            experiments=("e2_hybrid",),
            output_root=output_root,
        )


def test_run_all_checks_prerequisite_before_constructing_a_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag_benchmark.run_all as run_all

    constructed = False

    def forbidden_runner(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        nonlocal constructed
        constructed = True
        raise AssertionError("runner construction should not be reached")

    monkeypatch.setattr(run_all, "create_runner", forbidden_runner)
    monkeypatch.setenv("RAGCHECKER_PYTHON", "worker-python")
    with pytest.raises(RuntimeError, match="smoke"):
        run_all.main(
            [
                "--stage",
                "validation",
                "--output-root",
                str(tmp_path / "results"),
            ]
        )
    assert constructed is False


def test_stage_cli_refuses_partial_completion_modes(tmp_path: Path) -> None:
    import rag_benchmark.run_all as run_all

    with pytest.raises(RuntimeError, match="benchmark, RAGChecker evaluation, and report"):
        run_all.main(
            [
                "--stage",
                "smoke",
                "--output-root",
                str(tmp_path / "results"),
                "--skip-report",
            ]
        )


def test_full_pipeline_requires_approval_before_any_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag_benchmark.pipeline as pipeline

    mutated = False

    def forbidden_compose(action: str) -> None:
        del action
        nonlocal mutated
        mutated = True

    monkeypatch.delenv("FULL_BENCHMARK_APPROVED", raising=False)
    monkeypatch.delenv("FULL_BENCHMARK_BUDGET_CNY", raising=False)
    monkeypatch.setattr(pipeline, "load_local_env", lambda: None)
    monkeypatch.setattr(pipeline, "compose", forbidden_compose)

    with pytest.raises(RuntimeError, match="--require-full-approval"):
        run_full_pipeline(cli_approved=False, output_root=tmp_path / "results")
    assert mutated is False


def test_full_pipeline_orders_checks_import_stage_and_final_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag_benchmark.ingestion.importer as importer
    import rag_benchmark.pipeline as pipeline
    import rag_benchmark.run_all as run_all

    events: list[str] = []
    monkeypatch.setattr(
        pipeline,
        "require_full_benchmark_approval",
        lambda *, cli_approved: events.append("approval") or 80.0,
    )
    monkeypatch.setattr(
        pipeline,
        "validate_stage_completion",
        lambda *args, **kwargs: events.append("small") or {"stage": "small"},
    )
    monkeypatch.setattr(
        pipeline, "_preflight_full_configuration", lambda: events.append("preflight")
    )
    monkeypatch.setattr(
        pipeline,
        "environment_check",
        lambda: events.append("check")
        or {"ready": True, "checks": {}},
    )
    monkeypatch.setattr(pipeline, "compose", lambda action: events.append(action))
    monkeypatch.setattr(
        pipeline,
        "wait_for_ragflow_health",
        lambda: events.append("health") or {"ok": True},
    )
    monkeypatch.setattr(
        importer, "main", lambda argv: events.append("import") or 0
    )
    monkeypatch.setattr(
        run_all, "main", lambda argv: events.append("full") or 0
    )
    monkeypatch.setattr(
        pipeline,
        "integrity",
        lambda: events.append("integrity") or {"all_clean_and_locked": True},
    )
    monkeypatch.setattr(
        pipeline,
        "secret_scan",
        lambda: events.append("secrets") or {"finding_count": 0},
    )

    result = run_full_pipeline(cli_approved=True, output_root=tmp_path / "results")

    assert result["status"] == "completed"
    assert events == [
        "approval",
        "small",
        "preflight",
        "check",
        "up",
        "health",
        "import",
        "full",
        "integrity",
        "secrets",
    ]
