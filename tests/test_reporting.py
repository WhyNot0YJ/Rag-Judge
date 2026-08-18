from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import pytest

import rag_benchmark.reporting.report as report_module
from rag_benchmark.io import append_jsonl, atomic_write_json, read_json
from rag_benchmark.reporting.bad_cases import extract_bad_cases
from rag_benchmark.reporting.report import (
    discover_ragchecker_artifacts,
    discover_result_artifacts,
    generate_report,
)


def _record(
    experiment: str,
    query_id: str,
    *,
    response: str | None = "Alpha",
    context_text: str = "Evidence says Alpha is correct.",
    status: str = "ok",
    input_tokens: int | None = 100,
    output_tokens: int | None = 50,
) -> dict[str, Any]:
    closed = experiment == "e0_closed"
    return {
        "id": query_id,
        "query": f"Question {query_id}?",
        "gt_answer": "Alpha",
        "gold_evidence": [
            {
                "fact": "Alpha is correct.",
                "document_id": "doc-alpha",
                "title": "Alpha source",
            }
        ],
        "retrieved_context": (
            [] if closed else [{"rank": 1, "text": context_text, "document_id": "doc-alpha"}]
        ),
        "response": response,
        "experiment": experiment,
        "status": status,
        "question_type": "inference_query",
        "retrieval_latency_ms": None if closed else 10.0,
        "rerank_latency_ms": 4.0 if experiment == "e3_reranker" else None,
        "generation_latency_ms": 20.0 if status == "ok" else None,
        "total_latency_ms": 30.0 if status == "ok" else None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "generator_model": "qwen3-8b",
        "embedding_model": "qwen3.7-text-embedding",
        "rerank_model": "qwen3-rerank" if experiment == "e3_reranker" else None,
        "metadata": {},
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    for record in records:
        append_jsonl(path, record)
    return path


def _ragchecker(
    path: Path,
    experiment: str,
    sample_metrics: dict[str, dict[str, float]],
) -> Path:
    metrics: dict[str, dict[str, float | None]] = {
        "overall_metrics": {"precision": 80.0, "recall": 70.0, "f1": 74.7},
        "retriever_metrics": {"claim_recall": 75.0, "context_precision": 60.0},
        "generator_metrics": {
            "context_utilization": 70.0,
            "noise_sensitivity_in_relevant": 5.0,
            "noise_sensitivity_in_irrelevant": 4.0,
            "hallucination": 10.0,
            "self_knowledge": 20.0,
            "faithfulness": 90.0,
        },
    }
    if experiment == "e0_closed":
        metrics["retriever_metrics"] = {"claim_recall": None, "context_precision": None}
        metrics["generator_metrics"] = {name: None for name in metrics["generator_metrics"]}
    atomic_write_json(
        path,
        {
            "results": [
                {"query_id": query_id, "metrics": values} for query_id, values in sample_metrics.items()
            ],
            "metrics": metrics,
        },
    )
    stability_path = path.with_name(f"{path.stem}.stability.json")
    atomic_write_json(
        stability_path,
        {
            "sample_size": len(sample_metrics),
            "repeats": 2,
            "metric_drift": {"overall_metrics.f1": {"range": 0.0}},
            "judge": {"model": "qwen3.7-plus", "temperature": 0.0},
        },
    )
    atomic_write_json(
        path.with_name(f"{path.stem}.metadata.json"),
        {
            "experiment": experiment,
            "query_count": len(sample_metrics),
            "stability_artifact": str(stability_path.resolve()),
            "judge": {
                "model": "qwen3.7-plus",
                "calls": len(sample_metrics) * 2,
                "input_tokens": len(sample_metrics) * 1000,
                "output_tokens": len(sample_metrics) * 100,
                "total_tokens": len(sample_metrics) * 1100,
                "evaluation_latency_ms": len(sample_metrics) * 200.0,
            },
        },
    )
    return path


def test_generates_all_required_report_artifacts_from_real_values(tmp_path: Path) -> None:
    result_path = _write_jsonl(
        tmp_path / "e1.jsonl",
        [
            _record("e1_vector", "q-1"),
            _record("e1_vector", "q-2", response="Beta", context_text="Unrelated passage."),
        ],
    )
    ragchecker_path = _ragchecker(
        tmp_path / "e1.ragchecker.json",
        "e1_vector",
        {
            "q-1": {"f1": 1.0, "hallucination": 0.0},
            "q-2": {"f1": 0.0, "hallucination": 0.5},
        },
    )
    stability_path = tmp_path / "e1.ragchecker.stability.json"
    atomic_write_json(
        stability_path,
        {
            "sample_size": 2,
            "repeats": 2,
            "metric_drift": {"overall_metrics.f1": {"range": 1.5}},
            "judge": {"model": "qwen3.7-plus", "temperature": 0.0},
        },
    )
    metadata_path = ragchecker_path.with_name(f"{ragchecker_path.stem}.metadata.json")
    ragchecker_metadata = read_json(metadata_path)
    ragchecker_metadata["stability_artifact"] = str(stability_path)
    atomic_write_json(metadata_path, ragchecker_metadata)
    output_dir = tmp_path / "reports"

    generated = generate_report(
        {"e1_vector": result_path},
        ragchecker_artifacts={"e1_vector": ragchecker_path},
        output_dir=output_dir,
        pricing_path=Path("configs/pricing.yaml"),
        region="cn-beijing",
    )

    assert generated["experiment_count"] == 1
    assert (output_dir / "final_report.md").is_file()
    assert (output_dir / "summary.csv").is_file()
    assert (output_dir / "results.json").is_file()
    assert (output_dir / "bad_cases.json").is_file()
    for name in (
        "retrieval_metrics_comparison.png",
        "answer_quality_comparison.png",
        "closed_real_oracle_comparison.png",
        "latency_comparison.png",
    ):
        assert (output_dir / "figures" / name).stat().st_size > 0
    assert not (output_dir / "figures" / "cost_comparison.png").exists()

    report = read_json(output_dir / "results.json")
    summary = report["experiments"]["e1_vector"]
    assert math.isclose(summary["retrieval"]["official"]["metrics"]["Hits@4"], 0.5)
    assert math.isclose(summary["retrieval"]["official"]["metrics"]["MRR@10"], 0.5)
    assert math.isclose(summary["answer_quality"]["exact_match"], 0.5)
    assert summary["ragchecker"]["metrics"]["overall_metrics"]["f1"] == 74.7
    assert summary["ragchecker"]["stability"]["metric_drift"]["overall_metrics.f1"]["range"] == 1.5
    assert summary["latency"]["total"]["p99"] is None
    assert summary["cost"]["complete"] is False
    markdown = (output_dir / "final_report.md").read_text(encoding="utf-8")
    assert "Missing measurements are reported as `N/A`" in markdown
    with (output_dir / "summary.csv").open("r", encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert math.isclose(float(row["hits_at_4"]), 0.5)
    assert row["total_latency_p99_ms"] == ""


def test_bad_cases_require_evidence_backed_metrics_for_types_a_to_e(tmp_path: Path) -> None:
    records = {
        "e0_closed": [_record("e0_closed", "q-1"), _record("e0_closed", "q-2")],
        "e1_vector": [
            _record("e1_vector", "q-1", response="Wrong but supported"),
            _record("e1_vector", "q-2", response="Wrong", context_text="No matching fact."),
        ],
        "oracle": [
            _record("oracle", "q-1"),
            _record("oracle", "q-2", response="Wrong oracle answer"),
        ],
    }
    ragchecker_payloads = {
        "e0_closed": {
            "results": [
                {"query_id": "q-1", "metrics": {"f1": 1.0}},
                {"query_id": "q-2", "metrics": {"f1": 0.0}},
            ]
        },
        "e1_vector": {
            "results": [
                {"query_id": "q-1", "metrics": {"f1": 0.5, "hallucination": 0.25}},
                {"query_id": "q-2", "metrics": {"f1": 0.0, "hallucination": 0.0}},
            ]
        },
        "oracle": {
            "results": [
                {"query_id": "q-1", "metrics": {"f1": 1.0}},
                {"query_id": "q-2", "metrics": {"f1": 0.5}},
            ]
        },
    }

    bad_cases = extract_bad_cases(records, ragchecker_payloads, max_per_type=3)

    assert bad_cases["counts"] == {"A": 1, "B": 1, "C": 1, "D": 1, "E": 1}
    assert all(value["available"] for value in bad_cases["availability"].values())
    assert bad_cases["cases"]["A"][0]["id"] == "q-2"
    assert bad_cases["cases"]["B"][0]["id"] == "q-1"
    assert bad_cases["cases"]["C"][0]["metrics"]["ragchecker_hallucination"] == 0.25
    assert bad_cases["cases"]["D"][0]["experiment"] == "oracle"
    assert bad_cases["cases"]["E"][0]["related"]["closed_experiment"] == "e0_closed"


def test_missing_judge_metrics_do_not_create_semantic_bad_cases() -> None:
    records = {
        "e1_vector": [_record("e1_vector", "q-1", response="Paraphrase", context_text="Alpha is correct.")]
    }

    bad_cases = extract_bad_cases(records, {"e1_vector": None})

    assert bad_cases["availability"]["A"]["available"] is True
    assert bad_cases["availability"]["B"]["available"] is False
    assert bad_cases["availability"]["C"]["available"] is False
    assert bad_cases["counts"]["B"] == 0
    assert bad_cases["counts"]["C"] == 0


def test_failed_and_missing_inputs_generate_partial_report_without_fake_zero(tmp_path: Path) -> None:
    failed_path = _write_jsonl(
        tmp_path / "failed.jsonl",
        [
            _record(
                "e2_hybrid",
                "q-failed",
                response=None,
                status="failed",
                input_tokens=None,
                output_tokens=None,
            )
        ],
    )
    output_dir = tmp_path / "partial"

    generate_report(
        {
            "e2_hybrid": failed_path,
            "e3_reranker": tmp_path / "does-not-exist.jsonl",
        },
        output_dir=output_dir,
        pricing_path=None,
    )

    result = read_json(output_dir / "results.json")
    hybrid = result["experiments"]["e2_hybrid"]
    missing = result["experiments"]["e3_reranker"]
    assert hybrid["answer_quality"] == {
        "sample_count": 0,
        "exact_match": None,
        "token_f1": None,
    }
    assert hybrid["retrieval"]["status"] == "no_successful_records"
    assert hybrid["ragchecker"]["status"] == "missing"
    assert missing["status"] == "empty"
    assert missing["input_errors"]


def test_cost_chart_requires_and_uses_complete_component_telemetry(tmp_path: Path) -> None:
    result_path = _write_jsonl(tmp_path / "closed.jsonl", [_record("e0_closed", "q-1")])
    ragchecker_path = _ragchecker(
        tmp_path / "closed.ragchecker.json",
        "e0_closed",
        {"q-1": {"f1": 1.0}},
    )
    output_dir = tmp_path / "complete-cost"

    generate_report(
        {"e0_closed": result_path},
        ragchecker_artifacts={"e0_closed": ragchecker_path},
        output_dir=output_dir,
        pricing_path=Path("configs/pricing.yaml"),
        region="cn-beijing",
    )

    result = read_json(output_dir / "results.json")
    cost = result["experiments"]["e0_closed"]["cost"]
    assert cost["complete"] is True
    assert math.isclose(cost["estimated_total"], 0.00295)
    assert (output_dir / "figures" / "cost_comparison.png").stat().st_size > 0


def test_discovery_refuses_to_mix_stages_for_the_same_experiment(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "smoke/e1.jsonl", [_record("e1_vector", "q-1")])
    _write_jsonl(tmp_path / "small/e1.jsonl", [_record("e1_vector", "q-2")])

    with pytest.raises(RuntimeError, match="Ambiguous artifacts"):
        discover_result_artifacts(tmp_path)


def test_ragchecker_discovery_refuses_ambiguous_stages(tmp_path: Path) -> None:
    first = _ragchecker(
        tmp_path / "smoke/e1.ragchecker.json",
        "e1_vector",
        {"q-1": {"f1": 1.0}},
    )
    second = _ragchecker(
        tmp_path / "small/e1.ragchecker.json",
        "e1_vector",
        {"q-2": {"f1": 1.0}},
    )
    assert first != second

    with pytest.raises(RuntimeError, match="Ambiguous RAGChecker artifacts"):
        discover_ragchecker_artifacts(tmp_path)


def test_discovery_refuses_unique_experiments_from_different_run_directories(
    tmp_path: Path,
) -> None:
    _write_jsonl(tmp_path / "smoke/e2.jsonl", [_record("e2_hybrid", "q-1")])
    _write_jsonl(tmp_path / "small/e1.jsonl", [_record("e1_vector", "q-1")])

    with pytest.raises(RuntimeError, match="multiple stage/run directories"):
        discover_result_artifacts(tmp_path)


def test_empty_report_input_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="No non-empty benchmark artifacts"):
        generate_report({}, output_dir=tmp_path / "reports", pricing_path=None)


def test_strict_report_validates_release_and_writes_portable_canonical_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result_path = _write_jsonl(tmp_path / "run/e1.jsonl", [_record("e1_vector", "q-1")])
    ragchecker_path = _ragchecker(
        tmp_path / "run/ragchecker/e1.ragchecker.json",
        "e1_vector",
        {"q-1": {"f1": 1.0}},
    )
    monkeypatch.setattr(
        report_module,
        "_current_dataset_validation",
        lambda: {
            "status": "pass",
            "valid": True,
            "official_complete": True,
            "queries": {"count": 2556, "question_types": {"inference_query": 2556}},
            "documents": {"count": 609},
            "evidence": {"count": 6084},
        },
    )
    monkeypatch.setattr(
        report_module,
        "_current_upstream_integrity",
        lambda: {
            "status": "pass",
            "all_clean_and_locked": True,
            "repositories": {
                name: {
                    "expected_commit": f"{name}-sha",
                    "actual_commit": f"{name}-sha",
                    "locked": True,
                    "clean": True,
                    "modified": False,
                }
                for name in ("ragflow", "multihop_rag", "ragchecker")
            },
        },
    )

    output = generate_report(
        {"e1_vector": result_path},
        ragchecker_artifacts={"e1_vector": ragchecker_path},
        output_dir=tmp_path / "reports/run",
        pricing_path=None,
        strict=True,
        expected_experiments=("e1_vector",),
        expected_count=1,
        canonical_output_dir=tmp_path / "reports/canonical",
    )

    assert output["canonical"]["experiment_count"] == 1
    canonical_json = tmp_path / "reports/canonical/results.json"
    payload_text = canonical_json.read_text(encoding="utf-8")
    assert str(tmp_path.resolve()) not in payload_text
    payload = read_json(canonical_json)
    assert payload["release_validated"] is True
    assert payload["context"]["dataset_validation"]["status"] == "pass"
    markdown = (tmp_path / "reports/canonical/final_report.md").read_text(encoding="utf-8")
    assert "RAGFlow upstream modified: NO" in markdown
    assert "MultiHop-RAG upstream modified: NO" in markdown
    assert "RAGChecker upstream modified: NO" in markdown


def test_strict_report_rejects_incomplete_ragchecker_query_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result_path = _write_jsonl(
        tmp_path / "run/e1.jsonl",
        [_record("e1_vector", "q-1"), _record("e1_vector", "q-2")],
    )
    ragchecker_path = _ragchecker(
        tmp_path / "run/ragchecker/e1.ragchecker.json",
        "e1_vector",
        {"q-1": {"f1": 1.0}},
    )
    monkeypatch.setattr(
        report_module,
        "_current_dataset_validation",
        lambda: {"valid": True, "official_complete": True},
    )
    monkeypatch.setattr(
        report_module,
        "_current_upstream_integrity",
        lambda: {"all_clean_and_locked": True, "repositories": {}},
    )

    with pytest.raises(RuntimeError, match="expected 2 RAGChecker rows"):
        generate_report(
            {"e1_vector": result_path},
            ragchecker_artifacts={"e1_vector": ragchecker_path},
            output_dir=tmp_path / "reports",
            pricing_path=None,
            strict=True,
            expected_experiments=("e1_vector",),
            expected_count=2,
        )
    assert not (tmp_path / "reports/results.json").exists()


def test_report_main_loads_local_env_before_region_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def load_env() -> None:
        monkeypatch.setenv("BAILIAN_REGION", "cn-beijing")

    def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"experiment_count": 1}

    monkeypatch.delenv("BAILIAN_REGION", raising=False)
    monkeypatch.setattr(report_module, "load_local_env", load_env)
    monkeypatch.setattr(report_module, "discover_result_artifacts", lambda *args, **kwargs: {})
    monkeypatch.setattr(report_module, "discover_ragchecker_artifacts", lambda *args, **kwargs: {})
    monkeypatch.setattr(report_module, "generate_report", generate)

    report_module.main(
        ["--results-dir", str(tmp_path / "run"), "--output-dir", str(tmp_path / "reports")]
    )

    assert captured["region"] == "cn-beijing"


def test_strict_gate_accepts_mixed_judge_models() -> None:
    """Judge fallback may switch models mid-stage; provenance is still required."""
    from rag_benchmark.adapters.ragchecker import METRIC_GROUPS
    from rag_benchmark.reporting.report import _strict_release_errors

    metrics = {
        group: {metric: 1.0 for metric in metric_names}
        for group, metric_names in METRIC_GROUPS.items()
    }

    def _summary(experiment: str, judge_model: str) -> dict[str, Any]:
        return {
            "input_errors": [],
            "failed_records": 0,
            "successful_records": 1,
            "ragchecker": {
                "status": "ok",
                "errors": [],
                "query_count": 1,
                "stability": {"status": "ok"},
                "metrics": metrics,
                "metadata": {
                    "experiment": experiment,
                    "query_count": 1,
                    "judge": {"model": judge_model},
                },
            },
        }

    experiments = {
        "e0_closed": _summary("e0_closed", "qwen3.8-max"),
        "e1_vector": _summary("e1_vector", "glm-5.2"),
    }
    records_by_experiment = {
        experiment: [
            {
                "experiment": experiment,
                "id": "q-1",
                "status": "ok",
                "generator_model": "qwen3:4b-instruct",
                "embedding_model": "qwen3-embedding:0.6b",
            }
        ]
        for experiment in experiments
    }
    payloads = {
        experiment: {"results": [{"query_id": "q-1"}]} for experiment in experiments
    }
    context = {
        "dataset_validation": {"valid": True, "official_complete": True},
        "upstream_integrity": {"all_clean_and_locked": True},
    }

    errors = _strict_release_errors(
        experiments,
        records_by_experiment,
        payloads,
        context,
        expected_experiments=("e0_closed", "e1_vector"),
        expected_count=1,
    )

    assert errors == []
