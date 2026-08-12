from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from rag_benchmark.adapters.ragchecker import (
    GENERATOR_METRICS,
    METRIC_GROUPS,
    OVERALL_METRICS,
    RETRIEVER_METRICS,
    parse_ragchecker_metrics,
)
from rag_benchmark.evaluation.ragchecker import evaluate_ragchecker
from rag_benchmark.io import atomic_write_json, read_json


def test_parses_current_v019_metric_groups() -> None:
    parsed = parse_ragchecker_metrics(
        {
            "metrics": {
                "overall_metrics": {"precision": 80.0, "recall": 60.0, "f1": 68.6},
                "retriever_metrics": {"claim_recall": 70.0, "context_precision": 50.0},
                "generator_metrics": {
                    "context_utilization": 65.0,
                    "noise_sensitivity_in_relevant": 10.0,
                    "noise_sensitivity_in_irrelevant": 5.0,
                    "hallucination": 15.0,
                    "self_knowledge": 20.0,
                    "faithfulness": 85.0,
                },
            }
        }
    )
    assert parsed[OVERALL_METRICS] == {"precision": 80.0, "recall": 60.0, "f1": 68.6}
    assert parsed[RETRIEVER_METRICS] == {"claim_recall": 70.0, "context_precision": 50.0}
    assert parsed[GENERATOR_METRICS]["faithfulness"] == 85.0


def test_parses_evidence_backed_pre_v019_group_aliases() -> None:
    parsed = parse_ragchecker_metrics(
        {
            "overall": {"precision": 75, "recall": 50, "f1": 60},
            "retriever": {"claim_recall": 40, "context_precision": 30},
            "generator": {"faithfulness": 90},
        }
    )
    assert parsed[OVERALL_METRICS]["f1"] == 60.0
    assert parsed[RETRIEVER_METRICS]["claim_recall"] == 40.0
    assert parsed[GENERATOR_METRICS]["faithfulness"] == 90.0
    assert parsed[GENERATOR_METRICS]["hallucination"] is None


def test_closed_book_context_metrics_are_explicitly_null() -> None:
    parsed = parse_ragchecker_metrics(
        {
            "overall_metrics": {"precision": 100, "recall": 50, "f1": 66.7},
            # Even a stale artifact cannot leak context metrics into E0.
            "retriever_metrics": {"claim_recall": 99},
        },
        metric_selector=OVERALL_METRICS,
    )
    assert parsed[OVERALL_METRICS]["precision"] == 100.0
    assert all(value is None for value in parsed[RETRIEVER_METRICS].values())
    assert all(value is None for value in parsed[GENERATOR_METRICS].values())


class _FakeWorker:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(
        self,
        input_path: Path,
        output_path: Path,
        config: Any,
        metric_selector: str,
        resume_checkpoint: bool,
    ) -> dict[str, Any]:
        del config, resume_checkpoint
        self.calls += 1
        payload = read_json(input_path)
        selected_groups = (
            (OVERALL_METRICS,)
            if metric_selector == OVERALL_METRICS
            else tuple(METRIC_GROUPS)
        )
        results = []
        for item in payload["results"]:
            enriched = dict(item)
            enriched["metrics"] = {
                metric: 0.5
                for group in selected_groups
                for metric in METRIC_GROUPS[group]
            }
            results.append(enriched)
        atomic_write_json(output_path, {"results": results, "metrics": {}})
        return {
            "judge": {
                "batches": 1,
                "calls": 2,
                "attempts": 2,
                "retries": 0,
                "usage_reported_calls": 2,
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
                "api_latency_ms": 25.0,
            }
        }


def _record(index: int, *, experiment: str = "e2_hybrid") -> dict[str, Any]:
    return {
        "id": f"q-{index}",
        "query": f"Question {index}?",
        "gt_answer": f"Ground truth {index}",
        "response": f"Response {index}",
        "experiment": experiment,
        "status": "ok",
        "retrieved_context": (
            []
            if experiment == "e0_closed"
            else [{"chunk_id": f"c-{index}", "text": f"Context {index}"}]
        ),
    }


def test_high_level_evaluation_checkpoints_and_resumes_shards(tmp_path: Path) -> None:
    worker = _FakeWorker()
    output_path = tmp_path / "hybrid.ragchecker.json"
    records = [_record(index) for index in range(3)]

    first = evaluate_ragchecker(
        records,
        experiment="e2_hybrid",
        output_path=output_path,
        shard_size=2,
        worker_runner=worker,
    )
    assert worker.calls == 2
    assert first["metrics"][OVERALL_METRICS]["f1"] == 50.0
    assert first["metrics"][RETRIEVER_METRICS]["claim_recall"] == 50.0
    assert first["metadata"]["judge"]["input_tokens"] == 40

    second = evaluate_ragchecker(
        records,
        experiment="e2_hybrid",
        output_path=output_path,
        shard_size=2,
        worker_runner=worker,
        resume=True,
    )
    assert worker.calls == 2
    assert second["metadata"]["resumed_shards"] == 2
    assert read_json(output_path)["metrics"] == second["metrics"]


def test_resume_recomputes_shards_when_evaluator_implementation_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag_benchmark.evaluation.ragchecker as ragchecker_module

    worker = _FakeWorker()
    output_path = tmp_path / "implementation.ragchecker.json"
    records = [_record(0)]
    monkeypatch.setattr(ragchecker_module, "_implementation_sha256", lambda: "old-tree")
    evaluate_ragchecker(
        records,
        experiment="e2_hybrid",
        output_path=output_path,
        worker_runner=worker,
    )
    monkeypatch.setattr(ragchecker_module, "_implementation_sha256", lambda: "new-tree")

    result = evaluate_ragchecker(
        records,
        experiment="e2_hybrid",
        output_path=output_path,
        worker_runner=worker,
        resume=True,
    )

    assert worker.calls == 2
    assert result["metadata"]["resumed_shards"] == 0
    assert result["metadata"]["implementation_sha256"] == "new-tree"


def test_closed_book_worker_only_receives_overall_metrics(tmp_path: Path) -> None:
    worker = _FakeWorker()
    result = evaluate_ragchecker(
        [_record(0, experiment="e0_closed")],
        experiment="e0_closed",
        output_path=tmp_path / "closed.ragchecker.json",
        worker_runner=worker,
    )
    assert result["metrics"][OVERALL_METRICS]["f1"] == 50.0
    assert all(value is None for value in result["metrics"][RETRIEVER_METRICS].values())
    assert all(value is None for value in result["metrics"][GENERATOR_METRICS].values())


def test_seeded_judge_stability_repeats_emit_drift_artifact(tmp_path: Path) -> None:
    worker = _FakeWorker()
    result = evaluate_ragchecker(
        [_record(index) for index in range(4)],
        experiment="e2_hybrid",
        output_path=tmp_path / "stability.ragchecker.json",
        worker_runner=worker,
        stability_repeats=2,
        stability_sample_size=2,
        stability_seed=7,
    )

    assert worker.calls == 2  # one main run and one paid repeat
    stability = read_json(result["stability_artifact"])
    assert stability["sample_size"] == 2
    assert stability["repeats"] == 2
    assert len(stability["sample_ids"]) == 2
    assert stability["metric_drift"]["overall_metrics.f1"]["range"] == 0.0
    assert read_json(result["metadata_artifact"])["stability_artifact"] == result[
        "stability_artifact"
    ]


def test_ragchecker_worker_module_has_no_eager_heavy_import() -> None:
    already_imported = "ragchecker" in sys.modules
    from rag_benchmark.evaluation import ragchecker_worker

    assert callable(ragchecker_worker.main)
    if not already_imported:
        assert "ragchecker" not in sys.modules
