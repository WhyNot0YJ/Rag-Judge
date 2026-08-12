from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_benchmark.adapters.ragchecker import (
    GENERATOR_METRICS,
    OVERALL_METRICS,
    RETRIEVER_METRICS,
)
from rag_benchmark.evaluation.ragchecker import (
    RAGCheckerWorkerConfig,
    evaluate_ragchecker,
)

pytestmark = pytest.mark.integration


def test_ragchecker_smoke_uses_the_live_bailian_judge(
    tmp_path: Path,
    ragchecker_python: Path,
) -> None:
    output_path = tmp_path / "ragchecker-smoke.json"
    record = {
        "id": "ragchecker-live-smoke",
        "query": "What is the capital of France?",
        "gt_answer": "Paris is the capital of France.",
        "response": "Paris is the capital of France.",
        "retrieved_context": [],
        "experiment": "e0_closed",
        "status": "ok",
    }
    config = RAGCheckerWorkerConfig(
        max_completion_tokens=256,
        batch_size_extractor=1,
        batch_size_checker=1,
        joint_check_num=1,
        max_workers=1,
        max_retries=1,
        backoff_initial_seconds=0.25,
        backoff_max_seconds=0.25,
    )

    evaluation = evaluate_ragchecker(
        [record],
        experiment="e0_closed",
        output_path=output_path,
        shard_size=1,
        resume=False,
        stability_repeats=0,
        worker_python=ragchecker_python,
        worker_config=config,
    )

    overall = evaluation["metrics"][OVERALL_METRICS]
    assert all(value is not None and 0.0 <= value <= 100.0 for value in overall.values())
    assert all(value is None for value in evaluation["metrics"][RETRIEVER_METRICS].values())
    assert all(value is None for value in evaluation["metrics"][GENERATOR_METRICS].values())
    assert Path(evaluation["artifact"]).is_file()
    assert Path(evaluation["metadata_artifact"]).is_file()
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert artifact["results"][0]["query_id"] == record["id"]
    assert artifact["results"][0]["metrics"]
    judge = evaluation["metadata"]["judge"]
    assert judge["provider"] == "bailian"
    assert judge["model"] == config.judge_model
    assert judge["temperature"] == 0.0
    assert judge["calls"] is not None and judge["calls"] > 0
