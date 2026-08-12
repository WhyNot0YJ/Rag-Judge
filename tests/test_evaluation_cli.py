from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

import rag_benchmark.evaluation.cli as evaluation_cli
from rag_benchmark.io import append_jsonl


def _row(query_id: str, *, status: str = "ok") -> dict[str, Any]:
    return {
        "id": query_id,
        "experiment": "e0_closed",
        "status": status,
        "query": "Question?",
        "gt_answer": "Answer",
        "response": "Answer" if status == "ok" else None,
        "gold_evidence": [],
        "retrieved_context": [],
    }


def test_strict_evaluation_rejects_failed_benchmark_rows(tmp_path: Path) -> None:
    artifact = tmp_path / "run/e0.jsonl"
    append_jsonl(artifact, _row("q-1"))
    append_jsonl(artifact, _row("q-2", status="failed"))

    with pytest.raises(RuntimeError, match="refuses 1 failed rows"):
        evaluation_cli.evaluate_experiment(
            "e0_closed",
            [artifact],
            output_dir=tmp_path / "eval",
            retrieval_only=True,
            resume=True,
            stability_repeats=0,
            stability_sample_size=1,
            worker_python=None,
            strict=True,
            expected_count=2,
        )


def test_evaluation_main_loads_local_env_before_worker_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = tmp_path / "run/e0.jsonl"
    append_jsonl(artifact, _row("q-1"))
    captured: dict[str, Any] = {}

    def load_env() -> None:
        monkeypatch.setenv("RAGCHECKER_PYTHON", "eval-python-from-dotenv")

    def evaluate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"experiment": "e0_closed"}

    monkeypatch.delenv("RAGCHECKER_PYTHON", raising=False)
    monkeypatch.setattr(evaluation_cli, "load_local_env", load_env)
    monkeypatch.setattr(
        evaluation_cli,
        "resolve_eval_python",
        lambda: os.getenv("RAGCHECKER_PYTHON") or None,
    )
    monkeypatch.setattr(
        evaluation_cli,
        "discover_result_artifacts",
        lambda _directory: {"e0_closed": [artifact]},
    )
    monkeypatch.setattr(evaluation_cli, "evaluate_experiment", evaluate)
    monkeypatch.setattr(
        evaluation_cli,
        "load_yaml",
        lambda _path: {"judge_stability": {"repeats": 2, "sample_size": 1}},
    )

    assert (
        evaluation_cli.main(
            ["--results-dir", str(tmp_path / "run"), "--experiment", "e0_closed"]
        )
        == 0
    )
    assert captured["worker_python"] == "eval-python-from-dotenv"


def test_strict_evaluation_cli_requires_explicit_contract(tmp_path: Path) -> None:
    append_jsonl(tmp_path / "e0.jsonl", _row("q-1"))
    with pytest.raises(RuntimeError, match="explicit --experiment"):
        evaluation_cli.main(
            [
                "--results-dir",
                str(tmp_path),
                "--strict",
                "--expected-count",
                "1",
                "--worker-python",
                "eval-python",
            ]
        )
