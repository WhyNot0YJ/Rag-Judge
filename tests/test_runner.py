from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from rag_benchmark.adapters.bailian import BailianUsage, ChatResponse
from rag_benchmark.benchmark.experiments import load_experiment
from rag_benchmark.benchmark.runner import BenchmarkRunner
from rag_benchmark.governance import require_full_benchmark_approval
from rag_benchmark.io import latest_jsonl_by_key
from rag_benchmark.models import BenchmarkSample


class FakeDataset:
    def __init__(self, samples: list[BenchmarkSample]) -> None:
        self.samples = samples

    def select_samples(
        self,
        limit: int | None,
        *,
        seed: int,
        start_index: int = 0,
    ) -> list[BenchmarkSample]:
        del seed
        stop = None if limit is None else start_index + limit
        return self.samples[start_index:stop]


class FakeBailian:
    def __init__(self, *, failures: int = 0) -> None:
        self.calls = 0
        self.failures = failures

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> ChatResponse:
        del messages, kwargs
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("transient generation failure")
        return ChatResponse(
            content="answer",
            usage=BailianUsage(prompt_tokens=12, completion_tokens=3, total_tokens=15),
            request_id=f"request-{self.calls}",
            model="qwen3-8b",
            finish_reason="stop",
            latency_ms=10.0,
        )


def _sample(index: int) -> BenchmarkSample:
    return BenchmarkSample(
        id=f"query-{index}",
        source_index=index,
        query=f"question {index}",
        ground_truth_answer="answer",
        gold_evidence=(),
        metadata={"question_type": "null_query"},
    )


def _runner(tmp_path: Path, client: FakeBailian) -> BenchmarkRunner:
    return BenchmarkRunner(
        dataset=cast(Any, FakeDataset([_sample(0), _sample(1)])),
        bailian=cast(Any, client),
        experiment=load_experiment("e0_closed"),
        output_path=tmp_path / "run.jsonl",
        benchmark_config={
            "dataset": {"seed": 7},
            "generator": {"prompt_version": "test", "system_prompt": "fixed"},
            "context": {"max_chunks": 8, "max_characters": 1000},
        },
        models_config={
            "bailian": {
                "generator": {
                    "model": "qwen3-8b",
                    "temperature": 0.0,
                    "max_completion_tokens": 32,
                    "enable_thinking": False,
                },
                "reranker": {"model": "qwen3-rerank"},
            },
            "ragflow": {"embedding_model": "embedding@test"},
        },
    )


def test_runner_fsyncs_each_sample_and_skips_successes_on_resume(tmp_path: Path) -> None:
    client = FakeBailian()
    runner = _runner(tmp_path, client)
    first = runner.run(limit=2)
    assert first.successful_samples == 2
    assert client.calls == 2

    second = runner.run(limit=2, resume=True)
    assert second.resumed_samples == 2
    assert second.attempted_samples == 0
    assert client.calls == 2
    assert set(latest_jsonl_by_key(tmp_path / "run.jsonl")) == {"query-0", "query-1"}


def test_runner_records_failure_without_fake_answer_then_retries_on_resume(tmp_path: Path) -> None:
    client = FakeBailian(failures=1)
    runner = _runner(tmp_path, client)
    first = runner.run(limit=1)
    assert first.failed_samples == 1
    failed = latest_jsonl_by_key(tmp_path / "run.jsonl")["query-0"]
    assert failed["status"] == "error"
    assert failed["response"] is None

    second = runner.run(limit=1, resume=True)
    assert second.successful_samples == 1
    latest = latest_jsonl_by_key(tmp_path / "run.jsonl")["query-0"]
    assert latest["status"] == "ok"
    assert latest["response"] == "answer"


def test_full_benchmark_requires_all_three_approval_signals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FULL_BENCHMARK_APPROVED", raising=False)
    monkeypatch.delenv("FULL_BENCHMARK_BUDGET_CNY", raising=False)
    with pytest.raises(RuntimeError, match="--require-full-approval"):
        require_full_benchmark_approval(cli_approved=False)
    with pytest.raises(RuntimeError, match="FULL_BENCHMARK_APPROVED"):
        require_full_benchmark_approval(cli_approved=True)

    monkeypatch.setenv("FULL_BENCHMARK_APPROVED", "true")
    monkeypatch.setenv("FULL_BENCHMARK_BUDGET_CNY", "250")
    assert require_full_benchmark_approval(cli_approved=True) == 250.0
