from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from rag_benchmark.adapters.ragchecker import (
    ALL_METRICS,
    OVERALL_METRICS,
    BailianRAGCheckerLLM,
    RAGCheckerAdapter,
    benchmark_result_to_ragchecker,
    benchmark_results_to_ragchecker,
    metric_selector_for_experiment,
)
from rag_benchmark.evaluation.ragchecker_worker import evaluate_payload
from rag_benchmark.io import read_json
from rag_benchmark.retry import RetryPolicy


def _benchmark_record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": "query-1",
        "query": "Who founded Example Corp?",
        "gt_answer": "Ada founded Example Corp.",
        "response": "Ada founded it.",
        "experiment": "e2_hybrid",
        "status": "ok",
        "retrieved_context": [
            {
                "rank": 1,
                "chunk_id": "chunk-7",
                "document_id": "doc-3",
                "text": "Ada founded Example Corp in 2020.",
                "similarity": 0.91,
            }
        ],
    }
    record.update(overrides)
    return record


def test_converts_to_exact_public_ragchecker_input_schema() -> None:
    converted = benchmark_result_to_ragchecker(_benchmark_record())

    assert converted == {
        "query_id": "query-1",
        "query": "Who founded Example Corp?",
        "gt_answer": "Ada founded Example Corp.",
        "response": "Ada founded it.",
        "retrieved_context": [
            {"doc_id": "chunk-7", "text": "Ada founded Example Corp in 2020."}
        ],
    }
    assert benchmark_results_to_ragchecker([_benchmark_record()]) == {"results": [converted]}
    adapter = RAGCheckerAdapter("e2_hybrid")
    assert adapter.metric_selector == ALL_METRICS
    assert adapter.convert_result(_benchmark_record()) == converted


def test_context_without_upstream_id_gets_deterministic_local_id() -> None:
    record = _benchmark_record(retrieved_context=[{"text": "Evidence"}, "More evidence"])
    contexts = benchmark_result_to_ragchecker(record)["retrieved_context"]
    assert contexts == [
        {"doc_id": "context-0000", "text": "Evidence"},
        {"doc_id": "context-0001", "text": "More evidence"},
    ]


@pytest.mark.parametrize(
    ("experiment", "expected"),
    [
        ("e0_closed", OVERALL_METRICS),
        ("closed-book", OVERALL_METRICS),
        ("e1_vector", ALL_METRICS),
        ("e2_hybrid", ALL_METRICS),
        ("e3_reranker", ALL_METRICS),
        ("oracle", ALL_METRICS),
    ],
)
def test_metric_selector_respects_closed_book_semantics(experiment: str, expected: str) -> None:
    assert metric_selector_for_experiment(experiment) == expected


def test_closed_book_rejects_accidental_context() -> None:
    with pytest.raises(ValueError, match="unexpectedly contains"):
        benchmark_result_to_ragchecker(_benchmark_record(experiment="e0_closed"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"response": None},
        {"response": ""},
        {"status": "failed"},
        {"retrieved_context": [{"text": ""}]},
    ],
)
def test_invalid_results_are_not_filled_with_fake_values(overrides: dict[str, Any]) -> None:
    with pytest.raises((ValueError, TypeError)):
        benchmark_result_to_ragchecker(_benchmark_record(**overrides))


@dataclass
class _Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class _ChatResponse:
    content: str
    usage: _Usage
    latency_ms: float


class _TransientError(RuntimeError):
    status_code = 429


class _FakeBailianClient:
    def __init__(self) -> None:
        self.attempts = 0
        self.calls: list[tuple[list[dict[str, str]], dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> _ChatResponse:
        self.attempts += 1
        if self.attempts == 1:
            raise _TransientError("rate limited")
        self.calls.append((messages, kwargs))
        return _ChatResponse(
            content=f"judged:{messages[0]['content']}",
            usage=_Usage(prompt_tokens=10, completion_tokens=3, total_tokens=13),
            latency_ms=12.5,
        )


def test_custom_llm_api_uses_fixed_judge_config_and_bounded_retry() -> None:
    client = _FakeBailianClient()
    api = BailianRAGCheckerLLM(
        client,
        model="qwen3.7-plus",
        retry_policy=RetryPolicy(
            max_retries=1,
            initial_seconds=0,
            max_seconds=0,
            jitter_ratio=0,
        ),
        sleep=lambda _: None,
    )

    assert api(["claim prompt"]) == ["judged:claim prompt"]
    assert client.attempts == 2
    messages, kwargs = client.calls[0]
    assert messages == [{"role": "user", "content": "claim prompt"}]
    assert kwargs == {
        "model": "qwen3.7-plus",
        "temperature": 0.0,
        "max_completion_tokens": 2048,
        "enable_thinking": False,
    }
    assert api.snapshot().to_dict() == {
        "batches": 1,
        "calls": 1,
        "attempts": 2,
        "retries": 1,
        "usage_reported_calls": 1,
        "input_tokens": 10,
        "output_tokens": 3,
        "total_tokens": 13,
        "api_latency_ms": 12.5,
    }


def test_custom_llm_preserves_batch_order() -> None:
    client = _FakeBailianClient()
    client.attempts = 1  # Skip the one-shot failure used by the previous test.
    api = BailianRAGCheckerLLM(client, model="qwen3.7-plus", max_workers=2)
    assert api(["first", "second"]) == ["judged:first", "judged:second"]


class _FakeRAGResults:
    def __init__(self, value: dict[str, Any]) -> None:
        self.value = value

    @classmethod
    def from_json(cls, encoded: str) -> _FakeRAGResults:
        import json

        return cls(json.loads(encoded))

    def to_json(self) -> str:
        import json

        return json.dumps(self.value)


class _FakeRAGChecker:
    init_kwargs: dict[str, Any]

    def __init__(self, **kwargs: Any) -> None:
        type(self).init_kwargs = kwargs

    def evaluate(self, results: _FakeRAGResults, *, metrics: str, save_path: str) -> None:
        assert self.init_kwargs["extractor_name"] == "qwen3.7-plus"
        assert self.init_kwargs["checker_name"] == "qwen3.7-plus"
        assert self.init_kwargs["custom_llm_api_func"](["official custom hook"]) == [
            "judged:official custom hook"
        ]
        selected = (
            ("precision", "recall", "f1")
            if metrics == OVERALL_METRICS
            else (
                "precision",
                "recall",
                "f1",
                "claim_recall",
                "context_precision",
                "context_utilization",
                "noise_sensitivity_in_relevant",
                "noise_sensitivity_in_irrelevant",
                "hallucination",
                "self_knowledge",
                "faithfulness",
            )
        )
        for item in results.value["results"]:
            item["metrics"] = {metric: 1.0 for metric in selected}
        results.value["metrics"] = {"overall_metrics": {"f1": 100.0}}


def test_worker_uses_public_custom_hook_and_records_telemetry(tmp_path: Any) -> None:
    client = _FakeBailianClient()
    client.attempts = 1
    output_path = tmp_path / "worker.json"
    payload = benchmark_results_to_ragchecker([_benchmark_record()])

    official, telemetry = evaluate_payload(
        payload,
        output_path=output_path,
        metric_selector=ALL_METRICS,
        judge_model="qwen3.7-plus",
        max_completion_tokens=2048,
        batch_size_extractor=1,
        batch_size_checker=1,
        joint_check=True,
        joint_check_num=5,
        max_workers=1,
        retry_policy=RetryPolicy(max_retries=0),
        resume_checkpoint=False,
        client=client,
        ragchecker_api=(_FakeRAGChecker, _FakeRAGResults),
    )

    assert read_json(output_path) == official
    assert telemetry["judge"]["model"] == "qwen3.7-plus"
    assert telemetry["judge"]["temperature"] == 0.0
    assert telemetry["judge"]["enable_thinking"] is False
    assert telemetry["judge"]["input_tokens"] == 10
