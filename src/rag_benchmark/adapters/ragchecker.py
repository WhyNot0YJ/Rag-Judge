"""Adapters for the public RAGChecker v0.1.9 API.

This module deliberately does not import :mod:`ragchecker`.  The optional
evaluation dependency is loaded only by ``ragchecker_worker`` so the benchmark
runner can stay in its smaller, conflict-free environment.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from rag_benchmark.models import BenchmarkResult
from rag_benchmark.retry import RetryPolicy, retry_call

RAGCHECKER_VERSION = "0.1.9"
RAGCHECKER_COMMIT = "9017b3263b82ea5354948c4db40a65bba94d779e"

OVERALL_METRICS = "overall_metrics"
RETRIEVER_METRICS = "retriever_metrics"
GENERATOR_METRICS = "generator_metrics"
ALL_METRICS = "all_metrics"

# These names come directly from ragchecker/metrics.py at the locked commit.
METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    OVERALL_METRICS: ("precision", "recall", "f1"),
    RETRIEVER_METRICS: ("claim_recall", "context_precision"),
    GENERATOR_METRICS: (
        "context_utilization",
        "noise_sensitivity_in_relevant",
        "noise_sensitivity_in_irrelevant",
        "hallucination",
        "self_knowledge",
        "faithfulness",
    ),
}

# RAGChecker used the short group names before commit 1a947af.  Metric names
# themselves did not change, so only these evidence-backed aliases are needed.
LEGACY_GROUP_ALIASES: dict[str, str] = {
    "overall": OVERALL_METRICS,
    "retriever": RETRIEVER_METRICS,
    "generator": GENERATOR_METRICS,
    "all": ALL_METRICS,
    OVERALL_METRICS: OVERALL_METRICS,
    RETRIEVER_METRICS: RETRIEVER_METRICS,
    GENERATOR_METRICS: GENERATOR_METRICS,
    ALL_METRICS: ALL_METRICS,
}

_METRIC_TO_GROUP = {
    metric: group for group, metrics in METRIC_GROUPS.items() for metric in metrics
}
_CLOSED_BOOK_NAMES = {
    "e0",
    "e0_closed",
    "e0_closed_book",
    "closed",
    "closed_book",
    "closedbook",
}


def _normalise_name(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def is_closed_book_experiment(experiment: str) -> bool:
    """Return whether *experiment* is the E0 closed-book condition."""

    return _normalise_name(experiment) in _CLOSED_BOOK_NAMES


def metric_selector_for_experiment(experiment: str) -> str:
    """Select the official RAGChecker metric group for an experiment.

    E0 has no retrieved evidence.  Asking RAGChecker for context-dependent
    metrics in that condition would turn the absence of a retriever into a
    misleading score, so E0 is intentionally restricted to overall metrics.
    """

    return OVERALL_METRICS if is_closed_book_experiment(experiment) else ALL_METRICS


def empty_metric_groups() -> dict[str, dict[str, float | None]]:
    """Create a full canonical metric shape with explicit unknown values."""

    return {
        group: {metric: None for metric in metrics}
        for group, metrics in METRIC_GROUPS.items()
    }


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _metric_source(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap known integration and official metric containers."""

    current: Mapping[str, Any] = value
    for key in ("ragchecker_metrics", "aggregate_metrics", "metrics"):
        nested = current.get(key)
        if isinstance(nested, Mapping):
            current = nested
            break
    return current


def parse_ragchecker_metrics(
    value: Mapping[str, Any],
    *,
    metric_selector: str | None = None,
) -> dict[str, dict[str, float | None]]:
    """Parse v0.1.9 metrics and the historical short group aliases.

    Missing metrics remain ``None``.  They are never converted to zero.  This
    distinction is especially important for E0, where all context-dependent
    metrics are inapplicable rather than failed.
    """

    output = empty_metric_groups()
    source = _metric_source(value)

    # Current and historical outputs are grouped.  Some integration artifacts
    # also expose the eleven official metric keys as a flat mapping.
    for raw_group, raw_metrics in source.items():
        group = LEGACY_GROUP_ALIASES.get(_normalise_name(str(raw_group)))
        if group in METRIC_GROUPS and isinstance(raw_metrics, Mapping):
            for raw_metric, raw_value in raw_metrics.items():
                metric = _normalise_name(str(raw_metric))
                if metric in METRIC_GROUPS[group]:
                    output[group][metric] = _finite_number(raw_value)
        elif group == ALL_METRICS and isinstance(raw_metrics, Mapping):
            for raw_metric, raw_value in raw_metrics.items():
                metric = _normalise_name(str(raw_metric))
                canonical_group = _METRIC_TO_GROUP.get(metric)
                if canonical_group:
                    output[canonical_group][metric] = _finite_number(raw_value)
        else:
            metric = _normalise_name(str(raw_group))
            canonical_group = _METRIC_TO_GROUP.get(metric)
            if canonical_group:
                output[canonical_group][metric] = _finite_number(raw_metrics)

    if metric_selector is not None:
        selector = LEGACY_GROUP_ALIASES.get(_normalise_name(metric_selector), metric_selector)
        if selector == OVERALL_METRICS:
            for group in (RETRIEVER_METRICS, GENERATOR_METRICS):
                output[group] = {metric: None for metric in METRIC_GROUPS[group]}
    return output


def _record_mapping(record: BenchmarkResult | Mapping[str, Any]) -> Mapping[str, Any]:
    return record.to_dict() if isinstance(record, BenchmarkResult) else record


def _required_text(record: Mapping[str, Any], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        record_id = record.get("id", record.get("query_id", "<unknown>"))
        raise ValueError(f"Benchmark result {record_id!r} has no usable {field!r}")
    return value


def _context_doc_id(context: Mapping[str, Any], index: int) -> str:
    for key in (
        "chunk_id",
        "document_id",
        "canonical_document_id",
        "doc_id",
        "id",
        "document_name",
    ):
        value = context.get(key)
        if value not in (None, ""):
            return str(value)
    return f"context-{index:04d}"


def _convert_context(value: Any, index: int) -> dict[str, str]:
    if isinstance(value, str):
        text = value
        doc_id = f"context-{index:04d}"
    elif isinstance(value, Mapping):
        text_value = value.get("text")
        if not isinstance(text_value, str):
            raise ValueError(f"Retrieved context {index} is missing its string 'text' field")
        text = text_value
        doc_id = _context_doc_id(value, index)
    else:
        raise TypeError(f"Retrieved context {index} must be a string or mapping")
    if not text.strip():
        raise ValueError(f"Retrieved context {index} is empty")
    # RAGChecker's public RetrievedDoc schema has exactly these two fields.
    return {"doc_id": doc_id, "text": text}


def benchmark_result_to_ragchecker(
    record: BenchmarkResult | Mapping[str, Any],
    *,
    experiment: str | None = None,
) -> dict[str, Any]:
    """Convert one benchmark result to RAGChecker's public ``RAGResult`` JSON."""

    source = _record_mapping(record)
    record_experiment = experiment or str(source.get("experiment", ""))
    query_id = source.get("id", source.get("query_id"))
    if query_id in (None, ""):
        raise ValueError("Benchmark result has no id/query_id")

    status = source.get("status", "ok")
    if status != "ok":
        raise ValueError(f"Benchmark result {query_id!r} has status {status!r}, not 'ok'")

    raw_contexts = source.get("retrieved_context", [])
    if raw_contexts is None:
        raw_contexts = []
    if not isinstance(raw_contexts, Sequence) or isinstance(raw_contexts, (str, bytes)):
        raise TypeError("retrieved_context must be a sequence")
    if record_experiment and is_closed_book_experiment(record_experiment) and raw_contexts:
        raise ValueError(f"Closed-book result {query_id!r} unexpectedly contains retrieved context")

    return {
        "query_id": str(query_id),
        "query": _required_text(source, "query"),
        "gt_answer": _required_text(source, "gt_answer"),
        "response": _required_text(source, "response"),
        "retrieved_context": [
            _convert_context(context, index)
            for index, context in enumerate(raw_contexts)
        ],
    }


def benchmark_results_to_ragchecker(
    records: Iterable[BenchmarkResult | Mapping[str, Any]],
    *,
    experiment: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Convert benchmark records to the official ``RAGResults`` JSON schema."""

    results = [
        benchmark_result_to_ragchecker(record, experiment=experiment)
        for record in records
    ]
    if not results:
        raise ValueError("At least one benchmark result is required")
    ids = [result["query_id"] for result in results]
    if len(ids) != len(set(ids)):
        raise ValueError("RAGChecker input contains duplicate query_id values")
    return {"results": results}


@dataclass(frozen=True)
class RAGCheckerAdapter:
    """Small facade around schema conversion and metric parsing for one experiment."""

    experiment: str

    @property
    def metric_selector(self) -> str:
        return metric_selector_for_experiment(self.experiment)

    def convert_result(
        self,
        record: BenchmarkResult | Mapping[str, Any],
    ) -> dict[str, Any]:
        return benchmark_result_to_ragchecker(record, experiment=self.experiment)

    def convert_results(
        self,
        records: Iterable[BenchmarkResult | Mapping[str, Any]],
    ) -> dict[str, list[dict[str, Any]]]:
        return benchmark_results_to_ragchecker(records, experiment=self.experiment)

    def parse_metrics(
        self,
        value: Mapping[str, Any],
    ) -> dict[str, dict[str, float | None]]:
        return parse_ragchecker_metrics(value, metric_selector=self.metric_selector)


def _get_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def default_retryable_judge_error(exc: BaseException) -> bool:
    """Retry only transient transport, rate-limit, and server failures."""

    retryable = getattr(exc, "retryable", None)
    if retryable is not None:
        return bool(retryable)
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code == 429 or 500 <= status_code <= 599
    return isinstance(exc, (ConnectionError, TimeoutError)) or "timeout" in type(exc).__name__.lower()


@dataclass(frozen=True)
class JudgeCallStats:
    batches: int
    calls: int
    attempts: int
    retries: int
    usage_reported_calls: int
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    api_latency_ms: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "batches": self.batches,
            "calls": self.calls,
            "attempts": self.attempts,
            "retries": self.retries,
            "usage_reported_calls": self.usage_reported_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "api_latency_ms": self.api_latency_ms,
        }


class BailianRAGCheckerLLM:
    """Official RAGChecker ``custom_llm_api_func`` backed by Bailian.

    RefChecker 0.2.17 calls the function with ``List[str]`` and requires a
    same-length ``List[str]`` response.  Every request explicitly fixes the
    judge model, temperature zero, and disabled thinking.  Retry is finite and
    lives here in the integration layer; no upstream source is patched.
    """

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        max_completion_tokens: int = 2048,
        retry_policy: RetryPolicy | None = None,
        retry_if: Callable[[BaseException], bool] = default_retryable_judge_error,
        max_workers: int = 1,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model.strip():
            raise ValueError("A non-empty judge model is required")
        if max_completion_tokens <= 0:
            raise ValueError("max_completion_tokens must be positive")
        if max_workers <= 0:
            raise ValueError("max_workers must be positive")
        self.client = client
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.retry_policy = retry_policy or RetryPolicy()
        self.retry_if = retry_if
        self.max_workers = max_workers
        self.sleep = sleep
        self._lock = threading.Lock()
        self._batches = 0
        self._calls = 0
        self._attempts = 0
        self._usage_reported_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0
        self._api_latency_ms = 0.0
        self._latency_reported_calls = 0

    def _record_attempt(self) -> None:
        with self._lock:
            self._attempts += 1

    def _invoke(self, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("RAGChecker supplied an empty or non-string prompt")

        def operation() -> Any:
            self._record_attempt()
            return self.client.chat(
                [{"role": "user", "content": prompt}],
                model=self.model,
                temperature=0.0,
                max_completion_tokens=self.max_completion_tokens,
                enable_thinking=False,
            )

        response = retry_call(
            operation,
            policy=self.retry_policy,
            retry_if=self.retry_if,
            sleep=self.sleep,
        )
        content = _get_field(response, "content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Bailian judge returned no textual content")

        usage = _get_field(response, "usage")
        prompt_tokens = _get_field(usage, "prompt_tokens") if usage is not None else None
        completion_tokens = _get_field(usage, "completion_tokens") if usage is not None else None
        total_tokens = _get_field(usage, "total_tokens") if usage is not None else None
        latency_ms = _finite_number(_get_field(response, "latency_ms"))
        usage_complete = all(isinstance(item, int) and item >= 0 for item in (
            prompt_tokens,
            completion_tokens,
            total_tokens,
        ))
        with self._lock:
            self._calls += 1
            if usage_complete:
                assert isinstance(prompt_tokens, int)
                assert isinstance(completion_tokens, int)
                assert isinstance(total_tokens, int)
                self._usage_reported_calls += 1
                self._input_tokens += prompt_tokens
                self._output_tokens += completion_tokens
                self._total_tokens += total_tokens
            if latency_ms is not None:
                self._latency_reported_calls += 1
                self._api_latency_ms += latency_ms
        return content

    def __call__(self, prompts: Sequence[str]) -> list[str]:
        if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
            raise TypeError("RAGChecker custom_llm_api_func expects a sequence of prompts")
        with self._lock:
            self._batches += 1
        if self.max_workers == 1 or len(prompts) <= 1:
            return [self._invoke(prompt) for prompt in prompts]
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(prompts))) as executor:
            # executor.map preserves prompt order, which RefChecker relies on.
            return list(executor.map(self._invoke, prompts))

    def snapshot(self) -> JudgeCallStats:
        with self._lock:
            usage_complete = self._usage_reported_calls == self._calls
            latency_complete = self._latency_reported_calls == self._calls
            return JudgeCallStats(
                batches=self._batches,
                calls=self._calls,
                attempts=self._attempts,
                retries=self._attempts - self._calls,
                usage_reported_calls=self._usage_reported_calls,
                input_tokens=self._input_tokens if usage_complete else None,
                output_tokens=self._output_tokens if usage_complete else None,
                total_tokens=self._total_tokens if usage_complete else None,
                api_latency_ms=round(self._api_latency_ms, 3) if latency_complete else None,
            )
