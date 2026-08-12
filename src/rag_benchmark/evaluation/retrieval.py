from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from rag_benchmark.models import BenchmarkResult

OFFICIAL_METRIC_NAMES = ("Hits@10", "Hits@4", "MAP@10", "MRR@10")
EXTENSION_METRIC_NAMES = ("EvidenceRecall@4", "EvidenceRecall@10")
_OFFICIAL_DEPTH = 10
_NON_RETRIEVAL_EXPERIMENTS = {
    "e0",
    "e0_closed",
    "e0_closed_book",
    "closed",
    "closed_book",
    "oracle",
    "e4_oracle",
}


def _official_normalize(value: str) -> str:
    """Apply upstream MultiHop-RAG's exact space/newline normalization."""

    if type(value) is not str:
        raise TypeError(f"retrieval evaluation expects strings, got {type(value).__name__}")
    return value.replace(" ", "").replace("\n", "")


def _validate_lists(retrieved_lists: Sequence[Sequence[str]], gold_lists: Sequence[Sequence[str]]) -> None:
    if len(retrieved_lists) != len(gold_lists):
        raise ValueError(
            "retrieved_lists and gold_lists must have equal length; "
            f"got {len(retrieved_lists)} and {len(gold_lists)}"
        )
    if not gold_lists:
        raise ValueError("at least one non-null query is required for retrieval evaluation")
    for index, gold in enumerate(gold_lists):
        if not gold:
            raise ValueError(f"gold_lists[{index}] is empty; exclude null_query records before evaluation")


def official_retrieval_metrics(
    retrieved_lists: Sequence[Sequence[str]], gold_lists: Sequence[Sequence[str]]
) -> dict[str, float]:
    """Reproduce pinned MultiHop-RAG ``retrieval_evaluate.py`` semantics.

    This intentionally retains the upstream substring matching and its custom
    average-precision calculation. It must not be replaced with a conventional
    document-ID AP implementation while being reported as an official metric.
    """

    _validate_lists(retrieved_lists, gold_lists)
    hits_at_10_count = 0
    hits_at_4_count = 0
    map_at_10_values: list[float] = []
    reciprocal_ranks: list[float] = []

    for retrieved_raw, gold_raw in zip(retrieved_lists, gold_lists, strict=True):
        gold = [_official_normalize(item) for item in gold_raw]
        retrieved = [_official_normalize(item) for item in retrieved_raw]
        hits_at_10 = False
        hits_at_4 = False
        average_precision_sum = 0.0
        first_relevant_rank: int | None = None
        found_gold: list[str] = []

        # The pinned script slices [:11], starts ranks at one, and then scores
        # only ranks <= 10. Keeping the same shape documents exact provenance.
        for rank, retrieved_item in enumerate(retrieved[:11], start=1):
            if any(gold_item in retrieved_item for gold_item in gold) and rank <= 10:
                hits_at_10 = True
                if first_relevant_rank is None:
                    first_relevant_rank = rank
                if rank <= 4:
                    hits_at_4 = True
                newly_found = 0
                for gold_item in gold:
                    if gold_item in retrieved_item and gold_item not in found_gold:
                        newly_found += 1
                        found_gold.append(gold_item)
                average_precision_sum += newly_found / rank

        hits_at_10_count += int(hits_at_10)
        hits_at_4_count += int(hits_at_4)
        map_at_10_values.append(average_precision_sum / min(len(gold), 10))
        reciprocal_ranks.append(1 / first_relevant_rank if first_relevant_rank else 0.0)

    denominator = len(gold_lists)
    return {
        "Hits@10": hits_at_10_count / denominator,
        "Hits@4": hits_at_4_count / denominator,
        "MAP@10": sum(map_at_10_values) / denominator,
        "MRR@10": sum(reciprocal_ranks) / denominator,
    }


def evidence_recall_at_k(
    retrieved_lists: Sequence[Sequence[str]],
    gold_lists: Sequence[Sequence[str]],
    *,
    k: int,
) -> float:
    """Macro evidence-fact recall extension using the official substring match."""

    if k <= 0:
        raise ValueError("k must be positive")
    _validate_lists(retrieved_lists, gold_lists)
    recalls: list[float] = []
    for retrieved_raw, gold_raw in zip(retrieved_lists, gold_lists, strict=True):
        retrieved = [_official_normalize(item) for item in retrieved_raw[:k]]
        gold = [_official_normalize(item) for item in gold_raw]
        found = sum(any(gold_item in retrieved_item for retrieved_item in retrieved) for gold_item in gold)
        recalls.append(found / len(gold))
    return sum(recalls) / len(recalls)


def _record_field(record: BenchmarkResult | Mapping[str, Any], name: str) -> Any:
    if isinstance(record, BenchmarkResult):
        return getattr(record, name)
    if not isinstance(record, Mapping):
        raise TypeError(f"expected BenchmarkResult or mapping, got {type(record).__name__}")
    return record.get(name)


def _item_text(item: Any, field: str, location: str) -> str:
    value = item.get(field) if isinstance(item, Mapping) else getattr(item, field, None)
    if type(value) is not str or not value:
        raise ValueError(f"{location}.{field} must be a non-empty string")
    return value


def _question_type(record: BenchmarkResult | Mapping[str, Any], index: int) -> str:
    value = _record_field(record, "question_type")
    if value is None:
        metadata = _record_field(record, "metadata")
        if isinstance(metadata, Mapping):
            value = metadata.get("question_type")
    if type(value) is not str or not value:
        raise ValueError(f"results[{index}] has no question_type")
    return value


def _is_real_rag_record(record: BenchmarkResult | Mapping[str, Any]) -> bool:
    value = _record_field(record, "experiment")
    if type(value) is not str or not value.strip():
        # This evaluator is only invoked for retrieval experiments by the CLI.
        # Treat an anonymous new-schema record conservatively as real RAG.
        return True
    normalised = value.strip().lower().replace("-", "_").replace(" ", "_")
    return normalised not in _NON_RETRIEVAL_EXPERIMENTS


def _retrieval_items(record: BenchmarkResult | Mapping[str, Any], index: int) -> tuple[Sequence[Any], str]:
    metadata = _record_field(record, "metadata")
    if isinstance(record, BenchmarkResult):
        use_candidates = bool(record.retrieval_candidates) or (
            isinstance(metadata, Mapping) and "retrieval_evaluation_depth" in metadata
        )
        contexts: Any = record.retrieval_candidates if use_candidates else record.retrieved_context
    else:
        use_candidates = "retrieval_candidates" in record
        contexts = record.get("retrieval_candidates") if use_candidates else record.get("retrieved_context")
    field = "retrieval_candidates" if use_candidates else "retrieved_context"
    if not isinstance(contexts, Sequence) or isinstance(contexts, (str, bytes)):
        raise ValueError(f"results[{index}].{field} must be a list")

    if use_candidates and _is_real_rag_record(record):
        if not isinstance(metadata, Mapping):
            raise ValueError(f"results[{index}] retrieval_candidates require retrieval metadata")
        depth = metadata.get("retrieval_evaluation_depth")
        api_returned = metadata.get("retrieval_api_returned_candidates")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < _OFFICIAL_DEPTH:
            raise ValueError(f"results[{index}].metadata.retrieval_evaluation_depth must be >= 10")
        if isinstance(api_returned, bool) or not isinstance(api_returned, int) or api_returned < 0:
            raise ValueError(
                f"results[{index}].metadata.retrieval_api_returned_candidates must be a non-negative integer"
            )
        expected = min(_OFFICIAL_DEPTH, api_returned)
        if len(contexts) != expected:
            raise ValueError(
                f"results[{index}].retrieval_candidates is incomplete: expected {expected} "
                f"from {api_returned} API-returned candidates, found {len(contexts)}"
            )
        recorded_returned = metadata.get("retrieval_returned_candidates")
        if recorded_returned is not None and recorded_returned != len(contexts):
            raise ValueError(
                f"results[{index}].metadata.retrieval_returned_candidates does not match retrieval_candidates"
            )
    return contexts, field


def evaluate_results(
    results: Iterable[BenchmarkResult | Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate benchmark artifacts and explicitly exclude ``null_query`` rows."""

    retrieved_lists: list[list[str]] = []
    gold_lists: list[list[str]] = []
    total_records = 0
    excluded_null_queries = 0
    candidate_source_records = {"retrieval_candidates": 0, "legacy_retrieved_context": 0}

    for index, record in enumerate(results):
        total_records += 1
        question_type = _question_type(record, index)
        if question_type == "null_query":
            excluded_null_queries += 1
            continue

        contexts, context_field = _retrieval_items(record, index)
        evidence = _record_field(record, "gold_evidence")
        if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
            raise ValueError(f"results[{index}].gold_evidence must be a list")
        candidate_source_records[
            "retrieval_candidates" if context_field == "retrieval_candidates" else "legacy_retrieved_context"
        ] += 1
        retrieved_lists.append(
            [
                _item_text(item, "text", f"results[{index}].{context_field}[{rank}]")
                for rank, item in enumerate(contexts)
            ]
        )
        gold_lists.append(
            [
                _item_text(item, "fact", f"results[{index}].gold_evidence[{rank}]")
                for rank, item in enumerate(evidence)
            ]
        )

    evaluated_queries = len(gold_lists)
    if evaluated_queries:
        official: dict[str, float | None] = {
            name: value for name, value in official_retrieval_metrics(retrieved_lists, gold_lists).items()
        }
        extension_values: dict[str, float | None] = {
            "EvidenceRecall@4": evidence_recall_at_k(retrieved_lists, gold_lists, k=4),
            "EvidenceRecall@10": evidence_recall_at_k(retrieved_lists, gold_lists, k=10),
        }
        status = "ok"
    else:
        # Upstream prints "No valid queries found" and returns without metrics.
        # JSON null preserves that absence; zero would be a fabricated score.
        official = {name: None for name in OFFICIAL_METRIC_NAMES}
        extension_values = {name: None for name in EXTENSION_METRIC_NAMES}
        status = "no_valid_queries"

    return {
        "schema_version": 1,
        "status": status,
        "total_records": total_records,
        "evaluated_queries": evaluated_queries,
        "excluded_null_queries": excluded_null_queries,
        "candidate_source_records": candidate_source_records,
        "official": {
            "source": "MultiHop-RAG retrieval_evaluate.py",
            "matching": "gold fact substring in retrieved text after removing ASCII spaces and LF",
            "metrics": official,
        },
        "extensions": {
            "methodology": (
                "Macro average of the fraction of distinct gold evidence facts found by substring "
                "matching in the first K retrieval candidates. This is an integration-repository "
                "extension, not an upstream MultiHop-RAG metric."
            ),
            "metrics": extension_values,
        },
    }


# The upstream public function is named calculate_metrics. This alias makes its
# provenance obvious to callers while retaining drop-in naming compatibility.
calculate_metrics = official_retrieval_metrics
evaluate_retrieval = evaluate_results


__all__ = [
    "EXTENSION_METRIC_NAMES",
    "OFFICIAL_METRIC_NAMES",
    "calculate_metrics",
    "evaluate_results",
    "evaluate_retrieval",
    "evidence_recall_at_k",
    "official_retrieval_metrics",
]
