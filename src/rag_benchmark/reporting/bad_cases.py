"""Evidence-backed bad-case extraction for benchmark reports.

The rules in this module deliberately require the metric that substantiates a
diagnosis.  In particular, semantic answer failures are never inferred from a
lexical exact-match miss when RAGChecker did not run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rag_benchmark.evaluation.retrieval import evaluate_results

BAD_CASE_LABELS = {
    "A": "Retrieval Failure",
    "B": "Generator Failure",
    "C": "Hallucination",
    "D": "Generator / Reasoning Bottleneck",
    "E": "RAG Negative Effect / Retrieval Noise",
}

_CLOSED_NAMES = {"e0", "e0_closed", "e0_closed_book", "closed", "closed_book"}
_ORACLE_NAMES = {"oracle", "e4_oracle"}


def _normalise_experiment(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def is_closed_experiment(value: str) -> bool:
    return _normalise_experiment(value) in _CLOSED_NAMES


def is_oracle_experiment(value: str) -> bool:
    return _normalise_experiment(value) in _ORACLE_NAMES


def is_real_rag_experiment(value: str) -> bool:
    return not is_closed_experiment(value) and not is_oracle_experiment(value)


def _finite_fraction(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if 0.0 <= parsed <= 1.0 else None


def _sample_metric(result: Mapping[str, Any], metric: str) -> float | None:
    raw = result.get("metrics")
    if not isinstance(raw, Mapping):
        return None
    direct = _finite_fraction(raw.get(metric))
    if direct is not None:
        return direct
    for nested in raw.values():
        if isinstance(nested, Mapping):
            parsed = _finite_fraction(nested.get(metric))
            if parsed is not None:
                return parsed
    return None


def _sample_id(result: Mapping[str, Any]) -> str | None:
    value = result.get("query_id", result.get("id"))
    return None if value in (None, "") else str(value)


def build_ragchecker_sample_index(
    ragchecker_payloads: Mapping[str, Mapping[str, Any] | None],
) -> dict[str, dict[str, Mapping[str, Any]]]:
    """Index only official per-sample RAGChecker result objects by query id."""

    output: dict[str, dict[str, Mapping[str, Any]]] = {}
    for experiment, payload in ragchecker_payloads.items():
        indexed: dict[str, Mapping[str, Any]] = {}
        raw_results = payload.get("results") if isinstance(payload, Mapping) else None
        if isinstance(raw_results, Sequence) and not isinstance(raw_results, (str, bytes)):
            for item in raw_results:
                if not isinstance(item, Mapping):
                    continue
                query_id = _sample_id(item)
                if query_id is not None:
                    indexed[query_id] = item
        output[experiment] = indexed
    return output


def _retrieval_recall(record: Mapping[str, Any]) -> float | None:
    """Return the documented EvidenceRecall@10 extension for one sample."""

    try:
        evaluated = evaluate_results([record])
    except (TypeError, ValueError):
        return None
    if evaluated.get("status") != "ok":
        return None
    extensions = evaluated.get("extensions")
    metrics = extensions.get("metrics") if isinstance(extensions, Mapping) else None
    return _finite_fraction(metrics.get("EvidenceRecall@10")) if isinstance(metrics, Mapping) else None


def _case_payload(
    case_type: str,
    experiment: str,
    record: Mapping[str, Any],
    *,
    diagnosis: str,
    detection_basis: str,
    metrics: Mapping[str, Any] | None = None,
    related: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "type": case_type,
        "label": BAD_CASE_LABELS[case_type],
        "experiment": experiment,
        "id": str(record.get("id", "")),
        "question": record.get("query"),
        "gold_evidence": record.get("gold_evidence", []),
        "retrieved_context": record.get("retrieved_context", []),
        "retrieval_candidates": record.get("retrieval_candidates", record.get("retrieved_context", [])),
        "gt_answer": record.get("gt_answer"),
        "response": record.get("response"),
        "diagnosis": diagnosis,
        "detection_basis": detection_basis,
        "metrics": dict(metrics or {}),
        "related": dict(related or {}),
    }


def extract_bad_cases(
    records_by_experiment: Mapping[str, Sequence[Mapping[str, Any]]],
    ragchecker_payloads: Mapping[str, Mapping[str, Any] | None],
    *,
    max_per_type: int = 5,
) -> dict[str, Any]:
    """Extract types A--E without substituting unavailable judge metrics.

    Type A uses the integration repository's explicitly labelled evidence
    recall extension.  Types B--E require per-sample RAGChecker v0.1.9 metrics:
    overall ``f1`` for answer correctness and ``hallucination`` for unsupported
    claims.  RAGChecker sample values are fractions in the inclusive [0, 1]
    range; a score of one is treated as fully correct for these deterministic
    extraction rules.
    """

    if max_per_type <= 0:
        raise ValueError("max_per_type must be positive")
    cases: dict[str, list[dict[str, Any]]] = {key: [] for key in BAD_CASE_LABELS}
    availability: dict[str, dict[str, Any]] = {
        "A": {"available": False, "basis": "EvidenceRecall@10 extension"},
        "B": {"available": False, "basis": "EvidenceRecall@10 + RAGChecker per-sample f1"},
        "C": {"available": False, "basis": "RAGChecker per-sample hallucination"},
        "D": {"available": False, "basis": "Oracle RAGChecker per-sample f1"},
        "E": {"available": False, "basis": "Closed/real RAGChecker per-sample f1 pair"},
    }
    judge_index = build_ragchecker_sample_index(ragchecker_payloads)
    successful: dict[str, dict[str, Mapping[str, Any]]] = {}

    for experiment, records in records_by_experiment.items():
        successful[experiment] = {
            str(record.get("id")): record
            for record in records
            if record.get("status", "ok") == "ok" and record.get("id") not in (None, "")
        }

    for experiment in sorted(records_by_experiment):
        if not is_real_rag_experiment(experiment):
            continue
        for query_id, record in sorted(successful[experiment].items()):
            recall = _retrieval_recall(record)
            sample_judge = judge_index.get(experiment, {}).get(query_id)
            correctness = _sample_metric(sample_judge, "f1") if sample_judge else None
            hallucination = _sample_metric(sample_judge, "hallucination") if sample_judge else None

            if recall is not None:
                availability["A"]["available"] = True
                if recall < 1.0 and len(cases["A"]) < max_per_type:
                    cases["A"].append(
                        _case_payload(
                            "A",
                            experiment,
                            record,
                            diagnosis=(
                                "One or more gold evidence facts were absent from the first 10 contexts."
                            ),
                            detection_basis="EvidenceRecall@10 < 1 using MultiHop-RAG substring matching",
                            metrics={"EvidenceRecall@10": recall},
                        )
                    )
            if recall is not None and correctness is not None:
                availability["B"]["available"] = True
                if recall == 1.0 and correctness < 1.0 and len(cases["B"]) < max_per_type:
                    cases["B"].append(
                        _case_payload(
                            "B",
                            experiment,
                            record,
                            diagnosis=(
                                "All gold evidence was retrieved, but RAGChecker did not score the "
                                "answer fully correct."
                            ),
                            detection_basis="EvidenceRecall@10 = 1 and RAGChecker sample f1 < 1",
                            metrics={"EvidenceRecall@10": recall, "ragchecker_f1": correctness},
                        )
                    )
            if hallucination is not None:
                availability["C"]["available"] = True
                if hallucination > 0.0 and len(cases["C"]) < max_per_type:
                    cases["C"].append(
                        _case_payload(
                            "C",
                            experiment,
                            record,
                            diagnosis=(
                                "RAGChecker identified at least one response claim unsupported by "
                                "the context."
                            ),
                            detection_basis="RAGChecker sample hallucination > 0",
                            metrics={"ragchecker_hallucination": hallucination},
                        )
                    )

    for experiment in sorted(records_by_experiment):
        if not is_oracle_experiment(experiment):
            continue
        for query_id, record in sorted(successful[experiment].items()):
            sample_judge = judge_index.get(experiment, {}).get(query_id)
            correctness = _sample_metric(sample_judge, "f1") if sample_judge else None
            if correctness is None:
                continue
            availability["D"]["available"] = True
            if correctness < 1.0 and len(cases["D"]) < max_per_type:
                cases["D"].append(
                    _case_payload(
                        "D",
                        experiment,
                        record,
                        diagnosis=(
                            "The oracle-context answer was not fully correct, isolating a "
                            "generator/prompt/reasoning limitation."
                        ),
                        detection_basis="Oracle RAGChecker sample f1 < 1",
                        metrics={"ragchecker_f1": correctness},
                    )
                )

    closed_experiments = [name for name in successful if is_closed_experiment(name)]
    real_experiments = [name for name in successful if is_real_rag_experiment(name)]
    for closed_name in sorted(closed_experiments):
        for real_name in sorted(real_experiments):
            common_ids = sorted(set(successful[closed_name]) & set(successful[real_name]))
            for query_id in common_ids:
                closed_judge = judge_index.get(closed_name, {}).get(query_id)
                real_judge = judge_index.get(real_name, {}).get(query_id)
                closed_f1 = _sample_metric(closed_judge, "f1") if closed_judge else None
                real_f1 = _sample_metric(real_judge, "f1") if real_judge else None
                if closed_f1 is None or real_f1 is None:
                    continue
                availability["E"]["available"] = True
                if closed_f1 == 1.0 and real_f1 < 1.0 and len(cases["E"]) < max_per_type:
                    real_record = successful[real_name][query_id]
                    cases["E"].append(
                        _case_payload(
                            "E",
                            real_name,
                            real_record,
                            diagnosis=(
                                "Closed-book was fully correct while this real-RAG answer was not, "
                                "indicating a negative context effect."
                            ),
                            detection_basis="Closed RAGChecker f1 = 1 and real-RAG RAGChecker f1 < 1",
                            metrics={"closed_ragchecker_f1": closed_f1, "real_ragchecker_f1": real_f1},
                            related={
                                "closed_experiment": closed_name,
                                "closed_response": successful[closed_name][query_id].get("response"),
                            },
                        )
                    )

    return {
        "schema_version": 1,
        "methodology": {
            "A": "EvidenceRecall@10 < 1 (integration extension; not an upstream metric).",
            "B": "EvidenceRecall@10 = 1 and per-sample RAGChecker f1 < 1.",
            "C": "Per-sample RAGChecker hallucination > 0.",
            "D": "Oracle per-sample RAGChecker f1 < 1.",
            "E": "Same query: closed-book RAGChecker f1 = 1 and real-RAG f1 < 1.",
        },
        "availability": availability,
        "counts": {key: len(value) for key, value in cases.items()},
        "cases": cases,
    }


__all__ = [
    "BAD_CASE_LABELS",
    "build_ragchecker_sample_index",
    "extract_bad_cases",
    "is_closed_experiment",
    "is_oracle_experiment",
    "is_real_rag_experiment",
]
