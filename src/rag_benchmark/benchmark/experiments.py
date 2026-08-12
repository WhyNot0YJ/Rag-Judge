from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_benchmark.models import BenchmarkSample, RetrievedContext
from rag_benchmark.settings import PROJECT_ROOT, load_yaml

EXPERIMENT_FILES = {
    "e0_closed": "configs/e0_closed.yaml",
    "e1_vector": "configs/e1_vector.yaml",
    "e2_hybrid": "configs/e2_hybrid.yaml",
    "e3_reranker": "configs/e3_reranker.yaml",
    "oracle": "configs/oracle.yaml",
}


@dataclass(frozen=True)
class RetrievalConfig:
    enabled: bool
    page_size: int = 8
    candidate_page_size: int | None = None
    similarity_threshold: float = 0.2
    vector_similarity_weight: float = 0.3
    top_k: int = 1024
    keyword: bool = False
    rerank_mode: str = "none"
    rerank_id: str = ""


@dataclass(frozen=True)
class ExperimentConfig:
    id: str
    label: str
    retrieval: RetrievalConfig
    use_gold_evidence: bool


def load_experiment(name: str) -> ExperimentConfig:
    try:
        path = EXPERIMENT_FILES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown experiment {name!r}; choose from {', '.join(EXPERIMENT_FILES)}") from exc
    value = load_yaml(path)
    retrieval_value = value.get("retrieval") or {}
    retrieval = RetrievalConfig(
        enabled=bool(retrieval_value.get("enabled", False)),
        page_size=int(retrieval_value.get("page_size", 8)),
        candidate_page_size=(
            int(retrieval_value["candidate_page_size"])
            if retrieval_value.get("candidate_page_size") is not None
            else None
        ),
        similarity_threshold=float(retrieval_value.get("similarity_threshold", 0.2)),
        vector_similarity_weight=float(retrieval_value.get("vector_similarity_weight", 0.3)),
        top_k=int(retrieval_value.get("top_k", 1024)),
        keyword=bool(retrieval_value.get("keyword", False)),
        rerank_mode=str(retrieval_value.get("rerank_mode", "none")),
        rerank_id=str(retrieval_value.get("rerank_id") or ""),
    )
    experiment = ExperimentConfig(
        id=str(value["id"]),
        label=str(value["label"]),
        retrieval=retrieval,
        use_gold_evidence=bool((value.get("generation") or {}).get("use_gold_evidence", False)),
    )
    validate_experiment(experiment)
    return experiment


def validate_experiment(experiment: ExperimentConfig) -> None:
    retrieval = experiment.retrieval
    if not 0 <= retrieval.vector_similarity_weight <= 1:
        raise ValueError("vector_similarity_weight must be between 0 and 1")
    if not 0 <= retrieval.similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between 0 and 1")
    if retrieval.page_size <= 0 or retrieval.top_k <= 0:
        raise ValueError("page_size and top_k must be positive")
    if retrieval.rerank_mode not in {"none", "ragflow_native", "bailian_adapter"}:
        raise ValueError(f"Unsupported rerank_mode: {retrieval.rerank_mode}")
    if experiment.use_gold_evidence and experiment.retrieval.enabled:
        raise ValueError("Oracle evidence and live retrieval cannot be enabled together")


def load_benchmark_config(path: str | Path = "configs/benchmark.yaml") -> dict[str, Any]:
    return load_yaml(path)


def _context_text(item: RetrievedContext | dict[str, Any] | str) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, RetrievedContext):
        return item.text
    return str(item.get("text") or item.get("content") or item.get("fact") or "")


def format_context(
    contexts: Iterable[RetrievedContext | dict[str, Any] | str],
    *,
    max_chunks: int,
    max_characters: int,
) -> tuple[str, list[str]]:
    selected: list[str] = []
    rendered: list[str] = []
    used = 0
    for item in contexts:
        if len(selected) >= max_chunks:
            break
        text = _context_text(item).strip()
        if not text:
            continue
        prefix = f"[Context {len(selected) + 1}]\n"
        remaining = max_characters - used - len(prefix)
        if remaining <= 0:
            break
        clipped = text[:remaining]
        selected.append(clipped)
        rendered.append(prefix + clipped)
        used += len(prefix) + len(clipped)
        if len(clipped) < len(text):
            break
    return ("\n\n".join(rendered) if rendered else "(No context provided.)", selected)


def build_messages(
    sample: BenchmarkSample,
    contexts: Iterable[RetrievedContext | dict[str, Any] | str],
    *,
    benchmark_config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, str]], list[str]]:
    config = benchmark_config or load_benchmark_config()
    context_config = config["context"]
    rendered, selected = format_context(
        contexts,
        max_chunks=int(context_config["max_chunks"]),
        max_characters=int(context_config["max_characters"]),
    )
    messages = [
        {"role": "system", "content": str(config["generator"]["system_prompt"])},
        {
            "role": "user",
            "content": f"Question:\n{sample.query}\n\nContext:\n{rendered}\n\nAnswer:",
        },
    ]
    return messages, selected


def experiment_manifest() -> list[dict[str, Any]]:
    manifests: list[dict[str, Any]] = []
    for name in EXPERIMENT_FILES:
        experiment = load_experiment(name)
        manifests.append(
            {
                "id": experiment.id,
                "label": experiment.label,
                "config_file": str((PROJECT_ROOT / EXPERIMENT_FILES[name]).relative_to(PROJECT_ROOT)),
                "retrieval": experiment.retrieval.__dict__,
                "use_gold_evidence": experiment.use_gold_evidence,
            }
        )
    return manifests
