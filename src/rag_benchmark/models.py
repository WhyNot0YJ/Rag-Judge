from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class GoldEvidence:
    title: str
    author: str | None
    url: str
    source: str
    category: str
    published_at: str
    fact: str
    document_id: str


@dataclass(frozen=True)
class BenchmarkSample:
    id: str
    source_index: int
    query: str
    ground_truth_answer: str
    gold_evidence: tuple[GoldEvidence, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CorpusDocument:
    id: str
    source_index: int
    title: str
    author: str | None
    source: str
    published_at: str
    category: str
    url: str
    body: str
    upload_filename: str


@dataclass(frozen=True)
class RetrievedContext:
    rank: int
    text: str
    chunk_id: str | None = None
    document_id: str | None = None
    document_name: str | None = None
    canonical_document_id: str | None = None
    similarity: float | None = None
    term_similarity: float | None = None
    vector_similarity: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    id: str
    query: str
    gt_answer: str
    gold_evidence: list[dict[str, Any]]
    retrieved_context: list[dict[str, Any]]
    response: str | None
    experiment: str
    retrieval_latency_ms: float | None
    rerank_latency_ms: float | None
    generation_latency_ms: float | None
    total_latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    generator_model: str
    embedding_model: str
    rerank_model: str | None
    # The complete ordered retrieval/rerank result used for retrieval metrics.
    # ``retrieved_context`` remains the (possibly clipped) subset actually sent
    # to the generator and RAGChecker.
    retrieval_candidates: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error: dict[str, Any] | None = None
    source_index: int | None = None
    question_type: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    request_ids: dict[str, str | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> BenchmarkResult:
        known = {item.name for item in cls.__dataclass_fields__.values()}
        payload = {key: val for key, val in value.items() if key in known}
        # Preserve the documented legacy-artifact fallback even after a mapping
        # has been materialised as a BenchmarkResult.
        if "retrieval_candidates" not in value:
            payload["retrieval_candidates"] = list(value.get("retrieved_context") or [])
        return cls(**payload)


def evidence_to_dict(evidence: GoldEvidence) -> dict[str, Any]:
    return asdict(evidence)


def context_to_dict(context: RetrievedContext) -> dict[str, Any]:
    return asdict(context)
