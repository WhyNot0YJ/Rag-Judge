from __future__ import annotations

from typing import Any

import pytest

from rag_benchmark.adapters.multihop import MultiHopAdapter
from rag_benchmark.adapters.ragflow import RAGFlowClient

pytestmark = pytest.mark.integration


def test_ragflow_public_health_endpoint(ragflow_client: RAGFlowClient) -> None:
    health = ragflow_client.health()

    assert health.ok, f"RAGFlow health check failed: {health.details}"
    assert health.latency_ms >= 0.0
    assert health.details.get("status") == "ok"
    for component in ("db", "doc_engine", "redis", "storage"):
        assert health.details.get(component) == "ok"


def test_ragflow_retrieves_real_knowledge(
    ragflow_client: RAGFlowClient,
    ragflow_import_state: dict[str, Any],
    multihop_adapter: MultiHopAdapter,
) -> None:
    sample = next(
        item for item in multihop_adapter.select_samples(limit=20) if item.gold_evidence
    )
    retrieval = ragflow_client.retrieve(
        sample.query,
        [str(ragflow_import_state["dataset_id"])],
        page_size=4,
        similarity_threshold=0.0,
        vector_similarity_weight=0.3,
        top_k=64,
        keyword=False,
    )

    assert retrieval.latency_ms >= 0.0
    assert retrieval.total >= len(retrieval.contexts) > 0
    assert [context.rank for context in retrieval.contexts] == list(
        range(1, len(retrieval.contexts) + 1)
    )
    assert all(context.text.strip() for context in retrieval.contexts)
    assert all(context.chunk_id for context in retrieval.contexts)
    assert all(context.document_id for context in retrieval.contexts)
