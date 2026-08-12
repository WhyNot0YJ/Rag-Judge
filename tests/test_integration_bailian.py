from __future__ import annotations

import math

import pytest

from rag_benchmark.adapters.bailian import BailianClient, BailianUsage

pytestmark = pytest.mark.integration


def _assert_reported_usage(usage: BailianUsage) -> None:
    reported = [
        value
        for value in (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)
        if value is not None
    ]
    assert reported
    assert all(value >= 0 for value in reported)


def test_bailian_generator_returns_a_real_completion(bailian_client: BailianClient) -> None:
    response = bailian_client.chat(
        [{"role": "user", "content": "Reply with exactly: OK"}],
        temperature=0.0,
        max_completion_tokens=8,
        enable_thinking=False,
    )

    assert response.content.strip()
    assert response.model == bailian_client.generator_model
    assert response.request_id
    assert response.latency_ms >= 0.0
    assert response.finish_reason
    _assert_reported_usage(response.usage)


def test_bailian_embedding_returns_a_numeric_vector(bailian_client: BailianClient) -> None:
    response = bailian_client.embedding("RAG benchmark integration probe")

    assert response.model == bailian_client.embedding_model
    assert response.request_id
    assert response.latency_ms >= 0.0
    assert len(response.embeddings) == 1
    vector = response.embeddings[0]
    assert vector
    assert all(math.isfinite(value) for value in vector)
    assert any(value != 0.0 for value in vector)
    _assert_reported_usage(response.usage)


def test_bailian_reranker_returns_ranked_source_documents(
    bailian_client: BailianClient,
) -> None:
    documents = ["Paris is the capital of France.", "A tomato is a fruit."]
    response = bailian_client.rerank(
        "What is the capital of France?",
        documents,
        top_n=1,
    )

    assert response.model == bailian_client.rerank_model
    assert response.request_id
    assert response.latency_ms >= 0.0
    assert len(response.results) == 1
    result = response.results[0]
    assert result.index in range(len(documents))
    assert result.document == documents[result.index]
    assert 0.0 <= result.relevance_score <= 1.0
    _assert_reported_usage(response.usage)
