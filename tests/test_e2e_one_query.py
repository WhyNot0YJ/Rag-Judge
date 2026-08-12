from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from rag_benchmark.adapters.bailian import BailianClient
from rag_benchmark.adapters.multihop import MultiHopAdapter
from rag_benchmark.adapters.ragchecker import METRIC_GROUPS
from rag_benchmark.adapters.ragflow import RAGFlowClient
from rag_benchmark.benchmark.experiments import build_messages
from rag_benchmark.evaluation.ragchecker import (
    RAGCheckerWorkerConfig,
    evaluate_ragchecker,
)
from rag_benchmark.models import BenchmarkResult, context_to_dict, evidence_to_dict

pytestmark = pytest.mark.e2e


def test_one_multihop_query_crosses_every_live_boundary(
    tmp_path: Path,
    multihop_adapter: MultiHopAdapter,
    ragflow_client: RAGFlowClient,
    ragflow_import_state: dict[str, Any],
    bailian_client: BailianClient,
    ragchecker_python: Path,
) -> None:
    sample = next(
        item for item in multihop_adapter.select_samples(limit=20) if item.gold_evidence
    )
    started = time.perf_counter()
    retrieval = ragflow_client.retrieve(
        sample.query,
        [str(ragflow_import_state["dataset_id"])],
        page_size=2,
        similarity_threshold=0.0,
        vector_similarity_weight=0.3,
        top_k=64,
        keyword=False,
    )
    assert retrieval.contexts

    messages, selected_contexts = build_messages(sample, retrieval.contexts)
    assert selected_contexts
    generation = bailian_client.chat(
        messages,
        temperature=0.0,
        max_completion_tokens=96,
        enable_thinking=False,
    )
    assert generation.content.strip()

    result = BenchmarkResult(
        id=sample.id,
        source_index=sample.source_index,
        query=sample.query,
        gt_answer=sample.ground_truth_answer,
        gold_evidence=[evidence_to_dict(item) for item in sample.gold_evidence],
        retrieved_context=[context_to_dict(item) for item in retrieval.contexts],
        response=generation.content,
        experiment="e2e_test_hybrid",
        retrieval_latency_ms=retrieval.latency_ms,
        rerank_latency_ms=None,
        generation_latency_ms=generation.latency_ms,
        total_latency_ms=(time.perf_counter() - started) * 1000.0,
        input_tokens=generation.usage.prompt_tokens,
        output_tokens=generation.usage.completion_tokens,
        generator_model=generation.model,
        embedding_model=os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding"),
        rerank_model=None,
        question_type=str(sample.metadata.get("question_type")),
        request_ids={
            "retrieval": retrieval.request_id,
            "generation": generation.request_id,
        },
    )
    assert result.retrieval_latency_ms is not None and result.retrieval_latency_ms >= 0.0
    assert result.generation_latency_ms is not None and result.generation_latency_ms >= 0.0
    assert result.input_tokens is not None and result.input_tokens > 0
    assert result.output_tokens is not None and result.output_tokens > 0

    output_path = tmp_path / "ragchecker-e2e.json"
    evaluation = evaluate_ragchecker(
        [result],
        experiment=result.experiment,
        output_path=output_path,
        shard_size=1,
        resume=False,
        stability_repeats=0,
        worker_python=ragchecker_python,
        worker_config=RAGCheckerWorkerConfig(
            max_completion_tokens=512,
            batch_size_extractor=1,
            batch_size_checker=1,
            joint_check_num=1,
            max_workers=1,
            max_retries=1,
            backoff_initial_seconds=0.25,
            backoff_max_seconds=0.25,
        ),
    )

    for group, names in METRIC_GROUPS.items():
        for name in names:
            value = evaluation["metrics"][group][name]
            assert value is not None and 0.0 <= value <= 100.0
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(artifact["results"]) == 1
    assert artifact["results"][0]["query_id"] == sample.id
    assert artifact["results"][0]["response"] == generation.content
    assert artifact["results"][0]["retrieved_context"]
