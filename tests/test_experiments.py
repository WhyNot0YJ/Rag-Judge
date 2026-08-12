from __future__ import annotations

from rag_benchmark.benchmark.experiments import build_messages, format_context, load_experiment
from rag_benchmark.models import BenchmarkSample, GoldEvidence


def _sample() -> BenchmarkSample:
    return BenchmarkSample(
        id="multihop-000000",
        source_index=0,
        query="What happened?",
        ground_truth_answer="An answer.",
        gold_evidence=(
            GoldEvidence(
                title="Doc",
                author=None,
                url="https://example.test/doc",
                source="example",
                category="science",
                published_at="2024-01-01",
                fact="A fact.",
                document_id="doc-1",
            ),
        ),
        metadata={"question_type": "inference"},
    )


def test_experiment_names_are_truthful() -> None:
    assert load_experiment("e1_vector").label == "Vector-oriented baseline"
    assert load_experiment("e1_vector").retrieval.vector_similarity_weight == 1.0
    assert load_experiment("e2_hybrid").retrieval.rerank_mode == "none"
    assert load_experiment("e3_reranker").retrieval.rerank_mode == "ragflow_native"


def test_context_budget_is_hard_limit() -> None:
    rendered, selected = format_context(["abcdefghij", "second"], max_chunks=2, max_characters=17)
    assert len(rendered) <= 17
    assert selected == ["abcde"]


def test_same_prompt_template_represents_no_context_explicitly() -> None:
    messages, selected = build_messages(
        _sample(),
        [],
        benchmark_config={
            "generator": {"system_prompt": "Fixed"},
            "context": {"max_chunks": 8, "max_characters": 100},
        },
    )
    assert selected == []
    assert "(No context provided.)" in messages[1]["content"]
