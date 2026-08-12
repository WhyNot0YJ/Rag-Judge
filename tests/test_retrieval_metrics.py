from __future__ import annotations

from typing import Any

import pytest

from rag_benchmark.evaluation.retrieval import (
    evaluate_results,
    evidence_recall_at_k,
    official_retrieval_metrics,
)


@pytest.fixture
def retrieval_lists() -> tuple[list[list[str]], list[list[str]]]:
    retrieved = [
        [
            "irrelevant",
            "Header\nGold fact two with spaces",
            "Gold fact one",
        ],
        ["one", "two", "three", "four", "The third gold fact"],
    ]
    gold = [
        ["Gold fact one", "Gold fact two with spaces"],
        ["The third gold fact"],
    ]
    return retrieved, gold


def test_official_metrics_match_pinned_script_custom_semantics(
    retrieval_lists: tuple[list[list[str]], list[list[str]]],
) -> None:
    retrieved, gold = retrieval_lists
    metrics = official_retrieval_metrics(retrieved, gold)

    assert metrics["Hits@10"] == 1.0
    assert metrics["Hits@4"] == 0.5
    assert metrics["MRR@10"] == pytest.approx((1 / 2 + 1 / 5) / 2)
    expected_first_ap = (1 / 2 + 1 / 3) / 2
    expected_second_ap = 1 / 5
    assert metrics["MAP@10"] == pytest.approx((expected_first_ap + expected_second_ap) / 2)


def test_official_normalization_removes_ascii_spaces_and_newlines() -> None:
    metrics = official_retrieval_metrics([["A\n B"]], [["AB"]])
    assert metrics == {"Hits@10": 1.0, "Hits@4": 1.0, "MAP@10": 1.0, "MRR@10": 1.0}


def test_official_map_counts_multiple_new_facts_in_one_context() -> None:
    metrics = official_retrieval_metrics([["first fact; second fact"]], [["first fact", "second fact"]])
    assert metrics["MAP@10"] == 1.0


def test_rank_eleven_is_not_scored() -> None:
    retrieved = [[*("irrelevant" for _ in range(10)), "gold fact"]]
    metrics = official_retrieval_metrics(retrieved, [["gold fact"]])
    assert metrics == {"Hits@10": 0.0, "Hits@4": 0.0, "MAP@10": 0.0, "MRR@10": 0.0}


@pytest.mark.parametrize("gold_rank", [9, 10])
def test_evaluate_results_scores_rank_nine_and_ten_from_complete_candidates(
    gold_rank: int,
) -> None:
    candidates = [
        {"rank": rank, "text": "gold fact" if rank == gold_rank else f"irrelevant {rank}"}
        for rank in range(1, 11)
    ]
    evaluation = evaluate_results(
        [
            {
                "id": "q1",
                "experiment": "e1_vector",
                "question_type": "inference_query",
                # This is the generator/RAGChecker input and must not drive @10.
                "retrieved_context": [{"rank": 1, "text": "gold fact"}],
                "retrieval_candidates": candidates,
                "gold_evidence": [{"fact": "gold fact"}],
                "metadata": {
                    "retrieval_evaluation_depth": 10,
                    "retrieval_api_returned_candidates": 10,
                    "retrieval_returned_candidates": 10,
                },
            }
        ]
    )

    metrics = evaluation["official"]["metrics"]
    assert metrics["Hits@10"] == 1.0
    assert metrics["Hits@4"] == 0.0
    assert metrics["MRR@10"] == pytest.approx(1 / gold_rank)
    assert metrics["MAP@10"] == pytest.approx(1 / gold_rank)
    assert evaluation["candidate_source_records"] == {
        "retrieval_candidates": 1,
        "legacy_retrieved_context": 0,
    }


def test_evaluate_results_rejects_silently_truncated_new_candidate_artifact() -> None:
    record = {
        "experiment": "e2_hybrid",
        "question_type": "inference_query",
        "retrieval_candidates": [{"rank": rank, "text": f"candidate {rank}"} for rank in range(1, 9)],
        "retrieved_context": [],
        "gold_evidence": [{"fact": "gold"}],
        "metadata": {
            "retrieval_evaluation_depth": 10,
            "retrieval_api_returned_candidates": 10,
            "retrieval_returned_candidates": 8,
        },
    }

    with pytest.raises(ValueError, match="retrieval_candidates is incomplete"):
        evaluate_results([record])


def test_evaluate_results_allows_threshold_induced_candidate_shortfall() -> None:
    evaluation = evaluate_results(
        [
            {
                "experiment": "e2_hybrid",
                "question_type": "inference_query",
                "retrieval_candidates": [{"rank": rank, "text": f"candidate {rank}"} for rank in range(1, 7)],
                "retrieved_context": [],
                "gold_evidence": [{"fact": "gold"}],
                "metadata": {
                    "retrieval_evaluation_depth": 10,
                    "retrieval_api_returned_candidates": 6,
                    "retrieval_returned_candidates": 6,
                },
            }
        ]
    )

    assert evaluation["status"] == "ok"
    assert evaluation["official"]["metrics"]["Hits@10"] == 0.0


def test_evidence_recall_is_a_separate_macro_extension(
    retrieval_lists: tuple[list[list[str]], list[list[str]]],
) -> None:
    retrieved, gold = retrieval_lists
    assert evidence_recall_at_k(retrieved, gold, k=4) == 0.5
    assert evidence_recall_at_k(retrieved, gold, k=10) == 1.0


def test_evaluate_results_excludes_null_query_and_labels_extensions() -> None:
    results: list[dict[str, Any]] = [
        {
            "id": "q1",
            "question_type": "inference_query",
            "retrieved_context": [{"rank": 1, "text": "The gold fact appears here."}],
            "gold_evidence": [{"fact": "The gold fact"}],
        },
        {
            "id": "q2",
            "metadata": {"question_type": "null_query"},
            "retrieved_context": [],
            "gold_evidence": [],
        },
    ]

    evaluation = evaluate_results(results)

    assert evaluation["status"] == "ok"
    assert evaluation["total_records"] == 2
    assert evaluation["evaluated_queries"] == 1
    assert evaluation["excluded_null_queries"] == 1
    assert evaluation["official"]["metrics"] == {
        "Hits@10": 1.0,
        "Hits@4": 1.0,
        "MAP@10": 1.0,
        "MRR@10": 1.0,
    }
    assert evaluation["extensions"]["metrics"] == {
        "EvidenceRecall@4": 1.0,
        "EvidenceRecall@10": 1.0,
    }
    assert evaluation["candidate_source_records"] == {
        "retrieval_candidates": 0,
        "legacy_retrieved_context": 1,
    }
    assert "not an upstream" in evaluation["extensions"]["methodology"]


def test_null_only_results_return_null_instead_of_fabricated_zero() -> None:
    evaluation = evaluate_results(
        [
            {
                "metadata": {"question_type": "null_query"},
                "retrieved_context": [],
                "gold_evidence": [],
            }
        ]
    )
    assert evaluation["status"] == "no_valid_queries"
    assert all(value is None for value in evaluation["official"]["metrics"].values())
    assert all(value is None for value in evaluation["extensions"]["metrics"].values())


def test_metric_inputs_are_strict() -> None:
    with pytest.raises(ValueError, match="equal length"):
        official_retrieval_metrics([["a"]], [])
    with pytest.raises(ValueError, match="empty"):
        official_retrieval_metrics([[]], [[]])
    with pytest.raises(ValueError, match="question_type"):
        evaluate_results([{"retrieved_context": [], "gold_evidence": []}])
    with pytest.raises(ValueError, match=r"retrieved_context\[0\]\.text"):
        evaluate_results(
            [
                {
                    "question_type": "inference_query",
                    "retrieved_context": [{}],
                    "gold_evidence": [{"fact": "gold"}],
                }
            ]
        )
