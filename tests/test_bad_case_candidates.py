from __future__ import annotations

from rag_benchmark.reporting.bad_cases import extract_bad_cases


def test_retrieval_failure_uses_complete_candidates_not_generator_context() -> None:
    record = {
        "id": "q-1",
        "query": "Question?",
        "gt_answer": "Answer",
        "response": "Answer",
        "experiment": "e1_vector",
        "status": "ok",
        "question_type": "inference_query",
        # Deliberately contradictory legacy/generator input: Type A must use
        # retrieval_candidates, not this field.
        "retrieved_context": [{"rank": 1, "text": "gold fact"}],
        "retrieval_candidates": [{"rank": rank, "text": f"irrelevant {rank}"} for rank in range(1, 11)],
        "gold_evidence": [{"fact": "gold fact"}],
        "metadata": {
            "retrieval_evaluation_depth": 10,
            "retrieval_api_returned_candidates": 10,
            "retrieval_returned_candidates": 10,
        },
    }

    output = extract_bad_cases({"e1_vector": [record]}, {"e1_vector": None})

    assert output["counts"]["A"] == 1
    case = output["cases"]["A"][0]
    assert len(case["retrieval_candidates"]) == 10
    assert case["metrics"]["EvidenceRecall@10"] == 0.0
