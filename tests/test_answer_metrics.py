from rag_benchmark.evaluation.answer import aggregate_answer_scores, answer_scores, normalize_answer


def test_answer_normalization_and_f1() -> None:
    assert normalize_answer("  The ANSWER! ") == "the answer"
    score = answer_scores("Paris is in France", "Paris France")
    assert score["exact_match"] == 0.0
    assert score["token_f1"] == 2 * (2 / 4) * 1 / ((2 / 4) + 1)


def test_failed_response_is_not_scored_as_zero() -> None:
    assert answer_scores(None, "answer") == {"exact_match": None, "token_f1": None}
    assert aggregate_answer_scores([{"response": None, "gt_answer": "answer"}])["sample_count"] == 0
