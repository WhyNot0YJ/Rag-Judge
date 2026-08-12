from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from typing import Any

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def normalize_answer(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    return " ".join(_TOKEN_PATTERN.findall(normalized))


def answer_scores(response: str | None, ground_truth: str) -> dict[str, float | None]:
    if response is None:
        return {"exact_match": None, "token_f1": None}
    predicted = normalize_answer(response)
    expected = normalize_answer(ground_truth)
    exact = float(predicted == expected)
    predicted_tokens = predicted.split()
    expected_tokens = expected.split()
    if not predicted_tokens and not expected_tokens:
        f1 = 1.0
    elif not predicted_tokens or not expected_tokens:
        f1 = 0.0
    else:
        overlap = sum((Counter(predicted_tokens) & Counter(expected_tokens)).values())
        if overlap == 0:
            f1 = 0.0
        else:
            precision = overlap / len(predicted_tokens)
            recall = overlap / len(expected_tokens)
            f1 = 2 * precision * recall / (precision + recall)
    return {"exact_match": exact, "token_f1": f1}


def aggregate_answer_scores(records: Iterable[dict[str, Any]]) -> dict[str, float | int | None]:
    scores = [answer_scores(record.get("response"), str(record.get("gt_answer", ""))) for record in records]
    valid: list[tuple[float, float]] = []
    for score in scores:
        exact = score["exact_match"]
        token_f1 = score["token_f1"]
        if exact is not None and token_f1 is not None:
            valid.append((exact, token_f1))
    if not valid:
        return {"sample_count": 0, "exact_match": None, "token_f1": None}
    return {
        "sample_count": len(valid),
        "exact_match": sum(exact for exact, _ in valid) / len(valid),
        "token_f1": sum(token_f1 for _, token_f1 in valid) / len(valid),
    }
