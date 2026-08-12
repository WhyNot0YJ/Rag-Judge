from pathlib import Path

import pytest

from rag_benchmark.evaluation.regression import compare_summaries


def test_regression_computes_numeric_delta(tmp_path: Path) -> None:
    baseline = tmp_path / "old.csv"
    candidate = tmp_path / "new.csv"
    baseline.write_text("experiment,token_f1\ne1_vector,0.4\n", encoding="utf-8")
    candidate.write_text("experiment,token_f1\ne1_vector,0.5\n", encoding="utf-8")
    result = compare_summaries(baseline, candidate)
    assert result["comparisons"][0]["metrics"]["token_f1"]["absolute_delta"] == pytest.approx(0.1)
