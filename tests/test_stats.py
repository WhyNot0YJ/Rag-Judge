from rag_benchmark.evaluation.stats import latency_summary, percentile


def test_percentile_interpolates_and_p99_requires_enough_samples() -> None:
    assert percentile([1, 2, 3], 0.5) == 2
    assert latency_summary(range(10))["p99"] is None
    assert latency_summary(range(100))["p99"] is not None
