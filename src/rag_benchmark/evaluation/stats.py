from __future__ import annotations

import math
from collections.abc import Iterable


def percentile(values: Iterable[float | int | None], probability: float) -> float | None:
    clean = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not clean:
        return None
    if not 0 <= probability <= 1:
        raise ValueError("probability must be between 0 and 1")
    position = (len(clean) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return clean[lower]
    fraction = position - lower
    return clean[lower] * (1 - fraction) + clean[upper] * fraction


def latency_summary(values: Iterable[float | int | None]) -> dict[str, float | int | None]:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return {
        "sample_count": len(clean),
        "mean": (sum(clean) / len(clean)) if clean else None,
        "p50": percentile(clean, 0.5),
        "p95": percentile(clean, 0.95),
        "p99": percentile(clean, 0.99) if len(clean) >= 100 else None,
    }
