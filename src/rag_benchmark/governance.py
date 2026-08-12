"""Fail-closed controls for paid full benchmark execution."""

from __future__ import annotations

import math
import os


def require_full_benchmark_approval(*, cli_approved: bool) -> float:
    """Return the approved CNY ceiling or reject the 2,556-query run."""

    if not cli_approved:
        raise RuntimeError("Full benchmark requires --require-full-approval")
    if os.getenv("FULL_BENCHMARK_APPROVED", "").strip().lower() != "true":
        raise RuntimeError("FULL_BENCHMARK_APPROVED must be exactly true")
    raw_budget = os.getenv("FULL_BENCHMARK_BUDGET_CNY", "").strip()
    try:
        budget = float(raw_budget)
    except ValueError as exc:
        raise RuntimeError("FULL_BENCHMARK_BUDGET_CNY must be a positive number") from exc
    if not math.isfinite(budget) or budget <= 0:
        raise RuntimeError("FULL_BENCHMARK_BUDGET_CNY must be a positive number")
    return budget


__all__ = ["require_full_benchmark_approval"]
