"""Deterministic, headless benchmark visualisations."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rag_benchmark.reporting.bad_cases import (
    is_closed_experiment,
    is_oracle_experiment,
    is_real_rag_experiment,
)

matplotlib = importlib.import_module("matplotlib")
matplotlib.use("Agg")
plt = importlib.import_module("matplotlib.pyplot")


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed


def _experiment_order(names: Sequence[str]) -> list[str]:
    known = {
        "e0_closed": 0,
        "e1_vector": 1,
        "e2_hybrid": 2,
        "e3_reranker": 3,
        "oracle": 4,
    }
    return sorted(names, key=lambda name: (known.get(name, 50), name))


def _save_placeholder(path: Path, title: str, message: str) -> None:
    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.set_title(title)
    axes.axis("off")
    axes.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _grouped_bars(
    path: Path,
    title: str,
    experiments: Sequence[str],
    series: Mapping[str, Sequence[float | None]],
    *,
    ylabel: str,
    ymax: float | None = None,
) -> None:
    if not experiments or not any(any(value is not None for value in values) for values in series.values()):
        _save_placeholder(path, title, "No applicable successful measurements are available.")
        return
    figure, axes = plt.subplots(figsize=(max(8.0, len(experiments) * 1.7), 5.0))
    x_positions = list(range(len(experiments)))
    names = list(series)
    width = 0.8 / max(len(names), 1)
    for series_index, name in enumerate(names):
        offset = (series_index - (len(names) - 1) / 2) * width
        values = series[name]
        drawn = [0.0 if value is None else value for value in values]
        bars = axes.bar(
            [position + offset for position in x_positions],
            drawn,
            width=width,
            label=name,
        )
        for bar, value in zip(bars, values, strict=True):
            if value is None:
                bar.set_alpha(0.15)
                continue
            axes.annotate(
                f"{value:.3g}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    axes.set_title(title)
    axes.set_ylabel(ylabel)
    axes.set_xticks(x_positions, experiments, rotation=20, ha="right")
    if ymax is not None:
        axes.set_ylim(0, ymax)
    axes.grid(axis="y", alpha=0.25)
    axes.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _ragchecker_f1(summary: Mapping[str, Any]) -> float | None:
    ragchecker = summary.get("ragchecker")
    metrics = ragchecker.get("metrics") if isinstance(ragchecker, Mapping) else None
    overall = metrics.get("overall_metrics") if isinstance(metrics, Mapping) else None
    value = _number(overall.get("f1")) if isinstance(overall, Mapping) else None
    return None if value is None else value / 100.0


def _best_real_rag(experiments: Mapping[str, Mapping[str, Any]]) -> str | None:
    judged: list[tuple[float, str]] = []
    lexical: list[tuple[float, str]] = []
    for name, summary in experiments.items():
        if not is_real_rag_experiment(name):
            continue
        score = _ragchecker_f1(summary)
        if score is not None:
            judged.append((score, name))
        else:
            answer = summary.get("answer_quality")
            score = _number(answer.get("token_f1")) if isinstance(answer, Mapping) else None
            if score is not None:
                lexical.append((score, name))
    candidates = judged or lexical
    return max(candidates)[1] if candidates else None


def generate_figures(
    experiments: Mapping[str, Mapping[str, Any]],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate the four required comparisons and cost only when complete."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}

    retrieval_names = _experiment_order([name for name in experiments if is_real_rag_experiment(name)])
    retrieval_series: dict[str, list[float | None]] = {
        "Hits@4": [],
        "Hits@10": [],
        "MRR@10": [],
        "MAP@10": [],
    }
    for name in retrieval_names:
        retrieval = experiments[name].get("retrieval")
        official = retrieval.get("official") if isinstance(retrieval, Mapping) else None
        metrics = official.get("metrics") if isinstance(official, Mapping) else None
        for metric in retrieval_series:
            retrieval_series[metric].append(
                _number(metrics.get(metric)) if isinstance(metrics, Mapping) else None
            )
    retrieval_path = figures_dir / "retrieval_metrics_comparison.png"
    _grouped_bars(
        retrieval_path,
        "Retrieval Metrics Comparison",
        retrieval_names,
        retrieval_series,
        ylabel="Score (0-1)",
        ymax=1.08,
    )
    generated["retrieval"] = str(retrieval_path)

    ordered = _experiment_order(list(experiments))
    answer_series: dict[str, list[float | None]] = {
        "Exact match": [],
        "Token F1": [],
        "RAGChecker overall F1": [],
    }
    for name in ordered:
        answer = experiments[name].get("answer_quality")
        answer_series["Exact match"].append(
            _number(answer.get("exact_match")) if isinstance(answer, Mapping) else None
        )
        answer_series["Token F1"].append(
            _number(answer.get("token_f1")) if isinstance(answer, Mapping) else None
        )
        answer_series["RAGChecker overall F1"].append(_ragchecker_f1(experiments[name]))
    answer_path = figures_dir / "answer_quality_comparison.png"
    _grouped_bars(
        answer_path,
        "Answer Quality Comparison",
        ordered,
        answer_series,
        ylabel="Score (0-1; RAGChecker divided by 100)",
        ymax=1.08,
    )
    generated["answer_quality"] = str(answer_path)

    closed = next((name for name in ordered if is_closed_experiment(name)), None)
    oracle = next((name for name in ordered if is_oracle_experiment(name)), None)
    best_real = _best_real_rag(experiments)
    comparison_names = [name for name in (closed, best_real, oracle) if name is not None]
    comparison_series: dict[str, list[float | None]] = {
        "Token F1": [],
        "RAGChecker overall F1": [],
    }
    for name in comparison_names:
        answer = experiments[name].get("answer_quality")
        comparison_series["Token F1"].append(
            _number(answer.get("token_f1")) if isinstance(answer, Mapping) else None
        )
        comparison_series["RAGChecker overall F1"].append(_ragchecker_f1(experiments[name]))
    comparison_path = figures_dir / "closed_real_oracle_comparison.png"
    _grouped_bars(
        comparison_path,
        "Closed vs Best Real RAG vs Oracle",
        comparison_names,
        comparison_series,
        ylabel="Score (0-1; RAGChecker divided by 100)",
        ymax=1.08,
    )
    generated["closed_real_oracle"] = str(comparison_path)

    latency_series: dict[str, list[float | None]] = {"P50": [], "P95": [], "P99": []}
    for name in ordered:
        latency = experiments[name].get("latency")
        total = latency.get("total") if isinstance(latency, Mapping) else None
        for label, metric in (("P50", "p50"), ("P95", "p95"), ("P99", "p99")):
            latency_series[label].append(_number(total.get(metric)) if isinstance(total, Mapping) else None)
    latency_path = figures_dir / "latency_comparison.png"
    _grouped_bars(
        latency_path,
        "End-to-End Latency Comparison",
        ordered,
        latency_series,
        ylabel="Milliseconds",
    )
    generated["latency"] = str(latency_path)

    complete_costs: list[float] = []
    all_costs_complete = bool(ordered)
    for name in ordered:
        cost = experiments[name].get("cost")
        complete = cost.get("complete") if isinstance(cost, Mapping) else False
        total = _number(cost.get("estimated_total")) if isinstance(cost, Mapping) else None
        if complete is not True or total is None:
            all_costs_complete = False
            break
        complete_costs.append(total)
    if all_costs_complete:
        cost_path = figures_dir / "cost_comparison.png"
        _grouped_bars(
            cost_path,
            "Estimated API Cost Comparison",
            ordered,
            {"Estimated total": complete_costs},
            ylabel=str(experiments[ordered[0]]["cost"].get("currency", "currency")),
        )
        generated["cost"] = str(cost_path)
    else:
        stale_cost_path = figures_dir / "cost_comparison.png"
        if stale_cost_path.is_file():
            stale_cost_path.unlink()
    return generated


__all__ = ["generate_figures"]
