from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from rag_benchmark.io import atomic_write_json, atomic_write_text
from rag_benchmark.settings import PROJECT_ROOT


def _read_summary(path: Path) -> dict[str, dict[str, Any]]:
    source = path / "summary.csv" if path.is_dir() else path
    rows: dict[str, dict[str, Any]] = {}
    with source.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            experiment = row.get("experiment")
            if experiment:
                rows[experiment] = row
    return rows


def _number(value: Any) -> float | None:
    if value in (None, "", "null", "None", "N/A"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def compare_summaries(baseline: Path, candidate: Path) -> dict[str, Any]:
    old = _read_summary(baseline)
    new = _read_summary(candidate)
    comparisons: list[dict[str, Any]] = []
    for experiment in sorted(set(old) | set(new)):
        fields = sorted(set(old.get(experiment, {})) | set(new.get(experiment, {})))
        deltas: dict[str, Any] = {}
        for field in fields:
            old_number = _number(old.get(experiment, {}).get(field))
            new_number = _number(new.get(experiment, {}).get(field))
            if old_number is not None and new_number is not None:
                deltas[field] = {
                    "baseline": old_number,
                    "candidate": new_number,
                    "absolute_delta": new_number - old_number,
                }
        comparisons.append({"experiment": experiment, "metrics": deltas})
    return {
        "baseline": str(baseline),
        "candidate": str(candidate),
        "comparisons": comparisons,
    }


def render_markdown(comparison: dict[str, Any]) -> str:
    lines = [
        "# Benchmark Regression Comparison",
        "",
        f"Baseline: `{comparison['baseline']}`  ",
        f"Candidate: `{comparison['candidate']}`",
        "",
        "| Experiment | Metric | Baseline | Candidate | Delta |",
        "|---|---|---:|---:|---:|",
    ]
    for item in comparison["comparisons"]:
        for metric, values in item["metrics"].items():
            lines.append(
                f"| {item['experiment']} | {metric} | {values['baseline']:.6g} | "
                f"{values['candidate']:.6g} | {values['absolute_delta']:+.6g} |"
            )
    if len(lines) == 7:
        lines.extend(["", "No comparable numeric metrics were found."])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare two generated benchmark summaries")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args(argv)
    comparison = compare_summaries(args.baseline, args.candidate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output_dir / "regression.json", comparison)
    atomic_write_text(args.output_dir / "regression.md", render_markdown(comparison))
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
