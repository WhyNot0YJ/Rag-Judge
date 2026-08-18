"""Generate reproducible benchmark summaries, figures, and bad-case reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from rag_benchmark.adapters.multihop import MultiHopAdapter
from rag_benchmark.adapters.ragchecker import METRIC_GROUPS, parse_ragchecker_metrics
from rag_benchmark.evaluation.answer import aggregate_answer_scores
from rag_benchmark.evaluation.regression import compare_summaries
from rag_benchmark.evaluation.regression import render_markdown as render_regression
from rag_benchmark.evaluation.retrieval import (
    EXTENSION_METRIC_NAMES,
    OFFICIAL_METRIC_NAMES,
    evaluate_results,
)
from rag_benchmark.evaluation.stats import latency_summary
from rag_benchmark.io import atomic_write_json, atomic_write_text, iter_jsonl, read_json
from rag_benchmark.reporting.bad_cases import (
    BAD_CASE_LABELS,
    extract_bad_cases,
    is_closed_experiment,
    is_oracle_experiment,
    is_real_rag_experiment,
)
from rag_benchmark.reporting.plots import generate_figures
from rag_benchmark.settings import DEFAULT_EXTERNAL_DIR, PROJECT_ROOT, load_local_env

ExperimentSources = Mapping[str, str | Path | Sequence[str | Path]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _normalise_experiment(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _as_paths(value: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(item) for item in value]


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        # Reports are publication artifacts. Do not serialize a contributor's
        # home/workspace path when an explicitly supplied artifact lives
        # outside this checkout.
        return f"<external>/{resolved.name}"


def _portable_metadata(value: Any, *, key: str = "") -> Any:
    """Remove machine-local paths from nested public report metadata."""

    if isinstance(value, Mapping):
        return {
            str(item_key): _portable_metadata(item_value, key=str(item_key))
            for item_key, item_value in value.items()
            if str(item_key).lower() not in {"path", "external_dir"}
        }
    if isinstance(value, list):
        return [_portable_metadata(item, key=key) for item in value]
    lowered = key.lower()
    is_path_field = lowered in {"ragchecker_output", "shard_directory"} or any(
        marker in lowered
        for marker in ("artifact", "directory", "output_path", "input_path", "source_path")
    )
    if isinstance(value, str) and is_path_field:
        return _display_path(Path(value))
    return value


def _load_latest_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    latest: dict[str, dict[str, Any]] = {}
    for record in iter_jsonl(path):
        record_id = record.get("id")
        if record_id in (None, ""):
            raise ValueError(f"Record in {path} has no id")
        latest[str(record_id)] = record
    return list(latest.values())


def load_result_artifacts(
    artifacts: ExperimentSources,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[str]], dict[str, list[str]]]:
    """Load resumable JSONL artifacts, retaining the last row for each id."""

    records_by_experiment: dict[str, list[dict[str, Any]]] = {}
    sources: dict[str, list[str]] = {}
    errors: dict[str, list[str]] = {}
    for experiment, raw_paths in artifacts.items():
        latest: dict[str, dict[str, Any]] = {}
        sources[experiment] = []
        errors[experiment] = []
        for path in _as_paths(raw_paths):
            sources[experiment].append(_display_path(path))
            try:
                records = _load_latest_jsonl(path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                errors[experiment].append(
                    f"{_display_path(path)}: {type(exc).__name__}: artifact could not be loaded"
                )
                continue
            for record in records:
                actual = record.get("experiment")
                if actual not in (None, "", experiment):
                    errors[experiment].append(
                        f"{_display_path(path)}: record {record.get('id')!r} declares experiment {actual!r}"
                    )
                    continue
                latest[str(record["id"])] = record
        records_by_experiment[experiment] = list(latest.values())
    return records_by_experiment, sources, errors


def discover_result_artifacts(
    results_dir: Path,
    *,
    exclude_experiments: Sequence[str] = (),
) -> dict[str, list[Path]]:
    """Discover one unambiguous JSONL artifact per experiment.

    Recursive discovery is convenient for an individual stage directory, but
    unsafe across smoke/validation/small or historical ablations. Fail closed
    instead of merging scientific runs that happen to share sample IDs.
    """

    discovered: dict[str, list[Path]] = {}
    excluded = set(exclude_experiments)
    artifact_directories: set[Path] = set()
    if not results_dir.exists():
        return discovered
    for path in sorted(results_dir.rglob("*.jsonl")):
        lowered_parts = {part.lower() for part in path.parts}
        if "shards" in lowered_parts or "ragchecker" in lowered_parts:
            continue
        try:
            records = _load_latest_jsonl(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid benchmark artifact {_display_path(path)}: {exc}") from exc
        if not records:
            raise RuntimeError(f"Empty benchmark artifact: {_display_path(path)}")
        experiments = {str(record.get("experiment")) for record in records if record.get("experiment")}
        if len(experiments) != 1:
            raise RuntimeError(
                f"Benchmark artifact {_display_path(path)} must declare exactly one experiment"
            )
        experiment = experiments.pop()
        if experiment in excluded:
            continue
        previous = discovered.get(experiment)
        if previous:
            raise RuntimeError(
                f"Ambiguous artifacts for {experiment!r} under {results_dir}: "
                f"{previous[0]} and {path}; select one stage/run directory explicitly"
            )
        discovered[experiment] = [path]
        artifact_directories.add(path.resolve().parent)
    if len(artifact_directories) > 1:
        directories = ", ".join(sorted(_display_path(path) for path in artifact_directories))
        raise RuntimeError(
            "Benchmark discovery crossed multiple stage/run directories: "
            f"{directories}; pass one stage/run directory"
        )
    return discovered


def _ragchecker_metadata_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.metadata.json")


def discover_ragchecker_artifacts(
    directory: Path,
    *,
    exclude_experiments: Sequence[str] = (),
) -> dict[str, Path]:
    discovered: dict[str, Path] = {}
    excluded = set(exclude_experiments)
    artifact_directories: set[Path] = set()
    if not directory.exists():
        return discovered
    for metadata_path in sorted(directory.rglob("*.metadata.json")):
        lowered_parts = {part.lower() for part in metadata_path.parts}
        if "shards" in lowered_parts or ".stability.repeat-" in metadata_path.name:
            continue
        try:
            metadata = read_json(metadata_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(metadata, Mapping) or not metadata.get("experiment"):
            continue
        output = metadata.get("ragchecker_output")
        candidate = (
            Path(str(output))
            if output
            else metadata_path.with_name(metadata_path.name.removesuffix(".metadata.json") + ".json")
        )
        if candidate.exists():
            experiment = str(metadata["experiment"])
            if experiment in excluded:
                continue
            previous = discovered.get(experiment)
            if previous is not None and previous.resolve() != candidate.resolve():
                raise RuntimeError(
                    f"Ambiguous RAGChecker artifacts for {experiment!r} under {directory}: "
                    f"{previous} and {candidate}; select one stage/run directory explicitly"
                )
            discovered[experiment] = candidate
            artifact_directories.add(candidate.resolve().parent)
    if len(artifact_directories) > 1:
        directories = ", ".join(sorted(_display_path(path) for path in artifact_directories))
        raise RuntimeError(
            "RAGChecker discovery crossed multiple stage/run directories: "
            f"{directories}; pass one stage/run directory"
        )
    return discovered


def load_ragchecker_artifacts(
    artifacts: Mapping[str, str | Path],
) -> tuple[
    dict[str, Mapping[str, Any] | None],
    dict[str, Mapping[str, Any] | None],
    dict[str, list[str]],
]:
    payloads: dict[str, Mapping[str, Any] | None] = {}
    metadata_by_experiment: dict[str, Mapping[str, Any] | None] = {}
    errors: dict[str, list[str]] = {}
    for experiment, raw_path in artifacts.items():
        path = Path(raw_path)
        errors[experiment] = []
        try:
            payload = read_json(path)
            if not isinstance(payload, Mapping):
                raise ValueError("RAGChecker artifact must contain a JSON object")
            payloads[experiment] = payload
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            payloads[experiment] = None
            errors[experiment].append(
                f"{_display_path(path)}: {type(exc).__name__}: artifact could not be loaded"
            )
        metadata_path = _ragchecker_metadata_path(path)
        try:
            metadata = read_json(metadata_path)
            metadata_by_experiment[experiment] = metadata if isinstance(metadata, Mapping) else None
        except (OSError, ValueError, json.JSONDecodeError):
            metadata_by_experiment[experiment] = None
    return payloads, metadata_by_experiment, errors


def _empty_retrieval(status: str, reason: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": status,
        "reason": reason,
        "total_records": 0,
        "evaluated_queries": 0,
        "excluded_null_queries": 0,
        "official": {
            "source": "MultiHop-RAG retrieval_evaluate.py",
            "metrics": {name: None for name in OFFICIAL_METRIC_NAMES},
        },
        "extensions": {
            "methodology": "Integration extension; unavailable for this artifact.",
            "metrics": {name: None for name in EXTENSION_METRIC_NAMES},
        },
    }


def _aggregate_retrieval(experiment: str, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if is_closed_experiment(experiment) or is_oracle_experiment(experiment):
        return _empty_retrieval("not_applicable", "Experiment bypasses the retriever.")
    successful = [record for record in records if record.get("status", "ok") == "ok"]
    if not successful:
        return _empty_retrieval("no_successful_records", "No successful retrieval artifacts.")
    try:
        return evaluate_results(successful)
    except (TypeError, ValueError) as exc:
        unavailable = _empty_retrieval("invalid_artifact", "Retrieval evaluator rejected the artifact.")
        unavailable["error"] = f"{type(exc).__name__}: {exc}"
        unavailable["total_records"] = len(successful)
        return unavailable


def _aggregate_ragchecker(
    experiment: str,
    payload: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None,
    errors: Sequence[str],
) -> dict[str, Any]:
    empty = parse_ragchecker_metrics({}, metric_selector=None)
    stability = _load_stability(metadata)
    if payload is None:
        return {
            "status": "missing" if not errors else "invalid_artifact",
            "metrics": empty,
            "query_count": 0,
            "errors": list(errors),
            "metadata": _portable_metadata(dict(metadata or {})),
            "stability": stability,
        }
    metrics = parse_ragchecker_metrics(payload)
    raw_results = payload.get("results")
    query_count = len(raw_results) if isinstance(raw_results, list) else 0
    any_metric = any(value is not None for group in metrics.values() for value in group.values())
    if is_closed_experiment(experiment):
        for group in ("retriever_metrics", "generator_metrics"):
            metrics[group] = {name: None for name in METRIC_GROUPS[group]}
    return {
        "status": "ok" if any_metric else "no_metrics",
        "metrics": metrics,
        "query_count": query_count,
        "errors": list(errors),
        "metadata": _portable_metadata(dict(metadata or {})),
        "stability": stability,
    }


def _load_stability(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(metadata, Mapping) or not metadata.get("stability_artifact"):
        return {"status": "not_run", "artifact": None}
    path = Path(str(metadata["stability_artifact"]))
    try:
        payload = read_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "status": "invalid_artifact",
            "artifact": _display_path(path),
            "error": f"{type(exc).__name__}: artifact could not be loaded",
        }
    if not isinstance(payload, Mapping):
        return {
            "status": "invalid_artifact",
            "artifact": _display_path(path),
            "error": "Stability artifact is not a JSON object.",
        }
    return {
        "status": "ok",
        "artifact": _display_path(path),
        "sample_size": payload.get("sample_size"),
        "repeats": payload.get("repeats"),
        "metric_drift": payload.get("metric_drift"),
        "judge": payload.get("judge"),
    }


def _complete_sum(values: Sequence[Any], expected: int) -> tuple[int | None, int]:
    if expected <= 0:
        return None, 0
    clean: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        clean.append(value)
    return (sum(clean) if len(clean) == expected else None, len(clean))


def _nested_usage(record: Mapping[str, Any], component: str, field: str) -> Any:
    metadata = record.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    usage = metadata.get("usage")
    component_usage = usage.get(component) if isinstance(usage, Mapping) else None
    if isinstance(component_usage, Mapping) and field in component_usage:
        return component_usage.get(field)
    return metadata.get(f"{component}_{field}")


def _aggregate_usage(
    experiment: str,
    records: Sequence[Mapping[str, Any]],
    ragchecker: Mapping[str, Any],
) -> dict[str, Any]:
    successful = [record for record in records if record.get("status", "ok") == "ok"]
    generator_records = [record for record in successful if isinstance(record.get("response"), str)]
    generator_input, generator_input_coverage = _complete_sum(
        [record.get("input_tokens") for record in generator_records], len(generator_records)
    )
    generator_output, generator_output_coverage = _complete_sum(
        [record.get("output_tokens") for record in generator_records], len(generator_records)
    )

    judge_metadata = ragchecker.get("metadata")
    judge = judge_metadata.get("judge") if isinstance(judge_metadata, Mapping) else None
    if not isinstance(judge, Mapping):
        judge = {}

    result = {
        "generator": {
            "calls": len(generator_records),
            "input_tokens": generator_input,
            "output_tokens": generator_output,
            "input_token_coverage": generator_input_coverage,
            "output_token_coverage": generator_output_coverage,
            "expected_token_records": len(generator_records),
        },
        "judge": {
            "calls": judge.get("calls"),
            "input_tokens": judge.get("input_tokens"),
            "output_tokens": judge.get("output_tokens"),
            "total_tokens": judge.get("total_tokens"),
        },
    }
    for component in ("embedding", "rerank"):
        applicable = is_real_rag_experiment(experiment) and (
            component == "embedding"
            or any(record.get("rerank_model") not in (None, "") for record in successful)
            or "rerank" in _normalise_experiment(experiment)
        )
        raw_tokens = [_nested_usage(record, component, "input_tokens") for record in successful]
        tokens, coverage = _complete_sum(raw_tokens, len(successful)) if applicable else (0, 0)
        raw_calls = [_nested_usage(record, component, "calls") for record in successful]
        calls, call_coverage = _complete_sum(raw_calls, len(successful)) if applicable else (0, 0)
        result[component] = {
            "applicable": applicable,
            "calls": calls,
            "input_tokens": tokens,
            "token_coverage": coverage,
            "call_coverage": call_coverage,
            "expected_records": len(successful) if applicable else 0,
        }
    return result


def _price_pair(model_prices: Mapping[str, Any], component: str) -> tuple[float | None, float | None, str]:
    input_price = _finite(model_prices.get("input", model_prices.get("input_le_256k")))
    if component in {"embedding", "rerank"}:
        return input_price, None, "input"
    output_price = _finite(
        model_prices.get(
            "output_non_thinking",
            model_prices.get("output", model_prices.get("output_le_256k")),
        )
    )
    tier = "non-thinking" if "output_non_thinking" in model_prices else "<=256k"
    return input_price, output_price, tier


def _component_cost(
    usage: Mapping[str, Any],
    model: str | None,
    component: str,
    region_prices: Mapping[str, Any],
) -> dict[str, Any]:
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    model_prices = region_prices.get(model) if model else None
    if not isinstance(model_prices, Mapping):
        return {
            "model": model,
            "estimated_cost": None,
            "complete": False,
            "reason": "Model pricing is unavailable for the selected region.",
        }
    input_price, output_price, tier = _price_pair(model_prices, component)
    if not isinstance(input_tokens, int) or input_price is None:
        return {
            "model": model,
            "estimated_cost": None,
            "complete": False,
            "reason": "Complete input-token telemetry is unavailable.",
            "pricing_tier": tier,
        }
    estimated = input_tokens * input_price / 1_000_000
    if component not in {"embedding", "rerank"}:
        if not isinstance(output_tokens, int) or output_price is None:
            return {
                "model": model,
                "estimated_cost": None,
                "complete": False,
                "reason": "Complete output-token telemetry is unavailable.",
                "pricing_tier": tier,
            }
        estimated += output_tokens * output_price / 1_000_000
    return {
        "model": model,
        "estimated_cost": estimated,
        "complete": True,
        "reason": None,
        "pricing_tier": tier,
    }


def _aggregate_cost(
    experiment: str,
    usage: Mapping[str, Any],
    models: Mapping[str, Any],
    pricing: Mapping[str, Any] | None,
    region: str | None,
    ragchecker_status: str,
) -> dict[str, Any]:
    currency = pricing.get("currency") if isinstance(pricing, Mapping) else None
    timestamp = pricing.get("pricing_timestamp") if isinstance(pricing, Mapping) else None
    regions = pricing.get("regions") if isinstance(pricing, Mapping) else None
    region_prices = regions.get(region) if isinstance(regions, Mapping) and region else None
    if not isinstance(region_prices, Mapping):
        return {
            "complete": False,
            "estimated_total": None,
            "estimated_known_total": None,
            "currency": currency,
            "pricing_timestamp": timestamp,
            "region": region,
            "components": {},
            "reasons": ["Pricing is unavailable for the selected or unspecified region."],
        }

    required = ["generator", "judge"]
    if is_real_rag_experiment(experiment):
        required.append("embedding")
    rerank = usage.get("rerank")
    if isinstance(rerank, Mapping) and rerank.get("applicable") is True:
        required.append("rerank")
    components: dict[str, Any] = {}
    reasons: list[str] = []
    for component in required:
        if component == "judge" and ragchecker_status != "ok":
            item = {
                "model": models.get("judge"),
                "estimated_cost": None,
                "complete": False,
                "reason": "RAGChecker evaluation is incomplete or missing.",
            }
        else:
            component_usage = usage.get(component)
            item = _component_cost(
                component_usage if isinstance(component_usage, Mapping) else {},
                str(models.get(component)) if models.get(component) else None,
                component,
                region_prices,
            )
        components[component] = item
        if item.get("complete") is not True:
            reasons.append(f"{component}: {item.get('reason')}")
    known_values = [
        _finite(item.get("estimated_cost"))
        for item in components.values()
        if item.get("estimated_cost") is not None
    ]
    complete = not reasons
    known_total = sum(value for value in known_values if value is not None) if known_values else None
    return {
        "complete": complete,
        "estimated_total": known_total if complete else None,
        "estimated_known_total": known_total,
        "currency": currency,
        "pricing_timestamp": timestamp,
        "region": region,
        "unit": pricing.get("unit") if isinstance(pricing, Mapping) else None,
        "components": components,
        "reasons": reasons,
    }


def _experiment_models(
    records: Sequence[Mapping[str, Any]],
    ragchecker: Mapping[str, Any],
) -> dict[str, str | None]:
    def unique(field: str) -> str | None:
        values = sorted({str(record[field]) for record in records if record.get(field) not in (None, "")})
        return ", ".join(values) if values else None

    metadata = ragchecker.get("metadata")
    judge = metadata.get("judge") if isinstance(metadata, Mapping) else None
    judge_model = judge.get("model") if isinstance(judge, Mapping) else None
    return {
        "generator": unique("generator_model"),
        "embedding": unique("embedding_model"),
        "rerank": unique("rerank_model"),
        "judge": str(judge_model) if judge_model not in (None, "") else None,
    }


def aggregate_experiment(
    experiment: str,
    records: Sequence[Mapping[str, Any]],
    *,
    sources: Sequence[str],
    input_errors: Sequence[str],
    ragchecker_payload: Mapping[str, Any] | None,
    ragchecker_metadata: Mapping[str, Any] | None,
    ragchecker_errors: Sequence[str],
    pricing: Mapping[str, Any] | None,
    region: str | None,
) -> dict[str, Any]:
    successful = [record for record in records if record.get("status", "ok") == "ok"]
    failed = [record for record in records if record.get("status", "ok") != "ok"]
    answer_quality = aggregate_answer_scores([dict(record) for record in successful])
    retrieval = _aggregate_retrieval(experiment, records)
    ragchecker = _aggregate_ragchecker(
        experiment,
        ragchecker_payload,
        ragchecker_metadata,
        ragchecker_errors,
    )
    latency: dict[str, dict[str, Any]] = {
        field.removesuffix("_latency_ms"): latency_summary(record.get(field) for record in successful)
        for field in (
            "retrieval_latency_ms",
            "rerank_latency_ms",
            "generation_latency_ms",
            "total_latency_ms",
        )
    }
    judge_meta = ragchecker_metadata.get("judge") if isinstance(ragchecker_metadata, Mapping) else None
    judge_total = (
        _finite(judge_meta.get("evaluation_latency_ms")) if isinstance(judge_meta, Mapping) else None
    )
    latency["ragchecker"] = {
        "sample_count": ragchecker.get("query_count", 0),
        "total": judge_total,
        "mean_per_query": (
            judge_total / int(ragchecker["query_count"])
            if judge_total is not None and ragchecker.get("query_count")
            else None
        ),
        "p50": None,
        "p95": None,
        "p99": None,
        "note": "RAGChecker exposes aggregate evaluation time, not a per-query latency distribution.",
    }
    models = _experiment_models(records, ragchecker)
    usage = _aggregate_usage(experiment, records, ragchecker)
    cost = _aggregate_cost(
        experiment,
        usage,
        models,
        pricing,
        region,
        str(ragchecker["status"]),
    )
    return {
        "experiment": experiment,
        "source_artifacts": list(sources),
        "input_errors": list(input_errors),
        "record_count": len(records),
        "successful_records": len(successful),
        "failed_records": len(failed),
        "status": ("empty" if not records else "partial" if failed or input_errors else "complete"),
        "answer_quality": answer_quality,
        "retrieval": retrieval,
        "ragchecker": ragchecker,
        "latency": latency,
        "usage": usage,
        "cost": cost,
        "models": models,
    }


def _load_yaml_mapping(path: Path | None) -> Mapping[str, Any] | None:
    if path is None or not path.exists():
        return None
    with path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    return loaded if isinstance(loaded, Mapping) else None


def _git_commit(directory: Path) -> str | None:
    try:
        process = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = process.stdout.strip()
    return value if process.returncode == 0 and value else None


def _default_environment() -> dict[str, Any]:
    docker_version: str | None = None
    try:
        process = subprocess.run(
            ["docker", "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if process.returncode == 0 and process.stdout.strip():
            docker_version = process.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "os": platform.platform(),
        "cpu": platform.processor() or None,
        "ram_gib": round(psutil.virtual_memory().total / (1024**3), 2),
        "python": platform.python_version(),
        "docker": docker_version,
    }


def _default_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"integration_repo": _git_commit(PROJECT_ROOT)}
    lock = _load_yaml_mapping(PROJECT_ROOT / "upstreams.lock.yaml")
    repositories = lock.get("repositories") if isinstance(lock, Mapping) else None
    if isinstance(repositories, Mapping):
        for name, item in repositories.items():
            if isinstance(item, Mapping):
                versions[str(name)] = item.get("commit")
    return versions


def _current_upstream_integrity() -> dict[str, Any]:
    """Read-only final integrity check with publication-safe metadata."""

    lock = _load_yaml_mapping(PROJECT_ROOT / "upstreams.lock.yaml")
    repositories = lock.get("repositories") if isinstance(lock, Mapping) else None
    if not isinstance(repositories, Mapping):
        return {
            "status": "unavailable",
            "all_clean_and_locked": False,
            "repositories": {},
            "reason": "upstreams.lock.yaml is missing or invalid",
        }
    output: dict[str, Any] = {}
    all_clean_and_locked = True
    for name, raw_spec in repositories.items():
        spec = raw_spec if isinstance(raw_spec, Mapping) else {}
        directory = DEFAULT_EXTERNAL_DIR / str(spec.get("directory", name))
        expected = str(spec.get("commit") or "")
        present = (directory / ".git").is_dir()
        actual: str | None = None
        clean = False
        locked = False
        if present:
            status = subprocess.run(
                ["git", "-C", str(directory), "status", "--porcelain"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            diff = subprocess.run(
                ["git", "-C", str(directory), "diff", "--exit-code"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            actual = _git_commit(directory)
            clean = status.returncode == 0 and not status.stdout.strip() and diff.returncode == 0
            locked = bool(expected) and actual == expected
        record = {
            "present": present,
            "expected_commit": expected or None,
            "actual_commit": actual,
            "locked": locked,
            "clean": clean,
            "modified": not clean,
        }
        output[str(name)] = record
        all_clean_and_locked = all_clean_and_locked and present and clean and locked
    return {
        "status": "pass" if all_clean_and_locked else "fail",
        "all_clean_and_locked": all_clean_and_locked,
        "repositories": output,
    }


def _current_dataset_validation() -> dict[str, Any]:
    """Validate the checksum-pinned dataset without mutating either upstream."""

    lock = _load_yaml_mapping(PROJECT_ROOT / "upstreams.lock.yaml")
    dataset = lock.get("dataset") if isinstance(lock, Mapping) else None
    revision = dataset.get("revision") if isinstance(dataset, Mapping) else None
    if not revision:
        return {
            "status": "unavailable",
            "valid": False,
            "official_complete": False,
            "reason": "Pinned dataset revision is unavailable",
        }
    root = PROJECT_ROOT / "data" / "raw" / "multihop" / str(revision)
    qa_path = root / "MultiHopRAG.json"
    corpus_path = root / "corpus.json"
    if not qa_path.is_file() or not corpus_path.is_file():
        return {
            "status": "unavailable",
            "valid": False,
            "official_complete": False,
            "reason": "Pinned dataset files are not bootstrapped",
        }
    files = dataset.get("files") if isinstance(dataset, Mapping) else None
    if not isinstance(files, Mapping):
        return {
            "status": "unavailable",
            "valid": False,
            "official_complete": False,
            "reason": "Pinned dataset checksums are unavailable",
        }
    checksum_status: dict[str, Any] = {}
    for filename, raw_spec in files.items():
        spec = raw_spec if isinstance(raw_spec, Mapping) else {}
        path = root / str(filename)
        digest = hashlib.sha256()
        if not path.is_file():
            checksum_status[str(filename)] = {"verified": False, "reason": "missing"}
            continue
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        expected_size = spec.get("size")
        expected_sha = spec.get("sha256")
        checksum_status[str(filename)] = {
            "verified": path.stat().st_size == expected_size and digest.hexdigest() == expected_sha,
            "size": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }
    if not checksum_status or not all(
        isinstance(item, Mapping) and item.get("verified") is True
        for item in checksum_status.values()
    ):
        return {
            "status": "fail",
            "valid": False,
            "official_complete": False,
            "reason": "Pinned dataset checksum verification failed",
            "files": checksum_status,
        }
    try:
        validation = MultiHopAdapter(qa_path, corpus_path).validate()
    except (OSError, TypeError, ValueError) as exc:
        return {
            "status": "fail",
            "valid": False,
            "official_complete": False,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    output = dict(validation)
    output["status"] = (
        "pass" if validation.get("valid") is True and validation.get("official_complete") is True else "fail"
    )
    report_path = PROJECT_ROOT / "reports" / "dataset_validation.md"
    if report_path.is_file():
        output["report_artifact"] = _display_path(report_path)
    output["files"] = checksum_status
    return output


def _dataset_summary(
    records_by_experiment: Mapping[str, Sequence[Mapping[str, Any]]],
    supplied: Mapping[str, Any] | None,
) -> dict[str, Any]:
    samples: dict[str, Mapping[str, Any]] = {}
    for records in records_by_experiment.values():
        for record in records:
            if record.get("id") not in (None, ""):
                samples.setdefault(str(record["id"]), record)
    question_types = Counter(
        str(record.get("question_type") or record.get("metadata", {}).get("question_type"))
        for record in samples.values()
        if record.get("question_type")
        or (isinstance(record.get("metadata"), Mapping) and record["metadata"].get("question_type"))
    )
    evidence_occurrences = sum(
        len(record.get("gold_evidence", []))
        for record in samples.values()
        if isinstance(record.get("gold_evidence", []), Sequence)
    )
    unique_gold_documents = {
        str(evidence.get("document_id"))
        for record in samples.values()
        for evidence in record.get("gold_evidence", [])
        if isinstance(evidence, Mapping) and evidence.get("document_id") not in (None, "")
    }
    output = {
        "query_count_in_run": len(samples),
        "document_count": None,
        "question_types_in_run": dict(sorted(question_types.items())),
        "evidence_occurrences_in_run": evidence_occurrences,
        "unique_gold_documents_in_run": len(unique_gold_documents),
    }
    if supplied:
        queries = supplied.get("queries")
        documents = supplied.get("documents")
        evidence = supplied.get("evidence")
        if isinstance(queries, Mapping):
            output["query_count"] = queries.get("count")
            output["question_types"] = queries.get("question_types")
        if isinstance(documents, Mapping):
            output["document_count"] = documents.get("count")
        if isinstance(evidence, Mapping):
            output["evidence_count"] = evidence.get("count")
        for key in ("query_count", "document_count", "question_types", "evidence_count"):
            if key in supplied:
                output[key] = supplied[key]
    return output


def _merge_context(
    records_by_experiment: Mapping[str, Sequence[Mapping[str, Any]]],
    metadata: Mapping[str, Any] | None,
    region: str | None,
    *,
    collect_release_integrity: bool,
) -> dict[str, Any]:
    supplied_environment = metadata.get("environment") if isinstance(metadata, Mapping) else None
    supplied_versions = metadata.get("versions") if isinstance(metadata, Mapping) else None
    supplied_dataset = metadata.get("dataset") if isinstance(metadata, Mapping) else None
    supplied_dataset_validation = (
        metadata.get("dataset_validation") if isinstance(metadata, Mapping) else None
    )
    supplied_upstream_integrity = (
        metadata.get("upstream_integrity") if isinstance(metadata, Mapping) else None
    )
    environment = _default_environment()
    if isinstance(supplied_environment, Mapping):
        environment.update(supplied_environment)
    versions = _default_versions()
    if isinstance(supplied_versions, Mapping):
        versions.update(supplied_versions)
    dataset_validation = (
        _current_dataset_validation()
        if collect_release_integrity
        else dict(supplied_dataset_validation)
        if isinstance(supplied_dataset_validation, Mapping)
        else {"status": "not_collected", "valid": None, "official_complete": None}
    )
    upstream_integrity = (
        _current_upstream_integrity()
        if collect_release_integrity
        else dict(supplied_upstream_integrity)
        if isinstance(supplied_upstream_integrity, Mapping)
        else {"status": "not_collected", "all_clean_and_locked": None, "repositories": {}}
    )
    dataset_source = (
        supplied_dataset
        if isinstance(supplied_dataset, Mapping)
        else dataset_validation
        if isinstance(dataset_validation, Mapping)
        else None
    )
    reserved = {
        "environment",
        "versions",
        "dataset",
        "dataset_validation",
        "upstream_integrity",
    }
    run_metadata = {
        str(key): value
        for key, value in (metadata.items() if isinstance(metadata, Mapping) else ())
        if str(key) not in reserved
    }
    return {
        "environment": environment,
        "versions": versions,
        "dataset": _dataset_summary(
            records_by_experiment,
            dataset_source if isinstance(dataset_source, Mapping) else None,
        ),
        "dataset_validation": _portable_metadata(dataset_validation),
        "upstream_integrity": _portable_metadata(upstream_integrity),
        "run": _portable_metadata(run_metadata),
        "bailian_region": region,
    }


def _primary_quality(summary: Mapping[str, Any]) -> tuple[float | None, str]:
    ragchecker = summary.get("ragchecker")
    metrics = ragchecker.get("metrics") if isinstance(ragchecker, Mapping) else None
    overall = metrics.get("overall_metrics") if isinstance(metrics, Mapping) else None
    f1 = _finite(overall.get("f1")) if isinstance(overall, Mapping) else None
    if f1 is not None:
        return f1, "RAGChecker overall f1 (0-100)"
    answer = summary.get("answer_quality")
    token_f1 = _finite(answer.get("token_f1")) if isinstance(answer, Mapping) else None
    return (token_f1 * 100, "lexical token F1 (0-100)") if token_f1 is not None else (None, "unavailable")


def _find_experiment(
    experiments: Mapping[str, Mapping[str, Any]],
    kind: str,
) -> str | None:
    names = list(experiments)
    if kind == "closed":
        return next((name for name in names if is_closed_experiment(name)), None)
    if kind == "oracle":
        return next((name for name in names if is_oracle_experiment(name)), None)
    if kind == "vector":
        return next((name for name in names if "vector" in _normalise_experiment(name)), None)
    if kind == "hybrid":
        return next(
            (
                name
                for name in names
                if "hybrid" in _normalise_experiment(name) and "rerank" not in _normalise_experiment(name)
            ),
            None,
        )
    if kind == "reranker":
        return next((name for name in names if "rerank" in _normalise_experiment(name)), None)
    return None


def _comparison(
    experiments: Mapping[str, Mapping[str, Any]],
    baseline: str | None,
    candidate: str | None,
) -> dict[str, Any]:
    if baseline is None or candidate is None:
        return {"status": "unavailable", "baseline": baseline, "candidate": candidate}
    old_value, old_metric = _primary_quality(experiments[baseline])
    new_value, new_metric = _primary_quality(experiments[candidate])
    if old_value is None or new_value is None or old_metric != new_metric:
        return {
            "status": "unavailable",
            "baseline": baseline,
            "candidate": candidate,
            "reason": "A common answer-quality metric is unavailable.",
        }
    delta = new_value - old_value
    return {
        "status": "higher" if delta > 0 else "lower" if delta < 0 else "equal",
        "baseline": baseline,
        "candidate": candidate,
        "metric": old_metric,
        "baseline_value": old_value,
        "candidate_value": new_value,
        "delta_percentage_points": delta,
    }


def build_findings(experiments: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    closed = _find_experiment(experiments, "closed")
    oracle = _find_experiment(experiments, "oracle")
    vector = _find_experiment(experiments, "vector")
    hybrid = _find_experiment(experiments, "hybrid")
    reranker = _find_experiment(experiments, "reranker")
    judged_real_candidates: list[tuple[float, str]] = []
    lexical_real_candidates: list[tuple[float, str]] = []
    for name, summary in experiments.items():
        if not is_real_rag_experiment(name):
            continue
        value, metric = _primary_quality(summary)
        if value is not None:
            target = (
                judged_real_candidates
                if metric == "RAGChecker overall f1 (0-100)"
                else lexical_real_candidates
            )
            target.append((value, name))
    real_candidates = judged_real_candidates or lexical_real_candidates
    best_real = max(real_candidates)[1] if real_candidates else None
    oracle_value = None
    if oracle is not None:
        ragchecker = experiments[oracle].get("ragchecker")
        metrics = ragchecker.get("metrics") if isinstance(ragchecker, Mapping) else None
        overall = metrics.get("overall_metrics") if isinstance(metrics, Mapping) else None
        oracle_value = _finite(overall.get("f1")) if isinstance(overall, Mapping) else None
    return {
        "best_real_rag": best_real,
        "rag_gain": _comparison(experiments, closed, best_real),
        "hybrid_vs_vector": _comparison(experiments, vector, hybrid),
        "reranker_vs_hybrid": _comparison(experiments, hybrid, reranker),
        "retrieval_gap": _comparison(experiments, best_real, oracle),
        "generator_bottleneck": (
            {
                "status": "measurable",
                "oracle_ragchecker_f1": oracle_value,
                "gap_to_perfect_percentage_points": 100.0 - oracle_value,
                "interpretation": (
                    "Oracle evidence bypasses retrieval; the remaining non-perfect score is attributable "
                    "to generator, prompt, reasoning, or judge disagreement rather than retrieval."
                ),
            }
            if oracle_value is not None
            else {"status": "unavailable", "reason": "Oracle RAGChecker overall f1 is unavailable."}
        ),
    }


def _summary_row(name: str, summary: Mapping[str, Any]) -> dict[str, Any]:
    answer = summary["answer_quality"]
    retrieval = summary["retrieval"]
    official = retrieval["official"]["metrics"]
    extensions = retrieval["extensions"]["metrics"]
    ragchecker = summary["ragchecker"]["metrics"]
    latency = summary["latency"]
    usage = summary["usage"]
    row: dict[str, Any] = {
        "experiment": name,
        "status": summary["status"],
        "record_count": summary["record_count"],
        "successful_records": summary["successful_records"],
        "failed_records": summary["failed_records"],
        "answer_sample_count": answer["sample_count"],
        "exact_match": answer["exact_match"],
        "token_f1": answer["token_f1"],
        "hits_at_4": official.get("Hits@4"),
        "hits_at_10": official.get("Hits@10"),
        "mrr_at_10": official.get("MRR@10"),
        "map_at_10": official.get("MAP@10"),
        "evidence_recall_at_4": extensions.get("EvidenceRecall@4"),
        "evidence_recall_at_10": extensions.get("EvidenceRecall@10"),
    }
    for group, metric_names in METRIC_GROUPS.items():
        for metric in metric_names:
            row[f"ragchecker_{metric}"] = ragchecker[group][metric]
    for phase in ("retrieval", "rerank", "generation", "total"):
        for percentile_name in ("mean", "p50", "p95", "p99"):
            row[f"{phase}_latency_{percentile_name}_ms"] = latency[phase][percentile_name]
    row.update(
        {
            "generator_calls": usage["generator"]["calls"],
            "generator_input_tokens": usage["generator"]["input_tokens"],
            "generator_output_tokens": usage["generator"]["output_tokens"],
            "judge_calls": usage["judge"]["calls"],
            "judge_input_tokens": usage["judge"]["input_tokens"],
            "judge_output_tokens": usage["judge"]["output_tokens"],
            "embedding_calls": usage["embedding"]["calls"],
            "rerank_calls": usage["rerank"]["calls"],
            "cost_complete": summary["cost"]["complete"],
            "estimated_cost": summary["cost"]["estimated_total"],
            "currency": summary["cost"]["currency"],
        }
    )
    return row


def write_summary_csv(path: Path, experiments: Mapping[str, Mapping[str, Any]]) -> None:
    rows = [_summary_row(name, summary) for name, summary in sorted(experiments.items())]
    if not rows:
        rows = [{"experiment": "", "status": "no_experiments"}]
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames.extend(name for name in row if name not in fieldnames)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, stream.getvalue())


def _cell(value: Any, *, scale: float = 1.0, digits: int = 3) -> str:
    number = _finite(value)
    if number is None:
        if value in (None, ""):
            return "N/A"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return f"{number * scale:.{digits}f}"


def _comparison_text(value: Mapping[str, Any]) -> str:
    if value.get("status") == "unavailable":
        return "Unavailable: " + str(value.get("reason", "required experiments or metrics are missing"))
    return (
        f"{value['candidate']} is {value['status']} than {value['baseline']} by "
        f"{value['delta_percentage_points']:+.2f} percentage points on {value['metric']}."
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    context = report["context"]
    experiments = report["experiments"]
    lines = [
        "# RAGFlow MultiHop-RAG Benchmark Report",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "> Missing measurements are reported as `N/A`; they are never replaced with zero.",
        "",
        "## Environment",
        "",
        "| OS | CPU | RAM (GiB) | Docker | Python |",
        "|---|---|---:|---|---|",
        (
            f"| {_cell(context['environment'].get('os'))} | {_cell(context['environment'].get('cpu'))} | "
            f"{_cell(context['environment'].get('ram_gib'), digits=2)} | "
            f"{_cell(context['environment'].get('docker'))} | "
            f"{_cell(context['environment'].get('python'))} |"
        ),
        "",
        "## Versions",
        "",
        "| Component | Commit |",
        "|---|---|",
    ]
    for component, commit in sorted(context["versions"].items()):
        lines.append(f"| {component} | {_cell(commit)} |")
    upstream_integrity = context.get("upstream_integrity")
    repositories = (
        upstream_integrity.get("repositories")
        if isinstance(upstream_integrity, Mapping)
        else None
    )
    display_names = {
        "ragflow": "RAGFlow",
        "multihop_rag": "MultiHop-RAG",
        "ragchecker": "RAGChecker",
    }
    lines.extend(["", "## Upstream Integrity", ""])
    if isinstance(repositories, Mapping) and repositories:
        lines.extend(
            [
                "| Upstream | Expected commit | Actual commit | Locked | Modified |",
                "|---|---|---|---|---|",
            ]
        )
        for name, raw_record in sorted(repositories.items()):
            record = raw_record if isinstance(raw_record, Mapping) else {}
            modified = "NO" if record.get("clean") is True else "YES"
            label = display_names.get(str(name), str(name))
            lines.append(
                f"| {label} | {_cell(record.get('expected_commit'))} | "
                f"{_cell(record.get('actual_commit'))} | {_cell(record.get('locked'))} | {modified} |"
            )
        lines.append("")
        for name in ("ragflow", "multihop_rag", "ragchecker"):
            raw_record = repositories.get(name)
            record = raw_record if isinstance(raw_record, Mapping) else {}
            modified = "NO" if record.get("clean") is True else "YES"
            lines.append(f"{display_names[name]} upstream modified: {modified}")
    else:
        lines.append("Upstream integrity was not collected for this non-release report.")
    lines.extend(
        [
            "",
            "## Model Configuration",
            "",
            f"Bailian region: `{_cell(context.get('bailian_region'))}`",
            "",
            "| Experiment | Generator | Embedding | Reranker | Judge |",
            "|---|---|---|---|---|",
        ]
    )
    for name, summary in sorted(experiments.items()):
        models = summary["models"]
        lines.append(
            f"| {name} | {_cell(models['generator'])} | {_cell(models['embedding'])} | "
            f"{_cell(models['rerank'])} | {_cell(models['judge'])} |"
        )
    dataset = context["dataset"]
    dataset_validation = context.get("dataset_validation")
    dataset_validation_status = (
        dataset_validation.get("status") if isinstance(dataset_validation, Mapping) else None
    )
    lines.extend(
        [
            "",
            "## Dataset",
            "",
            f"- Queries represented in this run: `{dataset['query_count_in_run']}`",
            f"- Validated full query count: `{_cell(dataset.get('query_count'))}`",
            f"- Validated document count: `{_cell(dataset.get('document_count'))}`",
            f"- Dataset integrity: `{_cell(dataset_validation_status)}`",
            f"- Gold evidence occurrences in this run: `{dataset['evidence_occurrences_in_run']}`",
            (
                "- Question types in this run: `"
                f"{json.dumps(dataset['question_types_in_run'], ensure_ascii=False)}`"
            ),
            "",
            "## End-to-End Answer Quality",
            "",
            "| Experiment | Successful / Total | Exact Match | Token F1 | RAGChecker F1 (0-100) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, summary in sorted(experiments.items()):
        answer = summary["answer_quality"]
        overall = summary["ragchecker"]["metrics"]["overall_metrics"]
        lines.append(
            f"| {name} | {summary['successful_records']} / {summary['record_count']} | "
            f"{_cell(answer['exact_match'])} | {_cell(answer['token_f1'])} | "
            f"{_cell(overall['f1'], digits=1)} |"
        )
    lines.extend(
        [
            "",
            "## Retrieval",
            "",
            "Official metrics reproduce the pinned MultiHop-RAG evaluator. EvidenceRecall is explicitly an "
            "integration-repository extension.",
            "",
            "| Experiment | Status | Hits@4 | Hits@10 | MRR@10 | MAP@10 | "
            "EvidenceRecall@4* | EvidenceRecall@10* |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, summary in sorted(experiments.items()):
        retrieval = summary["retrieval"]
        official = retrieval["official"]["metrics"]
        extension = retrieval["extensions"]["metrics"]
        lines.append(
            f"| {name} | {retrieval['status']} | {_cell(official['Hits@4'])} | "
            f"{_cell(official['Hits@10'])} | {_cell(official['MRR@10'])} | "
            f"{_cell(official['MAP@10'])} | {_cell(extension['EvidenceRecall@4'])} | "
            f"{_cell(extension['EvidenceRecall@10'])} |"
        )
    lines.extend(
        [
            "",
            "## RAGChecker v0.1.9",
            "",
            "Only metric names present in the pinned RAGChecker version are reported.",
            "",
            "| Experiment | Precision | Recall | F1 | Claim Recall | Context Precision | "
            "Context Utilization | Hallucination | Faithfulness |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, summary in sorted(experiments.items()):
        metrics = summary["ragchecker"]["metrics"]
        overall = metrics["overall_metrics"]
        retriever = metrics["retriever_metrics"]
        generator = metrics["generator_metrics"]
        lines.append(
            f"| {name} | {_cell(overall['precision'], digits=1)} | {_cell(overall['recall'], digits=1)} | "
            f"{_cell(overall['f1'], digits=1)} | {_cell(retriever['claim_recall'], digits=1)} | "
            f"{_cell(retriever['context_precision'], digits=1)} | "
            f"{_cell(generator['context_utilization'], digits=1)} | "
            f"{_cell(generator['hallucination'], digits=1)} | {_cell(generator['faithfulness'], digits=1)} |"
        )
    lines.extend(
        [
            "",
            "Additional generator metrics retained in `results.json`: "
            "`noise_sensitivity_in_relevant`, `noise_sensitivity_in_irrelevant`, and `self_knowledge`.",
            "",
            "### Judge Provenance and Stability",
            "",
            "| Experiment | Provider | Judge model | Temperature | Timestamp | RAGChecker commit | "
            "Stability repeats / samples | Overall F1 drift range |",
            "|---|---|---|---:|---|---|---:|---:|",
        ]
    )
    for name, summary in sorted(experiments.items()):
        metadata = summary["ragchecker"]["metadata"]
        judge = metadata.get("judge") if isinstance(metadata, Mapping) else None
        if not isinstance(judge, Mapping):
            judge = {}
        stability = summary["ragchecker"]["stability"]
        drift = stability.get("metric_drift") if isinstance(stability, Mapping) else None
        overall_drift = drift.get("overall_metrics.f1") if isinstance(drift, Mapping) else None
        drift_range = overall_drift.get("range") if isinstance(overall_drift, Mapping) else None
        repeats = stability.get("repeats") if isinstance(stability, Mapping) else None
        sample_size = stability.get("sample_size") if isinstance(stability, Mapping) else None
        lines.append(
            f"| {name} | {_cell(judge.get('provider'))} | {_cell(judge.get('model'))} | "
            f"{_cell(judge.get('temperature'))} | {_cell(judge.get('timestamp'))} | "
            f"{_cell(judge.get('ragchecker_commit'))} | {_cell(repeats, digits=0)} / "
            f"{_cell(sample_size, digits=0)} | {_cell(drift_range)} |"
        )
    lines.extend(
        [
            "",
            "## Performance",
            "",
            "P99 is reported only with at least 100 valid measurements.",
            "",
            "| Experiment | Retrieval P50 / P95 / P99 ms | Rerank P50 / P95 / P99 ms | "
            "Generation P50 / P95 / P99 ms | Total P50 / P95 / P99 ms |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, summary in sorted(experiments.items()):
        latency = summary["latency"]

        percentiles = {
            phase: " / ".join(_cell(latency[phase][item], digits=1) for item in ("p50", "p95", "p99"))
            for phase in ("retrieval", "rerank", "generation", "total")
        }

        lines.append(
            f"| {name} | {percentiles['retrieval']} | {percentiles['rerank']} | "
            f"{percentiles['generation']} | {percentiles['total']} |"
        )
    lines.extend(
        [
            "",
            "## Tokens and Estimated Cost",
            "",
            "Estimated total is `N/A` unless every required component has complete token telemetry and "
            "region-matched pricing. Shared corpus-ingestion cost is not assigned to an experiment.",
            "",
            "| Experiment | Generator calls | Generator input / output tokens | Judge calls | "
            "Judge input / output tokens | Cost complete | Estimated total |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for name, summary in sorted(experiments.items()):
        usage = summary["usage"]
        cost = summary["cost"]
        lines.append(
            f"| {name} | {_cell(usage['generator']['calls'], digits=0)} | "
            f"{_cell(usage['generator']['input_tokens'], digits=0)} / "
            f"{_cell(usage['generator']['output_tokens'], digits=0)} | "
            f"{_cell(usage['judge']['calls'], digits=0)} | "
            f"{_cell(usage['judge']['input_tokens'], digits=0)} / "
            f"{_cell(usage['judge']['output_tokens'], digits=0)} | "
            f"{cost['complete']} | {_cell(cost['estimated_total'], digits=6)} {_cell(cost['currency'])} |"
        )
    findings = report["findings"]
    lines.extend(
        [
            "",
            "## Findings",
            "",
            f"- RAG gain: {_comparison_text(findings['rag_gain'])}",
            f"- Hybrid vs vector-oriented: {_comparison_text(findings['hybrid_vs_vector'])}",
            f"- Reranker value: {_comparison_text(findings['reranker_vs_hybrid'])}",
            f"- Retrieval gap: {_comparison_text(findings['retrieval_gap'])}",
        ]
    )
    bottleneck = findings["generator_bottleneck"]
    if bottleneck["status"] == "measurable":
        lines.append(
            "- Generator bottleneck: Oracle RAGChecker F1 is "
            f"{bottleneck['oracle_ragchecker_f1']:.1f}; its gap to 100 is "
            f"{bottleneck['gap_to_perfect_percentage_points']:.1f} points. "
            f"{bottleneck['interpretation']}"
        )
    else:
        lines.append(f"- Generator bottleneck: unavailable ({bottleneck['reason']})")
    lines.extend(["", "## Visualizations", ""])
    for label, path in report["figures"].items():
        relative = Path(path).name
        lines.extend([f"### {label.replace('_', ' ').title()}", "", f"![{label}](figures/{relative})", ""])
    lines.extend(["## Bad Cases", ""])
    bad_cases = report["bad_cases"]
    for case_type, label in BAD_CASE_LABELS.items():
        available = bad_cases["availability"][case_type]["available"]
        lines.append(
            f"### Type {case_type}: {label} ({bad_cases['counts'][case_type]} saved; "
            f"detection {'available' if available else 'unavailable'})"
        )
        lines.append("")
        selected = bad_cases["cases"][case_type]
        if not selected:
            lines.append("No evidence-backed case was identified from the available artifacts.")
            lines.append("")
            continue
        for item in selected:
            lines.extend(
                [
                    f"- `{item['experiment']} / {item['id']}` — {item['diagnosis']}",
                    f"  - Question: {str(item['question']).replace(chr(10), ' ')}",
                    f"  - GT answer: {str(item['gt_answer']).replace(chr(10), ' ')}",
                    f"  - Generated answer: {str(item['response']).replace(chr(10), ' ')}",
                    f"  - Basis: {item['detection_basis']}",
                ]
            )
        lines.append("")
    lines.extend(
        [
            "Full evidence and retrieved contexts for saved cases are in `bad_cases.json`.",
            "",
            "## Artifact Integrity Notes",
            "",
        ]
    )
    any_errors = False
    for name, summary in sorted(experiments.items()):
        errors = list(summary["input_errors"]) + list(summary["ragchecker"]["errors"])
        if errors:
            any_errors = True
            lines.append(f"- `{name}`: " + "; ".join(errors))
    if not any_errors:
        lines.append("No report-input parsing errors were recorded.")
    return "\n".join(lines) + "\n"


def _strict_release_errors(
    experiments: Mapping[str, Mapping[str, Any]],
    records_by_experiment: Mapping[str, Sequence[Mapping[str, Any]]],
    ragchecker_payloads: Mapping[str, Mapping[str, Any] | None],
    context: Mapping[str, Any],
    *,
    expected_experiments: Sequence[str] | None,
    expected_count: int | None,
) -> list[str]:
    errors: list[str] = []
    if not expected_experiments:
        errors.append("strict reporting requires at least one expected experiment")
        expected: set[str] = set()
    else:
        expected = set(expected_experiments)
        if len(expected) != len(expected_experiments):
            errors.append("expected experiments contain duplicates")
    if expected_count is None or expected_count <= 0:
        errors.append("strict reporting requires a positive expected sample count")
    actual = set(experiments)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        errors.append(f"experiment set mismatch (missing={missing}, unexpected={unexpected})")

    successful_id_sets: dict[str, set[str]] = {}
    generator_models: set[str] = set()
    embedding_models: set[str] = set()
    judge_models: set[str] = set()
    for experiment in sorted(expected & actual):
        summary = experiments[experiment]
        records = records_by_experiment.get(experiment, ())
        successful = [record for record in records if record.get("status", "ok") == "ok"]
        successful_ids = {
            str(record.get("id"))
            for record in successful
            if record.get("id") not in (None, "")
        }
        successful_id_sets[experiment] = successful_ids
        if summary.get("input_errors"):
            errors.append(f"{experiment}: benchmark input errors are present")
        if any(record.get("experiment") != experiment for record in records):
            errors.append(f"{experiment}: benchmark rows do not all declare the expected experiment")
        if summary.get("failed_records") != 0:
            errors.append(f"{experiment}: failed benchmark records are present")
        if expected_count is not None and summary.get("successful_records") != expected_count:
            errors.append(
                f"{experiment}: expected {expected_count} successful records, "
                f"found {summary.get('successful_records')}"
            )
        if len(successful_ids) != len(successful):
            errors.append(f"{experiment}: successful benchmark records contain missing/duplicate ids")

        ragchecker = summary.get("ragchecker")
        if not isinstance(ragchecker, Mapping):
            errors.append(f"{experiment}: RAGChecker summary is missing")
            continue
        if ragchecker.get("status") != "ok" or ragchecker.get("errors"):
            errors.append(f"{experiment}: RAGChecker evaluation is not complete")
        if expected_count is not None and ragchecker.get("query_count") != expected_count:
            errors.append(
                f"{experiment}: expected {expected_count} RAGChecker rows, "
                f"found {ragchecker.get('query_count')}"
            )
        stability = ragchecker.get("stability")
        if not isinstance(stability, Mapping) or stability.get("status") != "ok":
            errors.append(f"{experiment}: judge stability artifact is incomplete")

        metrics = ragchecker.get("metrics")
        required_groups = ("overall_metrics",) if is_closed_experiment(experiment) else tuple(METRIC_GROUPS)
        for group in required_groups:
            group_metrics = metrics.get(group) if isinstance(metrics, Mapping) else None
            for metric in METRIC_GROUPS[group]:
                if not isinstance(group_metrics, Mapping) or _finite(group_metrics.get(metric)) is None:
                    errors.append(f"{experiment}: RAGChecker metric {group}.{metric} is missing")

        payload = ragchecker_payloads.get(experiment)
        raw_results = payload.get("results") if isinstance(payload, Mapping) else None
        if not isinstance(raw_results, list):
            errors.append(f"{experiment}: RAGChecker results list is missing")
        else:
            ragchecker_ids = [
                str(item.get("query_id"))
                for item in raw_results
                if isinstance(item, Mapping) and item.get("query_id") not in (None, "")
            ]
            if len(ragchecker_ids) != len(raw_results) or len(ragchecker_ids) != len(set(ragchecker_ids)):
                errors.append(f"{experiment}: RAGChecker query ids are missing or duplicated")
            if set(ragchecker_ids) != successful_ids:
                errors.append(f"{experiment}: RAGChecker query ids do not match benchmark ids")

        metadata = ragchecker.get("metadata")
        if not isinstance(metadata, Mapping):
            errors.append(f"{experiment}: RAGChecker metadata is missing")
        else:
            if metadata.get("experiment") != experiment:
                errors.append(f"{experiment}: RAGChecker metadata experiment does not match")
            if expected_count is not None and metadata.get("query_count") != expected_count:
                errors.append(f"{experiment}: RAGChecker metadata query_count does not match")
        experiment_generators = {
            str(record["generator_model"])
            for record in successful
            if record.get("generator_model") not in (None, "")
        }
        experiment_embeddings = {
            str(record["embedding_model"])
            for record in successful
            if record.get("embedding_model") not in (None, "")
        }
        if len(experiment_generators) != 1:
            errors.append(
                f"{experiment}: generator model is missing or inconsistent: "
                f"{sorted(experiment_generators)}"
            )
        else:
            generator_models.update(experiment_generators)
        if len(experiment_embeddings) != 1:
            errors.append(
                f"{experiment}: embedding model is missing or inconsistent: "
                f"{sorted(experiment_embeddings)}"
            )
        else:
            embedding_models.update(experiment_embeddings)
        judge = metadata.get("judge") if isinstance(metadata, Mapping) else None
        judge_model = judge.get("model") if isinstance(judge, Mapping) else None
        if not judge_model:
            errors.append(f"{experiment}: judge model provenance is missing")
        else:
            judge_models.add(str(judge_model))

    if len(successful_id_sets) > 1:
        reference_name = sorted(successful_id_sets)[0]
        reference = successful_id_sets[reference_name]
        for name, ids in successful_id_sets.items():
            if ids != reference:
                errors.append(f"{name}: question set differs from {reference_name}")
    if len(generator_models) != 1:
        errors.append(f"generator model is missing or not controlled: {sorted(generator_models)}")
    if len(embedding_models) != 1:
        errors.append(f"embedding model is missing or not controlled: {sorted(embedding_models)}")
    # Judge singularity is intentionally NOT enforced: the judge auto-fallback
    # chain may switch models mid-stage when free quota is exhausted, which the
    # project owner accepts for this benchmark. Per-experiment provenance must
    # still be recorded (checked above).

    dataset_validation = context.get("dataset_validation")
    if not isinstance(dataset_validation, Mapping) or not (
        dataset_validation.get("valid") is True
        and dataset_validation.get("official_complete") is True
    ):
        errors.append("official dataset validation is not complete")
    upstream_integrity = context.get("upstream_integrity")
    if not isinstance(upstream_integrity, Mapping) or upstream_integrity.get(
        "all_clean_and_locked"
    ) is not True:
        errors.append("upstream repositories are not clean and locked")
    return errors


def generate_report(
    result_artifacts: ExperimentSources,
    *,
    ragchecker_artifacts: Mapping[str, str | Path] | None = None,
    output_dir: str | Path = PROJECT_ROOT / "reports",
    pricing_path: str | Path | None = PROJECT_ROOT / "configs" / "pricing.yaml",
    region: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    max_bad_cases: int = 5,
    compare_baseline: str | Path | None = None,
    strict: bool = False,
    expected_experiments: Sequence[str] | None = None,
    expected_count: int | None = None,
    canonical_output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate report artifacts from real benchmark and RAGChecker outputs."""

    destination = Path(output_dir)
    records_by_experiment, sources, input_errors = load_result_artifacts(result_artifacts)
    ragchecker_sources = dict(ragchecker_artifacts or {})
    payloads, ragchecker_metadata, ragchecker_errors = load_ragchecker_artifacts(ragchecker_sources)
    all_experiments = sorted(set(records_by_experiment) | set(ragchecker_sources))
    if not all_experiments or not any(records_by_experiment.values()):
        raise RuntimeError("No non-empty benchmark artifacts were supplied")
    for experiment in all_experiments:
        records_by_experiment.setdefault(experiment, [])
        sources.setdefault(experiment, [])
        input_errors.setdefault(experiment, [])
        payloads.setdefault(experiment, None)
        ragchecker_metadata.setdefault(experiment, None)
        ragchecker_errors.setdefault(experiment, [])

    pricing = _load_yaml_mapping(Path(pricing_path)) if pricing_path is not None else None
    selected_region = region or os.getenv("BAILIAN_REGION") or None
    experiments = {
        experiment: aggregate_experiment(
            experiment,
            records_by_experiment[experiment],
            sources=sources[experiment],
            input_errors=input_errors[experiment],
            ragchecker_payload=payloads[experiment],
            ragchecker_metadata=ragchecker_metadata[experiment],
            ragchecker_errors=ragchecker_errors[experiment],
            pricing=pricing,
            region=selected_region,
        )
        for experiment in all_experiments
    }
    context = _merge_context(
        records_by_experiment,
        metadata,
        selected_region,
        collect_release_integrity=strict,
    )
    if strict:
        strict_errors = _strict_release_errors(
            experiments,
            records_by_experiment,
            payloads,
            context,
            expected_experiments=expected_experiments,
            expected_count=expected_count,
        )
        if strict_errors:
            raise RuntimeError("Strict report validation failed:\n- " + "\n- ".join(strict_errors))
    if canonical_output_dir is not None and not strict:
        raise ValueError("canonical_output_dir requires strict=True")

    bad_cases = extract_bad_cases(
        records_by_experiment,
        payloads,
        max_per_type=max_bad_cases,
    )
    report_base = {
        "schema_version": 1,
        "artifact_type": "ragflow_multihop_benchmark_report",
        "generated_at": _utc_now(),
        "release_validated": strict,
        "context": context,
        "experiments": experiments,
        "findings": build_findings(experiments),
        "bad_cases": bad_cases,
    }
    output, _ = _write_report_bundle(destination, report_base)
    canonical_destination = Path(canonical_output_dir) if canonical_output_dir is not None else None
    if canonical_destination is not None and canonical_destination.resolve() != destination.resolve():
        canonical_output, _ = _write_report_bundle(canonical_destination, report_base)
        output["canonical"] = canonical_output
    if compare_baseline is not None:
        comparison = compare_summaries(Path(compare_baseline), destination / "summary.csv")
        regression_json = destination / "regression.json"
        regression_md = destination / "regression.md"
        atomic_write_json(regression_json, comparison)
        atomic_write_text(regression_md, render_regression(comparison))
        output["regression"] = {
            "json": _display_path(regression_json),
            "markdown": _display_path(regression_md),
        }
    return output


def _write_report_bundle(
    destination: Path,
    report_base: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    destination.mkdir(parents=True, exist_ok=True)
    experiments = report_base["experiments"]
    if not isinstance(experiments, Mapping):
        raise TypeError("Report experiments must be a mapping")
    figures = generate_figures(experiments, destination / "figures")
    report = dict(report_base)
    report["figures"] = {name: _display_path(Path(path)) for name, path in figures.items()}
    results_path = destination / "results.json"
    summary_path = destination / "summary.csv"
    report_path = destination / "final_report.md"
    bad_cases_path = destination / "bad_cases.json"
    atomic_write_json(results_path, report)
    write_summary_csv(summary_path, experiments)
    atomic_write_json(bad_cases_path, report["bad_cases"])
    atomic_write_text(report_path, render_markdown(report))
    return (
        {
            "report": _display_path(report_path),
            "summary": _display_path(summary_path),
            "results": _display_path(results_path),
            "bad_cases": _display_path(bad_cases_path),
            "figures": report["figures"],
            "experiment_count": len(experiments),
        },
        report,
    )


def _parse_assignment(value: str) -> tuple[str, Path]:
    experiment, separator, path = value.partition("=")
    if not separator or not experiment.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Expected EXPERIMENT=PATH")
    return experiment.strip(), Path(path)


def _require_single_artifact_directory(paths: Sequence[Path], *, label: str) -> None:
    directories = {path.resolve().parent for path in paths}
    if len(directories) > 1:
        rendered = ", ".join(sorted(_display_path(path) for path in directories))
        raise RuntimeError(f"{label} span multiple stage/run directories: {rendered}")


def _load_cli_metadata(path: Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    if path.suffix.lower() in {".yaml", ".yml"}:
        return _load_yaml_mapping(path)
    loaded = read_json(path)
    if not isinstance(loaded, Mapping):
        raise ValueError("Report metadata must be a JSON/YAML object")
    return loaded


def main(argv: list[str] | None = None) -> None:
    # Defaults must see the gitignored local .env. Loading it after argparse
    # would silently ignore BAILIAN_REGION for report cost/provenance.
    load_local_env()
    parser = argparse.ArgumentParser(description="Generate benchmark report artifacts")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--result",
        action="append",
        default=[],
        metavar="EXPERIMENT=PATH",
        help="Explicit benchmark JSONL (repeatable); overrides discovery for that experiment",
    )
    parser.add_argument(
        "--ragchecker",
        action="append",
        default=[],
        metavar="EXPERIMENT=PATH",
        help="Explicit RAGChecker JSON artifact (repeatable)",
    )
    parser.add_argument("--ragchecker-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--pricing", type=Path, default=PROJECT_ROOT / "configs" / "pricing.yaml")
    parser.add_argument("--region", default=os.getenv("BAILIAN_REGION"))
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--max-bad-cases", type=int, default=5)
    parser.add_argument("--compare-baseline", type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--expected-experiment", action="append", default=[])
    parser.add_argument("--expected-count", type=int)
    parser.add_argument(
        "--canonical-output-dir",
        type=Path,
        help="Also publish a validated canonical report bundle (strict mode only)",
    )
    args = parser.parse_args(argv)

    explicit_results: dict[str, Path] = {}
    for raw in args.result:
        experiment, path = _parse_assignment(raw)
        if experiment in explicit_results:
            raise RuntimeError(f"Multiple explicit result artifacts supplied for {experiment!r}")
        explicit_results[experiment] = path
    result_sources = discover_result_artifacts(
        args.results_dir,
        exclude_experiments=tuple(explicit_results),
    )
    result_sources.update({name: [path] for name, path in explicit_results.items()})
    _require_single_artifact_directory(
        [path for paths in result_sources.values() for path in paths],
        label="Benchmark artifacts",
    )

    ragchecker_dir = args.ragchecker_dir or args.results_dir
    explicit_ragchecker: dict[str, Path] = {}
    for raw in args.ragchecker:
        experiment, path = _parse_assignment(raw)
        if experiment in explicit_ragchecker:
            raise RuntimeError(f"Multiple explicit RAGChecker artifacts supplied for {experiment!r}")
        explicit_ragchecker[experiment] = path
    ragchecker_sources = discover_ragchecker_artifacts(
        ragchecker_dir,
        exclude_experiments=tuple(explicit_ragchecker),
    )
    ragchecker_sources.update(explicit_ragchecker)
    _require_single_artifact_directory(
        list(ragchecker_sources.values()),
        label="RAGChecker artifacts",
    )

    output = generate_report(
        result_sources,
        ragchecker_artifacts=ragchecker_sources,
        output_dir=args.output_dir,
        pricing_path=args.pricing,
        region=args.region,
        metadata=_load_cli_metadata(args.metadata),
        max_bad_cases=args.max_bad_cases,
        compare_baseline=args.compare_baseline,
        strict=args.strict,
        expected_experiments=args.expected_experiment or None,
        expected_count=args.expected_count,
        canonical_output_dir=args.canonical_output_dir,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])


__all__ = [
    "aggregate_experiment",
    "build_findings",
    "discover_ragchecker_artifacts",
    "discover_result_artifacts",
    "generate_report",
    "load_ragchecker_artifacts",
    "load_result_artifacts",
    "render_markdown",
    "write_summary_csv",
]
