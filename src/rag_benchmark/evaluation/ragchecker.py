"""Resumable, JSON-artifact based RAGChecker evaluation orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_benchmark.adapters.ragchecker import (
    METRIC_GROUPS,
    OVERALL_METRICS,
    RAGCHECKER_COMMIT,
    RAGCHECKER_VERSION,
    benchmark_result_to_ragchecker,
    empty_metric_groups,
    metric_selector_for_experiment,
    parse_ragchecker_metrics,
)
from rag_benchmark.io import atomic_write_json, iter_jsonl, read_json
from rag_benchmark.models import BenchmarkResult
from rag_benchmark.settings import PROJECT_ROOT
from rag_benchmark.setup_eval import resolve_eval_python


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class RAGCheckerWorkerConfig:
    """Configuration shared by the main process and isolated eval worker."""

    judge_model: str = "qwen3.7-plus"
    judge_provider: str = "bailian"
    temperature: float = 0.0
    enable_thinking: bool = False
    max_completion_tokens: int = 2048
    batch_size_extractor: int = 8
    batch_size_checker: int = 8
    joint_check: bool = True
    joint_check_num: int = 5
    max_workers: int = 1
    max_retries: int = 4
    backoff_initial_seconds: float = 1.0
    backoff_max_seconds: float = 16.0

    def __post_init__(self) -> None:
        if self.judge_provider != "bailian":
            raise ValueError("RAGChecker judge_provider must be 'bailian' for this benchmark")
        if not self.judge_model.strip():
            raise ValueError("judge_model must not be empty")
        if self.temperature != 0.0:
            raise ValueError("RAGChecker judge temperature is fixed at 0.0")
        if self.enable_thinking:
            raise ValueError("RAGChecker judge thinking must remain disabled")
        positive = {
            "max_completion_tokens": self.max_completion_tokens,
            "batch_size_extractor": self.batch_size_extractor,
            "batch_size_checker": self.batch_size_checker,
            "joint_check_num": self.joint_check_num,
            "max_workers": self.max_workers,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must not be negative")
        if self.backoff_initial_seconds < 0 or self.backoff_max_seconds < 0:
            raise ValueError("retry backoff values must not be negative")

    def fingerprint_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.update(
            {
                "ragchecker_version": RAGCHECKER_VERSION,
                "ragchecker_commit": RAGCHECKER_COMMIT,
            }
        )
        return value


WorkerRunner = Callable[
    [Path, Path, RAGCheckerWorkerConfig, str, bool],
    Mapping[str, Any],
]


def _metadata_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.metadata.json")


def _stability_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.stability.json")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _implementation_sha256() -> str:
    """Fingerprint the runner/worker implementation and locked dependency graph."""

    digest = hashlib.sha256()
    roots = (PROJECT_ROOT / "src", PROJECT_ROOT / "configs")
    files = [
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".py", ".yaml", ".yml"}
    ]
    files.extend(
        path
        for path in (PROJECT_ROOT / "pyproject.toml", PROJECT_ROOT / "uv.lock")
        if path.is_file()
    )
    for path in sorted(files):
        relative = path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _run_fingerprint(
    payload: Mapping[str, Any],
    config: RAGCheckerWorkerConfig,
    metric_selector: str,
    experiment: str,
) -> str:
    encoded = _canonical_json(
        {
            "payload": payload,
            "judge": config.fingerprint_dict(),
            "metric_selector": metric_selector,
            "experiment": experiment,
            "adapter_schema_version": 2,
            "implementation_sha256": _implementation_sha256(),
        }
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _coerce_records(
    source: str | os.PathLike[str] | Iterable[BenchmarkResult | Mapping[str, Any]],
) -> list[BenchmarkResult | Mapping[str, Any]]:
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            return list(iter_jsonl(path))
        loaded = read_json(path)
        if isinstance(loaded, Mapping):
            nested = loaded.get("results")
            if not isinstance(nested, list):
                raise ValueError(f"JSON object in {path} has no list-valued 'results' field")
            return nested
        if isinstance(loaded, list):
            return loaded
        raise ValueError(f"Expected a JSON array or results object in {path}")
    return list(source)


def _prepare_official_results(
    source: str | os.PathLike[str] | Iterable[BenchmarkResult | Mapping[str, Any]],
    *,
    experiment: str,
) -> list[dict[str, Any]]:
    records = _coerce_records(source)
    if not records:
        raise ValueError("No benchmark records were supplied for RAGChecker evaluation")
    converted: list[dict[str, Any]] = []
    for record in records:
        record_experiment: Any
        if isinstance(record, BenchmarkResult):
            record_experiment = record.experiment
        elif isinstance(record, Mapping):
            record_experiment = record.get("experiment")
        else:
            raise TypeError("Benchmark records must be BenchmarkResult objects or mappings")
        if record_experiment and str(record_experiment) != experiment:
            raise ValueError(
                f"Benchmark record experiment {record_experiment!r} does not match {experiment!r}"
            )
        converted.append(benchmark_result_to_ragchecker(record, experiment=experiment))
    query_ids = [record["query_id"] for record in converted]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Benchmark records contain duplicate ids")
    return converted


def _read_mapping(path: Path) -> Mapping[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, Mapping) else None


def _validate_worker_output(
    output: Mapping[str, Any] | None,
    expected_ids: Sequence[str],
    metric_selector: str,
) -> bool:
    if output is None or not isinstance(output.get("results"), list):
        return False
    results = output["results"]
    if [str(item.get("query_id")) for item in results if isinstance(item, Mapping)] != list(expected_ids):
        return False
    required_groups = (OVERALL_METRICS,) if metric_selector == OVERALL_METRICS else tuple(METRIC_GROUPS)
    for item in results:
        if not isinstance(item, Mapping) or not isinstance(item.get("metrics"), Mapping):
            return False
        per_sample = item["metrics"]
        for group in required_groups:
            for metric in METRIC_GROUPS[group]:
                if metric not in per_sample or _fraction(per_sample[metric]) is None:
                    return False
    return True


def _fraction(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not 0.0 <= parsed <= 1.0:
        return None
    return parsed


def aggregate_sample_metrics(
    results: Sequence[Mapping[str, Any]],
    *,
    metric_selector: str,
) -> dict[str, dict[str, float | None]]:
    """Aggregate RAGChecker's per-sample fractions into its 0--100 scale."""

    if not results:
        raise ValueError("Cannot aggregate zero RAGChecker results")
    selected_groups = (
        (OVERALL_METRICS,)
        if metric_selector == OVERALL_METRICS
        else tuple(METRIC_GROUPS)
    )
    output = empty_metric_groups()
    for group in selected_groups:
        for metric in METRIC_GROUPS[group]:
            values: list[float] = []
            for result in results:
                sample_metrics = result.get("metrics")
                if not isinstance(sample_metrics, Mapping):
                    raise ValueError(f"RAGChecker result {result.get('query_id')!r} has no metrics mapping")
                value = _fraction(sample_metrics.get(metric))
                if value is None:
                    raise ValueError(
                        f"RAGChecker result {result.get('query_id')!r} has invalid metric {metric!r}"
                    )
                values.append(value)
            output[group][metric] = round(statistics.fmean(values) * 100.0, 1)
    return output


def _sum_complete(values: Sequence[Any]) -> int | float | None:
    if not values or any(value is None or isinstance(value, bool) for value in values):
        return None
    return sum(values)


def _aggregate_worker_telemetry(
    telemetry: Sequence[Mapping[str, Any]],
    *,
    config: RAGCheckerWorkerConfig,
    evaluation_latency_ms: float,
    timestamp: str,
) -> dict[str, Any]:
    judge_items = [item.get("judge", {}) for item in telemetry]
    judge_items = [item for item in judge_items if isinstance(item, Mapping)]
    summed_names = (
        "batches",
        "calls",
        "attempts",
        "retries",
        "usage_reported_calls",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "api_latency_ms",
    )
    totals = {
        name: _sum_complete([item.get(name) for item in judge_items])
        for name in summed_names
    }
    judge_timestamps = [
        str(item["timestamp"])
        for item in judge_items
        if item.get("timestamp") not in (None, "")
    ]
    worker_evaluation_latency = _sum_complete(
        [item.get("evaluation_latency_ms") for item in judge_items]
    )
    return {
        "provider": config.judge_provider,
        "model": config.judge_model,
        "temperature": config.temperature,
        "enable_thinking": config.enable_thinking,
        "timestamp": judge_timestamps[0] if judge_timestamps else timestamp,
        "shard_timestamps": judge_timestamps,
        "ragchecker_version": RAGCHECKER_VERSION,
        "ragchecker_commit": RAGCHECKER_COMMIT,
        "evaluation_latency_ms": worker_evaluation_latency,
        "orchestration_latency_ms": round(evaluation_latency_ms, 3),
        **totals,
    }


def _redact_secret(message: str) -> str:
    secret = os.getenv("DASHSCOPE_API_KEY", "")
    return message.replace(secret, "<redacted>") if secret else message


def run_worker_subprocess(
    input_path: Path,
    output_path: Path,
    config: RAGCheckerWorkerConfig,
    metric_selector: str,
    resume_checkpoint: bool,
    *,
    python_executable: str | os.PathLike[str] | None = None,
) -> Mapping[str, Any]:
    """Run RAGChecker in an optional separate Python environment."""

    executable = str(python_executable or resolve_eval_python() or sys.executable)
    telemetry_path = output_path.with_name(f"{output_path.stem}.worker.json")
    command = [
        executable,
        "-m",
        "rag_benchmark.evaluation.ragchecker_worker",
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--telemetry-output",
        str(telemetry_path),
        "--metrics",
        metric_selector,
        "--judge-model",
        config.judge_model,
        "--max-completion-tokens",
        str(config.max_completion_tokens),
        "--batch-size-extractor",
        str(config.batch_size_extractor),
        "--batch-size-checker",
        str(config.batch_size_checker),
        "--joint-check-num",
        str(config.joint_check_num),
        "--max-workers",
        str(config.max_workers),
        "--max-retries",
        str(config.max_retries),
        "--backoff-initial-seconds",
        str(config.backoff_initial_seconds),
        "--backoff-max-seconds",
        str(config.backoff_max_seconds),
    ]
    if not config.joint_check:
        command.append("--disable-joint-check")
    if not resume_checkpoint:
        command.append("--no-resume-checkpoint")

    environment = os.environ.copy()
    source_path = str(PROJECT_ROOT / "src")
    existing_python_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        source_path if not existing_python_path else source_path + os.pathsep + existing_python_path
    )
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = _redact_secret((completed.stderr or completed.stdout or "").strip()[-4000:])
        raise RuntimeError(
            f"RAGChecker worker exited with status {completed.returncode}"
            + (f": {detail}" if detail else "")
        )
    telemetry = _read_mapping(telemetry_path)
    if telemetry is None:
        raise RuntimeError("RAGChecker worker completed without a telemetry artifact")
    return telemetry


def _call_worker(
    runner: WorkerRunner | None,
    input_path: Path,
    output_path: Path,
    config: RAGCheckerWorkerConfig,
    metric_selector: str,
    resume_checkpoint: bool,
    python_executable: str | os.PathLike[str] | None,
) -> Mapping[str, Any]:
    if runner is not None:
        return runner(input_path, output_path, config, metric_selector, resume_checkpoint)
    return run_worker_subprocess(
        input_path,
        output_path,
        config,
        metric_selector,
        resume_checkpoint,
        python_executable=python_executable,
    )


def _evaluate_once(
    official_results: Sequence[Mapping[str, Any]],
    *,
    experiment: str,
    output_path: Path,
    config: RAGCheckerWorkerConfig,
    shard_size: int,
    resume: bool,
    worker_runner: WorkerRunner | None,
    python_executable: str | os.PathLike[str] | None,
) -> dict[str, Any]:
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shard_directory = output_path.parent / f"{output_path.stem}.shards"
    shard_directory.mkdir(parents=True, exist_ok=True)
    metric_selector = metric_selector_for_experiment(experiment)
    started_at = _utc_now()
    wall_started = time.perf_counter()
    all_results: list[Mapping[str, Any]] = []
    telemetry_items: list[Mapping[str, Any]] = []
    resumed_shards = 0

    for start in range(0, len(official_results), shard_size):
        stop = min(start + shard_size, len(official_results))
        payload = {"results": list(official_results[start:stop])}
        expected_ids = [str(item["query_id"]) for item in payload["results"]]
        fingerprint = _run_fingerprint(payload, config, metric_selector, experiment)
        prefix = f"{start:06d}-{stop - 1:06d}"
        input_path = shard_directory / f"{prefix}.input.json"
        shard_output_path = shard_directory / f"{prefix}.output.json"
        state_path = shard_directory / f"{prefix}.state.json"
        old_state = _read_mapping(state_path)
        matching_state = bool(old_state and old_state.get("fingerprint") == fingerprint)
        old_status = old_state.get("status") if old_state is not None else None
        old_telemetry = old_state.get("worker_telemetry") if old_state is not None else None
        existing_output = _read_mapping(shard_output_path)

        if (
            resume
            and matching_state
            and old_status == "complete"
            and _validate_worker_output(existing_output, expected_ids, metric_selector)
        ):
            worker_telemetry = old_telemetry or {}
            if not isinstance(worker_telemetry, Mapping):
                worker_telemetry = {}
            resumed_shards += 1
        else:
            atomic_write_json(input_path, payload)
            state = {
                "schema_version": 1,
                "status": "running",
                "fingerprint": fingerprint,
                "query_ids": expected_ids,
                "metric_selector": metric_selector,
                "started_at": _utc_now(),
            }
            atomic_write_json(state_path, state)
            try:
                worker_telemetry = _call_worker(
                    worker_runner,
                    input_path,
                    shard_output_path,
                    config,
                    metric_selector,
                    resume and matching_state,
                    python_executable,
                )
                existing_output = _read_mapping(shard_output_path)
                if not _validate_worker_output(existing_output, expected_ids, metric_selector):
                    raise RuntimeError(
                        f"RAGChecker worker produced an invalid shard artifact: {shard_output_path}"
                    )
                state.update(
                    {
                        "status": "complete",
                        "completed_at": _utc_now(),
                        "worker_telemetry": dict(worker_telemetry),
                    }
                )
                atomic_write_json(state_path, state)
            except BaseException as exc:
                state.update(
                    {
                        "status": "failed",
                        "failed_at": _utc_now(),
                        "error": {"type": type(exc).__name__, "message": _redact_secret(str(exc))},
                    }
                )
                atomic_write_json(state_path, state)
                raise

        assert existing_output is not None
        shard_results = existing_output["results"]
        all_results.extend(shard_results)
        telemetry_items.append(worker_telemetry)

    aggregate = aggregate_sample_metrics(all_results, metric_selector=metric_selector)
    # Preserve the official top-level RAGResults shape.  Explicit nulls are
    # intentional for metrics that E0 cannot define.
    atomic_write_json(output_path, {"results": all_results, "metrics": aggregate})
    completed_at = _utc_now()
    elapsed_ms = (time.perf_counter() - wall_started) * 1000.0
    metadata = {
        "schema_version": 1,
        "artifact_type": "ragchecker_evaluation_metadata",
        "experiment": experiment,
        "metric_selector": metric_selector,
        "query_count": len(all_results),
        "shard_size": shard_size,
        "shard_count": len(telemetry_items),
        "resumed_shards": resumed_shards,
        "started_at": started_at,
        "completed_at": completed_at,
        "latency_ms": round(elapsed_ms, 3),
        "ragchecker_output": str(output_path.resolve()),
        "shard_directory": str(shard_directory.resolve()),
        "implementation_sha256": _implementation_sha256(),
        "judge": _aggregate_worker_telemetry(
            telemetry_items,
            config=config,
            evaluation_latency_ms=elapsed_ms,
            timestamp=started_at,
        ),
    }
    metadata_path = _metadata_path(output_path)
    atomic_write_json(metadata_path, metadata)
    return {
        "metrics": aggregate,
        "artifact": str(output_path.resolve()),
        "metadata_artifact": str(metadata_path.resolve()),
        "metadata": metadata,
        "results": all_results,
    }


def _stability_metric_summary(
    measurements: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for group, names in METRIC_GROUPS.items():
        for name in names:
            values: list[float] = []
            for measurement in measurements:
                metrics = measurement.get("metrics")
                if not isinstance(metrics, Mapping):
                    continue
                parsed = parse_ragchecker_metrics(metrics)
                value = parsed[group][name]
                if value is not None:
                    values.append(value)
            if values:
                output[f"{group}.{name}"] = {
                    "values": values,
                    "mean": round(statistics.fmean(values), 3),
                    "min": min(values),
                    "max": max(values),
                    "range": round(max(values) - min(values), 3),
                    "population_stddev": round(statistics.pstdev(values), 3),
                }
    return output


def evaluate_ragchecker(
    records: str | os.PathLike[str] | Iterable[BenchmarkResult | Mapping[str, Any]],
    *,
    experiment: str,
    output_path: str | os.PathLike[str],
    judge_model: str | None = None,
    shard_size: int = 5,
    resume: bool = True,
    stability_repeats: int = 0,
    stability_sample_size: int = 5,
    stability_seed: int = 20260812,
    worker_python: str | os.PathLike[str] | None = None,
    worker_config: RAGCheckerWorkerConfig | None = None,
    worker_runner: WorkerRunner | None = None,
) -> dict[str, Any]:
    """Evaluate benchmark JSONL/records and return metrics plus artifact metadata.

    ``worker_python`` may point at an isolated venv containing RAGChecker
    0.1.9.  Communication between environments is exclusively through JSON
    files.  Completed matching shards are reused when ``resume`` is true.

    ``stability_repeats`` is the total number of measurements of a seeded
    subset, including the matching subset from the main evaluation.  Thus a
    value of two performs one additional judge run without wasting a duplicate
    of the already-paid main run.
    """

    if stability_repeats < 0:
        raise ValueError("stability_repeats must not be negative")
    if stability_repeats == 1:
        raise ValueError("Judge stability requires either zero or at least two measurements")
    if stability_sample_size <= 0:
        raise ValueError("stability_sample_size must be positive")
    selected_model = judge_model or os.getenv("JUDGE_MODEL") or "qwen3.7-plus"
    config = worker_config or RAGCheckerWorkerConfig(judge_model=selected_model)
    if worker_config is not None and judge_model is not None and worker_config.judge_model != judge_model:
        raise ValueError("judge_model and worker_config.judge_model disagree")
    official_results = _prepare_official_results(records, experiment=experiment)
    destination = Path(output_path)
    main = _evaluate_once(
        official_results,
        experiment=experiment,
        output_path=destination,
        config=config,
        shard_size=shard_size,
        resume=resume,
        worker_runner=worker_runner,
        python_executable=worker_python,
    )

    stability_artifact: str | None = None
    if stability_repeats >= 2:
        sample_size = min(stability_sample_size, len(official_results))
        selected_indices = sorted(
            random.Random(stability_seed).sample(range(len(official_results)), sample_size)
        )
        selected = [official_results[index] for index in selected_indices]
        selected_ids = [record["query_id"] for record in selected]
        main_by_id = {str(item["query_id"]): item for item in main["results"]}
        baseline_results = [main_by_id[query_id] for query_id in selected_ids]
        metric_selector = metric_selector_for_experiment(experiment)
        measurements: list[dict[str, Any]] = [
            {
                "repeat": 0,
                "source": "main_evaluation_subset",
                "metrics": aggregate_sample_metrics(
                    baseline_results,
                    metric_selector=metric_selector,
                ),
            }
        ]
        for repeat in range(1, stability_repeats):
            repeat_path = destination.with_name(
                f"{destination.stem}.stability.repeat-{repeat:02d}.json"
            )
            repeated = _evaluate_once(
                selected,
                experiment=experiment,
                output_path=repeat_path,
                config=config,
                shard_size=shard_size,
                resume=resume,
                worker_runner=worker_runner,
                python_executable=worker_python,
            )
            measurements.append(
                {
                    "repeat": repeat,
                    "source": repeated["artifact"],
                    "metrics": repeated["metrics"],
                    "judge": repeated["metadata"]["judge"],
                }
            )
        stability = {
            "schema_version": 1,
            "artifact_type": "ragchecker_judge_stability",
            "experiment": experiment,
            "seed": stability_seed,
            "sample_size": sample_size,
            "sample_ids": selected_ids,
            "repeats": stability_repeats,
            "judge": {
                "provider": config.judge_provider,
                "model": config.judge_model,
                "temperature": config.temperature,
                "enable_thinking": config.enable_thinking,
                "ragchecker_version": RAGCHECKER_VERSION,
                "ragchecker_commit": RAGCHECKER_COMMIT,
            },
            "measurements": measurements,
            "metric_drift": _stability_metric_summary(measurements),
            "generated_at": _utc_now(),
        }
        stability_path = _stability_path(destination)
        atomic_write_json(stability_path, stability)
        stability_artifact = str(stability_path.resolve())
    main["metadata"]["stability_artifact"] = stability_artifact
    atomic_write_json(main["metadata_artifact"], main["metadata"])
    main.pop("results")
    main["stability_artifact"] = stability_artifact
    return main


__all__ = [
    "RAGCheckerWorkerConfig",
    "aggregate_sample_metrics",
    "evaluate_ragchecker",
    "run_worker_subprocess",
]
