"""Isolated RAGChecker v0.1.9 worker.

The module has no eager import of RAGChecker/RefChecker.  It can therefore be
imported by the main runner and its unit tests even when the optional, heavier
evaluation environment is not installed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_benchmark.adapters.ragchecker import (
    ALL_METRICS,
    OVERALL_METRICS,
    RAGCHECKER_COMMIT,
    RAGCHECKER_VERSION,
    BailianRAGCheckerLLM,
    parse_ragchecker_metrics,
)
from rag_benchmark.io import atomic_write_json, read_json
from rag_benchmark.retry import RetryPolicy

REFCHECKER_VERSION = "0.2.17"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def load_ragchecker_api() -> tuple[Any, Any]:
    """Load and version-check the official public classes at execution time."""

    installed = _distribution_version("ragchecker")
    if installed != RAGCHECKER_VERSION:
        found = installed or "not installed"
        raise RuntimeError(
            f"RAGChecker worker requires ragchecker=={RAGCHECKER_VERSION}; found {found}. "
            "Install the project's 'eval' optional dependencies in RAGCHECKER_PYTHON."
        )
    refchecker_version = _distribution_version("refchecker")
    if refchecker_version != REFCHECKER_VERSION:
        found = refchecker_version or "not installed"
        raise RuntimeError(
            f"RAGChecker worker requires refchecker=={REFCHECKER_VERSION}; found {found}"
        )
    try:
        from ragchecker import RAGChecker, RAGResults  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised only in the eval venv
        raise RuntimeError("Unable to import the official RAGChecker public API") from exc
    return RAGChecker, RAGResults


def _create_bailian_client() -> Any:
    """Create the shared Bailian client lazily to preserve the import guard."""

    # BailianClient is part of this integration repository, not an upstream
    # patch.  The import is kept local so the worker's schema helpers remain
    # usable while optional runtime dependencies are being bootstrapped.
    from rag_benchmark.adapters.bailian import BailianClient

    # The HTTP client performs no inner retries here.  The bounded retry policy
    # owned by BailianRAGCheckerLLM is therefore the single source of retry
    # behaviour for judge calls.
    return BailianClient(retry_policy=RetryPolicy(max_retries=0))


def _load_official_payload(path: Path) -> Mapping[str, Any]:
    value = read_json(path)
    if not isinstance(value, Mapping) or not isinstance(value.get("results"), list):
        raise ValueError(f"{path} is not an official RAGChecker RAGResults JSON object")
    return value


def _base_result(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "query_id": value.get("query_id"),
        "query": value.get("query"),
        "gt_answer": value.get("gt_answer"),
        "response": value.get("response"),
        "retrieved_context": value.get("retrieved_context"),
    }


def _checkpoint_matches(checkpoint: Mapping[str, Any], payload: Mapping[str, Any]) -> bool:
    old_results = checkpoint.get("results")
    new_results = payload.get("results")
    if not isinstance(old_results, list) or not isinstance(new_results, list):
        return False
    if len(old_results) != len(new_results):
        return False
    return all(
        isinstance(old, Mapping)
        and isinstance(new, Mapping)
        and _base_result(old) == _base_result(new)
        for old, new in zip(old_results, new_results, strict=True)
    )


def _load_checkpoint(output_path: Path, payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if not output_path.exists():
        return None
    try:
        value = read_json(output_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(value, Mapping) or not _checkpoint_matches(value, payload):
        return None
    return value


def evaluate_payload(
    payload: Mapping[str, Any],
    *,
    output_path: Path,
    metric_selector: str,
    judge_model: str,
    max_completion_tokens: int,
    batch_size_extractor: int,
    batch_size_checker: int,
    joint_check: bool,
    joint_check_num: int,
    max_workers: int,
    retry_policy: RetryPolicy,
    resume_checkpoint: bool,
    client: Any | None = None,
    ragchecker_api: tuple[Any, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one official-schema shard and return output plus telemetry."""

    if metric_selector not in {OVERALL_METRICS, ALL_METRICS}:
        raise ValueError("metric_selector must be overall_metrics or all_metrics")
    if not isinstance(payload.get("results"), list) or not payload["results"]:
        raise ValueError("RAGChecker worker payload must contain at least one result")
    if not judge_model.strip():
        raise ValueError("judge_model must not be empty")
    positive_values = {
        "max_completion_tokens": max_completion_tokens,
        "batch_size_extractor": batch_size_extractor,
        "batch_size_checker": batch_size_checker,
        "joint_check_num": joint_check_num,
        "max_workers": max_workers,
    }
    for name, value in positive_values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if retry_policy.max_retries < 0:
        raise ValueError("max_retries must not be negative")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    RAGChecker, RAGResults = ragchecker_api or load_ragchecker_api()
    own_client = client is None
    judge_client = client or _create_bailian_client()
    custom_llm_api = BailianRAGCheckerLLM(
        judge_client,
        model=judge_model,
        max_completion_tokens=max_completion_tokens,
        retry_policy=retry_policy,
        max_workers=max_workers,
    )

    checkpoint = _load_checkpoint(output_path, payload) if resume_checkpoint else None
    source = checkpoint or payload
    rag_results = RAGResults.from_json(json.dumps(source, ensure_ascii=False))
    evaluator = RAGChecker(
        extractor_name=judge_model,
        checker_name=judge_model,
        batch_size_extractor=batch_size_extractor,
        batch_size_checker=batch_size_checker,
        joint_check=joint_check,
        joint_check_num=joint_check_num,
        custom_llm_api_func=custom_llm_api,
    )

    started_at = _utc_now()
    started = time.perf_counter()
    try:
        evaluator.evaluate(
            rag_results,
            metrics=metric_selector,
            save_path=str(output_path),
        )
        official_output = json.loads(rag_results.to_json())
        if not isinstance(official_output, dict):
            raise RuntimeError("RAGChecker returned a non-object JSON artifact")
        # Replace the last upstream non-atomic checkpoint with an atomic final
        # artifact while retaining its exact public RAGResults schema.
        atomic_write_json(output_path, official_output)
    finally:
        if own_client:
            close = getattr(judge_client, "close", None)
            if callable(close):
                close()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    completed_at = _utc_now()
    stats = custom_llm_api.snapshot().to_dict()
    judge = {
        "provider": "bailian",
        "model": judge_model,
        "claim_extractor_model": judge_model,
        "claim_checker_model": judge_model,
        "temperature": 0.0,
        "enable_thinking": False,
        "timestamp": started_at,
        "ragchecker_version": RAGCHECKER_VERSION,
        "ragchecker_commit": RAGCHECKER_COMMIT,
        "refchecker_version": REFCHECKER_VERSION,
        "evaluation_latency_ms": round(elapsed_ms, 3),
        **stats,
    }
    telemetry = {
        "schema_version": 1,
        "artifact_type": "ragchecker_worker_telemetry",
        "status": "complete",
        "metric_selector": metric_selector,
        "query_count": len(official_output["results"]),
        "started_at": started_at,
        "completed_at": completed_at,
        "latency_ms": round(elapsed_ms, 3),
        "metrics": parse_ragchecker_metrics(
            official_output,
            metric_selector=metric_selector,
        ),
        "judge": judge,
    }
    return official_output, telemetry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--telemetry-output", type=Path, required=True)
    parser.add_argument("--metrics", choices=(OVERALL_METRICS, ALL_METRICS), required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--max-completion-tokens", type=int, default=2048)
    parser.add_argument("--batch-size-extractor", type=int, default=8)
    parser.add_argument("--batch-size-checker", type=int, default=8)
    parser.add_argument("--joint-check-num", type=int, default=5)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--backoff-initial-seconds", type=float, default=1.0)
    parser.add_argument("--backoff-max-seconds", type=float, default=16.0)
    parser.add_argument("--disable-joint-check", action="store_true")
    parser.add_argument("--no-resume-checkpoint", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = _load_official_payload(args.input)
    _, telemetry = evaluate_payload(
        payload,
        output_path=args.output,
        metric_selector=args.metrics,
        judge_model=args.judge_model,
        max_completion_tokens=args.max_completion_tokens,
        batch_size_extractor=args.batch_size_extractor,
        batch_size_checker=args.batch_size_checker,
        joint_check=not args.disable_joint_check,
        joint_check_num=args.joint_check_num,
        max_workers=args.max_workers,
        retry_policy=RetryPolicy(
            max_retries=args.max_retries,
            initial_seconds=args.backoff_initial_seconds,
            max_seconds=args.backoff_max_seconds,
        ),
        resume_checkpoint=not args.no_resume_checkpoint,
    )
    atomic_write_json(args.telemetry_output, telemetry)
    return 0


if __name__ == "__main__":  # pragma: no cover - subprocess entry point
    raise SystemExit(main())
