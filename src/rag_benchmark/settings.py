from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXTERNAL_DIR = PROJECT_ROOT.parent / "external"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def load_local_env() -> None:
    """Load the local gitignored .env without overriding process variables."""

    load_dotenv(PROJECT_ROOT / ".env", override=False)


def _expand_string(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        current = os.getenv(name)
        if current is not None and current != "":
            return current
        return default or ""

    return _ENV_PATTERN.sub(replace, value)


def expand_environment(value: Any) -> Any:
    if isinstance(value, str):
        return _expand_string(value)
    if isinstance(value, list):
        return [expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: expand_environment(item) for key, item in value.items()}
    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    load_local_env()
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    with resolved.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a mapping in {resolved}")
    return expand_environment(loaded)


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw is None or raw == "" else int(raw)


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return default if raw is None or raw == "" else float(raw)


@dataclass(frozen=True)
class BailianEndpoints:
    region: str
    workspace_id: str
    chat_base_url: str
    rerank_base_url: str


_REGION_DOMAINS = {
    "cn-beijing": "cn-beijing",
    "beijing": "cn-beijing",
    "ap-southeast-1": "ap-southeast-1",
    "singapore": "ap-southeast-1",
}


def resolve_bailian_endpoints(*, require: bool = True) -> BailianEndpoints | None:
    """Resolve the two official workspace endpoints without guessing a region."""

    load_local_env()
    region_raw = os.getenv("BAILIAN_REGION", "").strip().lower()
    workspace_id = os.getenv("BAILIAN_WORKSPACE_ID", "").strip()
    chat_base = os.getenv("BAILIAN_BASE_URL", "").strip().rstrip("/")
    rerank_base = os.getenv("BAILIAN_RERANK_BASE_URL", "").strip().rstrip("/")

    if not region_raw and not chat_base and not rerank_base:
        if require:
            raise RuntimeError("BAILIAN_REGION and BAILIAN_WORKSPACE_ID (or explicit base URLs) are required")
        return None

    region = _REGION_DOMAINS.get(region_raw, region_raw)
    if region not in {"cn-beijing", "ap-southeast-1"}:
        raise ValueError("BAILIAN_REGION must be cn-beijing or ap-southeast-1 for the selected model stack")

    if not chat_base or not rerank_base:
        if not workspace_id:
            raise RuntimeError("BAILIAN_WORKSPACE_ID is required when dedicated base URLs are not supplied")
        host = f"https://{workspace_id}.{region}.maas.aliyuncs.com"
        chat_base = chat_base or f"{host}/compatible-mode/v1"
        rerank_base = rerank_base or f"{host}/compatible-api/v1"

    return BailianEndpoints(
        region=region,
        workspace_id=workspace_id,
        chat_base_url=chat_base,
        rerank_base_url=rerank_base,
    )


def require_secret(name: str) -> str:
    load_local_env()
    value = os.getenv(name, "")
    if not value:
        raise RuntimeError(f"{name} is not configured")
    return value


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
