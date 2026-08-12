"""Create and verify the isolated, lockfile-backed RAGChecker environment."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from rag_benchmark.settings import PROJECT_ROOT


def _eval_python(environment: Path) -> Path:
    relative = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    return environment / relative


def default_eval_python() -> Path:
    """Return the platform-specific interpreter for the managed eval environment."""

    return _eval_python(PROJECT_ROOT / ".venv-eval")


def resolve_eval_python(configured: str | None = None) -> str | None:
    """Resolve an explicit worker or auto-detect the managed eval environment."""

    value = (configured if configured is not None else os.getenv("RAGCHECKER_PYTHON", "")).strip()
    if value:
        return value
    candidate = default_eval_python()
    return str(candidate.resolve()) if candidate.is_file() else None


def _run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
        **kwargs,
    )
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"Command failed ({completed.returncode}): {' '.join(command)}\n{detail}")
    return completed


def setup_eval_environment(target: str | Path = PROJECT_ROOT / ".venv-eval") -> dict[str, Any]:
    environment = Path(target).expanduser().resolve()
    runner = Path(sys.executable).resolve()
    if runner == _eval_python(environment).resolve():
        raise RuntimeError("Refusing to install RAGChecker into the active runner environment")
    if environment == PROJECT_ROOT.resolve() or PROJECT_ROOT.resolve() not in environment.parents:
        raise RuntimeError("Evaluation environment must be a dedicated directory inside the project")

    uv_probe = _run([str(runner), "-m", "uv", "--version"])
    sync_environment = os.environ.copy()
    sync_environment["UV_PROJECT_ENVIRONMENT"] = str(environment)
    _run(
        [str(runner), "-m", "uv", "sync", "--extra", "eval", "--no-dev", "--frozen"],
        env=sync_environment,
    )
    executable = _eval_python(environment)
    if not executable.is_file():
        raise RuntimeError(f"uv did not create the expected interpreter: {executable}")
    _run([str(runner), "-m", "uv", "pip", "check", "--python", str(executable)])
    probe = _run(
        [
            str(executable),
            "-c",
            (
                "import importlib.metadata as m,json,spacy.util;"
                "print(json.dumps({'ragchecker':m.version('ragchecker'),"
                "'refchecker':m.version('refchecker'),"
                "'spacy_model':spacy.util.is_package('en_core_web_sm')}))"
            ),
        ]
    )
    versions = json.loads(probe.stdout.strip().splitlines()[-1])
    expected = {
        "ragchecker": "0.1.9",
        "refchecker": "0.2.17",
        "spacy_model": True,
    }
    if versions != expected:
        raise RuntimeError(f"Evaluation environment version mismatch: {versions!r}")
    return {
        "environment": str(environment),
        "python": str(executable.resolve()),
        "uv": uv_probe.stdout.strip(),
        "versions": versions,
        "lockfile": str((PROJECT_ROOT / "uv.lock").resolve()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=PROJECT_ROOT / ".venv-eval")
    args = parser.parse_args(argv)
    result = setup_eval_environment(args.target)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "default_eval_python",
    "main",
    "resolve_eval_python",
    "setup_eval_environment",
]
