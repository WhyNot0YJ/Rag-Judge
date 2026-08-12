from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from rag_benchmark.io import atomic_write_json
from rag_benchmark.settings import DEFAULT_EXTERNAL_DIR, PROJECT_ROOT, load_local_env, load_yaml


def _command(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    except FileNotFoundError as exc:
        return subprocess.CompletedProcess(command, 127, "", str(exc))


def _version(command: list[str]) -> dict[str, Any]:
    result = _command(command)
    text = (result.stdout or result.stderr).strip()
    return {"available": result.returncode == 0, "version": text or None, "returncode": result.returncode}


def integrity(external_dir: Path = DEFAULT_EXTERNAL_DIR) -> dict[str, Any]:
    lock = load_yaml("upstreams.lock.yaml")
    repositories: dict[str, Any] = {}
    all_clean = True
    for name, spec in lock["repositories"].items():
        path = external_dir / str(spec["directory"])
        record: dict[str, Any] = {"path": str(path), "expected_commit": spec["commit"]}
        if not (path / ".git").is_dir():
            record.update({"present": False, "clean": False, "error": "missing repository"})
            all_clean = False
        else:
            status = _command(["git", "status", "--porcelain"], cwd=path)
            diff = _command(["git", "diff", "--exit-code"], cwd=path)
            commit = _command(["git", "rev-parse", "HEAD"], cwd=path)
            actual = commit.stdout.strip() if commit.returncode == 0 else None
            clean = status.returncode == 0 and not status.stdout and diff.returncode == 0
            locked = actual == spec["commit"]
            record.update(
                {
                    "present": True,
                    "actual_commit": actual,
                    "locked": locked,
                    "clean": clean,
                    "porcelain": status.stdout.splitlines(),
                }
            )
            all_clean = all_clean and clean and locked
        repositories[name] = record
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "all_clean_and_locked": all_clean,
        "repositories": repositories,
    }
    atomic_write_json(PROJECT_ROOT / "reports" / "upstream_integrity.json", report)
    return report


def environment_check() -> dict[str, Any]:
    load_local_env()
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(PROJECT_ROOT.anchor)
    docker = _version(["docker", "--version"])
    compose = _version(["docker", "compose", "version"])
    docker_info = _command(["docker", "info", "--format", "{{.ServerVersion}}"])
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "ram_gib": round(memory.total / 1024**3, 2),
        "available_ram_gib": round(memory.available / 1024**3, 2),
        "disk_total_gib": round(disk.total / 1024**3, 2),
        "disk_free_gib": round(disk.free / 1024**3, 2),
        "python": sys.version.split()[0],
        "git": _version(["git", "--version"]),
        "docker": docker,
        "docker_compose": compose,
        "docker_daemon": {
            "running": docker_info.returncode == 0,
            "server_version": docker_info.stdout.strip() or None,
        },
        "github_cli": _version(["gh", "--version"]),
        "configuration": {
            name: bool(os.getenv(name))
            for name in (
                "DASHSCOPE_API_KEY",
                "BAILIAN_REGION",
                "BAILIAN_WORKSPACE_ID",
                "BAILIAN_BASE_URL",
                "BAILIAN_RERANK_BASE_URL",
                "RAGFLOW_API_KEY",
                "RAGFLOW_RERANK_ID",
            )
        },
    }
    report["upstream_integrity"] = integrity()["all_clean_and_locked"]
    atomic_write_json(PROJECT_ROOT / "reports" / "environment.json", report)
    return report


def compose(action: str, external_dir: Path = DEFAULT_EXTERNAL_DIR) -> None:
    if action not in {"up", "down"}:
        raise ValueError(action)
    ragflow_docker = external_dir / "ragflow" / "docker"
    if not (ragflow_docker / "docker-compose.yml").is_file():
        raise RuntimeError("Pinned RAGFlow checkout is missing; run make bootstrap first")
    if not integrity(external_dir)["all_clean_and_locked"]:
        raise RuntimeError("Upstream integrity failed; refusing to run Compose")
    override = PROJECT_ROOT / "configs" / "ragflow.compose.override.yaml"
    command = [
        "docker",
        "compose",
        "-f",
        "docker-compose.yml",
        "-f",
        str(override),
        action,
    ]
    if action == "up":
        command.append("-d")
    result = subprocess.run(command, cwd=ragflow_docker, check=False)
    if result.returncode:
        raise RuntimeError(f"docker compose {action} failed with exit code {result.returncode}")


_SECRET_PATTERNS = (
    re.compile(r"(?i)\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(
        r"(?i)\b(?:DASHSCOPE_API_KEY|OPENAI_API_KEY|api[_-]?key|client[_-]?secret)\s*[:=]\s*['\"]?([^\s'\"#]{12,})"
    ),
)


def secret_scan() -> dict[str, Any]:
    listing = _command(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=PROJECT_ROOT,
    )
    if listing.returncode:
        raise RuntimeError(listing.stderr.strip())
    findings: list[dict[str, Any]] = []
    for relative in filter(None, listing.stdout.split("\0")):
        path = PROJECT_ROOT / relative
        if not path.is_file() or path.stat().st_size > 5 * 1024 * 1024:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(lines, start=1):
            if any(pattern.search(line) for pattern in _SECRET_PATTERNS):
                findings.append({"path": relative.replace("\\", "/"), "line": line_number})
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "finding_count": len(findings),
        "findings": findings,
    }
    atomic_write_json(PROJECT_ROOT / "reports" / "secret_scan.json", report)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark environment and operations")
    parser.add_argument("action", choices=("check", "start", "stop", "integrity", "secrets"))
    args = parser.parse_args(argv)
    if args.action == "check":
        report = environment_check()
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.action == "start":
        compose("up")
    elif args.action == "stop":
        compose("down")
    elif args.action == "integrity":
        report = integrity()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["all_clean_and_locked"]:
            raise SystemExit(1)
    elif args.action == "secrets":
        report = secret_scan()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["finding_count"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
