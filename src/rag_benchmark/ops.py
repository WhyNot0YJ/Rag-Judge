from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from rag_benchmark.io import atomic_write_json
from rag_benchmark.settings import (
    DEFAULT_EXTERNAL_DIR,
    PROJECT_ROOT,
    load_local_env,
    load_yaml,
    resolve_bailian_endpoints,
)
from rag_benchmark.setup_eval import resolve_eval_python

COMPOSE_PROJECT_NAME = "ragflow-multihop-benchmark"
LEGACY_COMPOSE_PROJECT_NAME = "docker"
MINIMUM_COMPOSE_VERSION = (2, 24, 4)
MINIMUM_GIT_VERSION = (2, 40, 0)
SUPPORTED_PYTHON_MIN = (3, 10)
SUPPORTED_PYTHON_MAX = (3, 12)

_PRIVATE_COMPOSE_SERVICES = {
    "es01",
    "opensearch01",
    "infinity",
    "oceanbase",
    "seekdb",
    "sandbox-executor-manager",
    "mysql",
    "minio",
    "redis",
    "nats",
    "tei-cpu",
    "tei-gpu",
    "kibana",
}
_RAGFLOW_SERVICES = {"ragflow-cpu", "ragflow-gpu"}


def _command(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        return subprocess.CompletedProcess(command, 127, "", str(exc))


def _version(command: list[str]) -> dict[str, Any]:
    result = _command(command)
    text = (result.stdout or result.stderr).strip()
    parsed = _parse_version(text)
    return {
        "available": result.returncode == 0,
        "version": text or None,
        "parsed": ".".join(str(value) for value in parsed) if parsed else None,
        "returncode": result.returncode,
    }


def _parse_version(value: str) -> tuple[int, int, int] | None:
    match = re.search(r"(?<!\d)v?(\d+)\.(\d+)\.(\d+)", value)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def dataset_integrity(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Verify the locked MultiHop-RAG artifacts without downloading or repairing them."""

    lock = load_yaml(project_root / "upstreams.lock.yaml")
    dataset = lock["dataset"]
    revision = str(dataset["revision"])
    directory = project_root / "data" / "raw" / "multihop" / revision
    files: dict[str, dict[str, Any]] = {}
    all_verified = True
    for filename, raw_spec in dataset["files"].items():
        spec = dict(raw_spec)
        path = directory / str(filename)
        present = path.is_file()
        actual_size = path.stat().st_size if present else None
        size_matches = actual_size == int(spec["size"])
        actual_sha256 = _sha256_file(path) if present and size_matches else None
        sha256_matches = actual_sha256 == str(spec["sha256"])
        verified = present and size_matches and sha256_matches
        files[str(filename)] = {
            "path": str(path),
            "present": present,
            "actual_size": actual_size,
            "expected_size": int(spec["size"]),
            "size_matches": size_matches,
            "sha256_matches": sha256_matches,
            "verified": verified,
        }
        all_verified = all_verified and verified
    return {
        "revision": revision,
        "directory": str(directory),
        "all_verified": all_verified,
        "files": files,
    }


def _compose_paths(external_dir: Path) -> tuple[Path, Path]:
    ragflow_docker = external_dir / "ragflow" / "docker"
    override = PROJECT_ROOT / "configs" / "ragflow.compose.override.yaml"
    return ragflow_docker, override


def _compose_command(
    external_dir: Path,
    *,
    project_name: str = COMPOSE_PROJECT_NAME,
) -> tuple[Path, list[str]]:
    ragflow_docker, override = _compose_paths(external_dir)
    return ragflow_docker, [
        "docker",
        "compose",
        "--project-name",
        project_name,
        "-f",
        "docker-compose.yml",
        "-f",
        str(override),
    ]


def _normalize_ports(service: dict[str, Any]) -> set[tuple[str, str, int, str]]:
    normalized: set[tuple[str, str, int, str]] = set()
    for port in service.get("ports") or []:
        if not isinstance(port, dict):
            continue
        target_raw = port.get("target")
        if not isinstance(target_raw, (int, str)):
            continue
        try:
            target = int(target_raw)
        except (TypeError, ValueError):
            continue
        normalized.add(
            (
                str(port.get("host_ip") or ""),
                str(port.get("published") or ""),
                target,
                str(port.get("protocol") or "tcp"),
            )
        )
    return normalized


def compose_configuration_check(external_dir: Path = DEFAULT_EXTERNAL_DIR) -> dict[str, Any]:
    """Validate both Compose syntax and the integration's host-port boundary."""

    ragflow_docker, base = _compose_command(external_dir)
    compose_file = ragflow_docker / "docker-compose.yml"
    override = PROJECT_ROOT / "configs" / "ragflow.compose.override.yaml"
    if not compose_file.is_file() or not override.is_file():
        return {
            "valid": False,
            "safe_ports": False,
            "project_name": False,
            "error": "pinned Compose file or integration override is missing",
        }

    quiet = _command([*base, "config", "--quiet"], cwd=ragflow_docker)
    if quiet.returncode:
        return {
            "valid": False,
            "safe_ports": False,
            "project_name": False,
            "error": "docker compose config --quiet failed",
        }

    rendered = _command(
        [*base, "--profile", "*", "config", "--format", "json"],
        cwd=ragflow_docker,
    )
    if rendered.returncode:
        return {
            "valid": True,
            "safe_ports": False,
            "project_name": False,
            "error": "could not inspect rendered Compose configuration",
        }
    try:
        configuration = json.loads(rendered.stdout)
    except json.JSONDecodeError:
        return {
            "valid": True,
            "safe_ports": False,
            "project_name": False,
            "error": "rendered Compose configuration was not JSON",
        }

    services = configuration.get("services") or {}
    private_ports_absent = all(
        not _normalize_ports(services.get(name) or {})
        for name in _PRIVATE_COMPOSE_SERVICES
        if name in services
    )
    expected_ragflow_ports = {
        ("127.0.0.1", "80", 80, "tcp"),
        ("127.0.0.1", "9380", 9380, "tcp"),
    }
    ragflow_ports_safe = all(
        _normalize_ports(services.get(name) or {}) == expected_ragflow_ports
        for name in _RAGFLOW_SERVICES
        if name in services
    )
    ragflow_services_present = bool(_RAGFLOW_SERVICES.intersection(services))
    unexpected_publishers = sorted(
        name
        for name, service in services.items()
        if name not in _RAGFLOW_SERVICES and _normalize_ports(service or {})
    )
    project_name_matches = configuration.get("name") == COMPOSE_PROJECT_NAME
    safe_ports = (
        private_ports_absent
        and ragflow_services_present
        and ragflow_ports_safe
        and not unexpected_publishers
    )
    return {
        "valid": True,
        "safe_ports": safe_ports,
        "project_name": project_name_matches,
        "unexpected_published_services": unexpected_publishers,
        "error": None,
    }


def _resolve_executable(value: str) -> str | None:
    candidate = Path(value)
    if candidate.is_file():
        return str(candidate)
    return shutil.which(value)


def live_configuration_check() -> dict[str, Any]:
    """Check all non-optional configuration required by the five live experiments."""

    load_local_env()
    configured = {
        name: bool(os.getenv(name, "").strip())
        for name in (
            "DASHSCOPE_API_KEY",
            "BAILIAN_REGION",
            "BAILIAN_WORKSPACE_ID",
            "BAILIAN_BASE_URL",
            "BAILIAN_RERANK_BASE_URL",
            "RAGFLOW_API_KEY",
            "RAGFLOW_RERANK_ID",
            "RAGCHECKER_PYTHON",
        )
    }

    try:
        endpoints = resolve_bailian_endpoints(require=True)
        endpoints_ready = endpoints is not None
    except (RuntimeError, ValueError):
        endpoints_ready = False

    worker_value = resolve_eval_python() or ""
    configured["RAGCHECKER_PYTHON"] = bool(worker_value)
    worker_executable = _resolve_executable(worker_value) if worker_value else None
    worker_ready = False
    if worker_executable:
        worker_probe = _command(
            [
                worker_executable,
                "-c",
                (
                    "import sys; from importlib.metadata import version; "
                    "assert (3, 10) <= sys.version_info[:2] <= (3, 12); "
                    "assert version('ragchecker') == '0.1.9'; "
                    "assert version('refchecker') == '0.2.17'; "
                    "import spacy.util; assert spacy.util.is_package('en_core_web_sm')"
                ),
            ]
        )
        worker_ready = worker_probe.returncode == 0

    models = load_yaml("configs/models.yaml")
    bailian_models = models.get("bailian") or {}
    model_configuration_ready = all(
        bool(str((bailian_models.get(section) or {}).get("model") or "").strip())
        for section in ("generator", "judge", "embedding", "reranker")
    )
    e3 = load_yaml("configs/e3_reranker.yaml")
    rerank_mode = str((e3.get("retrieval") or {}).get("rerank_mode") or "none")
    native_reranker_ready = rerank_mode != "ragflow_native" or configured["RAGFLOW_RERANK_ID"]
    required_environment_ready = all(
        configured[name] for name in ("DASHSCOPE_API_KEY", "RAGFLOW_API_KEY")
    ) and native_reranker_ready
    ready = (
        required_environment_ready
        and endpoints_ready
        and worker_ready
        and model_configuration_ready
    )
    return {
        "ready": ready,
        "configured": configured,
        "bailian_endpoints_valid": endpoints_ready,
        "ragchecker_worker_valid": worker_ready,
        "model_configuration_valid": model_configuration_ready,
        "rerank_mode": rerank_mode,
        "reranker_configuration_valid": native_reranker_ready,
    }


def environment_check() -> dict[str, Any]:
    load_local_env()
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(PROJECT_ROOT.anchor)
    logical_cpu_count = psutil.cpu_count(logical=True) or 0
    architecture_supported = platform.machine().lower() in {"amd64", "x86_64"}
    cpu_supported = logical_cpu_count >= 4
    ram_supported = memory.total >= 16 * 1024**3
    disk_supported = disk.free >= 50 * 1024**3
    vm_max_map_count_supported = True
    vm_max_map_count: int | None = None
    if platform.system() == "Linux":
        try:
            vm_max_map_count = int(Path("/proc/sys/vm/max_map_count").read_text().strip())
            vm_max_map_count_supported = vm_max_map_count >= 262144
        except (OSError, ValueError):
            vm_max_map_count_supported = False
    python_version = sys.version_info[:2]
    python_supported = SUPPORTED_PYTHON_MIN <= python_version <= SUPPORTED_PYTHON_MAX
    git = _version(["git", "--version"])
    git_parsed = _parse_version(str(git.get("version") or ""))
    git_supported = bool(git["available"]) and git_parsed is not None and git_parsed >= MINIMUM_GIT_VERSION
    docker = _version(["docker", "--version"])
    compose = _version(["docker", "compose", "version"])
    compose_parsed = _parse_version(str(compose.get("version") or ""))
    compose_supported = (
        bool(compose["available"])
        and compose_parsed is not None
        and compose_parsed >= MINIMUM_COMPOSE_VERSION
    )
    docker_info = _command(["docker", "info", "--format", "{{.ServerVersion}}"])
    upstream = integrity()
    dataset = dataset_integrity()
    compose_configuration = compose_configuration_check()
    live_configuration = live_configuration_check()
    checks = {
        "architecture_supported": {
            "ok": architecture_supported,
            "detail": "the pinned RAGFlow deployment requires x86_64/AMD64",
        },
        "cpu_capacity": {
            "ok": cpu_supported,
            "detail": "RAGFlow requires at least 4 logical CPUs",
        },
        "ram_capacity": {
            "ok": ram_supported,
            "detail": "RAGFlow requires at least 16 GiB total RAM",
        },
        "disk_capacity": {
            "ok": disk_supported,
            "detail": "at least 50 GiB free disk is required before ingestion",
        },
        "vm_max_map_count": {
            "ok": vm_max_map_count_supported,
            "detail": "Linux requires vm.max_map_count >= 262144",
        },
        "python_supported": {
            "ok": python_supported,
            "detail": "Python 3.10 through 3.12 is required",
        },
        "git_supported": {
            "ok": git_supported,
            "detail": "Git 2.40 or newer must be on PATH",
        },
        "docker_cli_available": {
            "ok": bool(docker["available"]),
            "detail": "Docker CLI must be on PATH",
        },
        "docker_compose_supported": {
            "ok": compose_supported,
            "detail": "Docker Compose 2.24.4 or newer is required",
        },
        "docker_daemon_running": {
            "ok": docker_info.returncode == 0,
            "detail": "Docker daemon must respond to docker info",
        },
        "upstreams_clean_and_locked": {
            "ok": bool(upstream["all_clean_and_locked"]),
            "detail": "all upstream checkouts must be present, clean, and at locked SHAs",
        },
        "dataset_checksums": {
            "ok": bool(dataset["all_verified"]),
            "detail": "both locked MultiHop-RAG files must match size and SHA-256",
        },
        "compose_config_valid": {
            "ok": bool(compose_configuration["valid"]),
            "detail": "docker compose config --quiet must pass",
        },
        "compose_ports_safe": {
            "ok": bool(compose_configuration["safe_ports"]),
            "detail": "only RAGFlow 80/9380 may be published, both on 127.0.0.1",
        },
        "compose_project_isolated": {
            "ok": bool(compose_configuration["project_name"]),
            "detail": f"Compose project must be {COMPOSE_PROJECT_NAME}",
        },
        "live_configuration": {
            "ok": bool(live_configuration["ready"]),
            "detail": "Bailian, RAGFlow, reranker, and isolated RAGChecker settings are required",
        },
    }
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ready": all(bool(check["ok"]) for check in checks.values()),
        "checks": checks,
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "logical_cpu_count": logical_cpu_count,
        "ram_gib": round(memory.total / 1024**3, 2),
        "available_ram_gib": round(memory.available / 1024**3, 2),
        "disk_total_gib": round(disk.total / 1024**3, 2),
        "disk_free_gib": round(disk.free / 1024**3, 2),
        "vm_max_map_count": vm_max_map_count,
        "python": sys.version.split()[0],
        "git": git,
        "docker": docker,
        "docker_compose": compose,
        "docker_daemon": {
            "running": docker_info.returncode == 0,
            "server_version": docker_info.stdout.strip() or None,
        },
        "github_cli": _version(["gh", "--version"]),
        "configuration": live_configuration,
        "dataset_integrity": dataset,
        "compose_configuration": compose_configuration,
        "compose_image_provenance": [
            *compose_image_provenance(COMPOSE_PROJECT_NAME),
            *compose_image_provenance(LEGACY_COMPOSE_PROJECT_NAME),
        ],
        "upstream_integrity": upstream["all_clean_and_locked"],
    }
    atomic_write_json(PROJECT_ROOT / "reports" / "environment.json", report)
    return report


def _compose_project_has_containers(project_name: str) -> bool:
    result = _command(
        [
            "docker",
            "ps",
            "-a",
            "--filter",
            f"label=com.docker.compose.project={project_name}",
            "--format",
            "{{.ID}}",
        ]
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def compose_image_provenance(project_name: str = COMPOSE_PROJECT_NAME) -> list[dict[str, Any]]:
    """Record immutable image digests for currently created project containers."""

    listing = _command(
        [
            "docker",
            "ps",
            "-a",
            "--filter",
            f"label=com.docker.compose.project={project_name}",
            "--format",
            "{{.ID}}",
        ]
    )
    if listing.returncode:
        return []
    provenance: list[dict[str, Any]] = []
    for container_id in filter(None, listing.stdout.splitlines()):
        inspected = _command(
            [
                "docker",
                "inspect",
                "--format",
                "{{json .}}",
                container_id,
            ]
        )
        if inspected.returncode:
            continue
        try:
            container = json.loads(inspected.stdout)
        except json.JSONDecodeError:
            continue
        image_reference = str((container.get("Config") or {}).get("Image") or "")
        image_id = str(container.get("Image") or "")
        image = _command(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{json .RepoDigests}}",
                image_id,
            ]
        )
        repo_digests: list[str] = []
        if image.returncode == 0:
            try:
                parsed = json.loads(image.stdout)
                if isinstance(parsed, list):
                    repo_digests = sorted(str(value) for value in parsed)
            except json.JSONDecodeError:
                pass
        labels = (container.get("Config") or {}).get("Labels") or {}
        provenance.append(
            {
                "project_name": project_name,
                "service": labels.get("com.docker.compose.service"),
                "container_id": container_id,
                "image_reference": image_reference or None,
                "image_id": image_id or None,
                "repo_digests": repo_digests,
            }
        )
    return sorted(provenance, key=lambda item: str(item.get("service") or ""))


def _legacy_migration_guard() -> None:
    """Refuse an implicit namespace migration that could orphan persistent data."""

    if not _compose_project_has_containers(COMPOSE_PROJECT_NAME) and _compose_project_has_containers(
        LEGACY_COMPOSE_PROJECT_NAME
    ):
        raise RuntimeError(
            "Legacy RAGFlow Compose project 'docker' exists while the isolated project "
            f"'{COMPOSE_PROJECT_NAME}' does not. Stop it explicitly with the exact legacy "
            "Compose files, then migrate its named volumes deliberately; no volume has been "
            "deleted or moved automatically. See README 'Safe Compose project migration'."
        )


def compose(action: str, external_dir: Path = DEFAULT_EXTERNAL_DIR) -> None:
    if action not in {"up", "down"}:
        raise ValueError(action)
    ragflow_docker, command = _compose_command(external_dir)
    if not (ragflow_docker / "docker-compose.yml").is_file():
        raise RuntimeError("Pinned RAGFlow checkout is missing; run make bootstrap first")
    if not integrity(external_dir)["all_clean_and_locked"]:
        raise RuntimeError("Upstream integrity failed; refusing to run Compose")
    compose_version = _version(["docker", "compose", "version"])
    parsed = _parse_version(str(compose_version.get("version") or ""))
    if not compose_version["available"] or parsed is None or parsed < MINIMUM_COMPOSE_VERSION:
        raise RuntimeError("Docker Compose 2.24.4 or newer is required")
    rendered = compose_configuration_check(external_dir)
    if not (
        rendered["valid"]
        and rendered["safe_ports"]
        and rendered["project_name"]
    ):
        raise RuntimeError("Compose configuration failed syntax, project-name, or port-safety validation")
    if action == "up":
        _legacy_migration_guard()
    command.append(action)
    if action == "up":
        command.append("-d")
    result = subprocess.run(command, cwd=ragflow_docker, check=False)
    if result.returncode:
        raise RuntimeError(f"docker compose {action} failed with exit code {result.returncode}")


_SECRET_PATTERNS = (
    re.compile(r"(?i)\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(
        r"(?i)\bragflow-(?=[A-Za-z0-9_-]{20,}\b)(?=[A-Za-z0-9_-]*\d)"
        r"[A-Za-z0-9_-]{20,}\b"
    ),
    re.compile(r"(?i)\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9_.-]{16,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(
        r"(?i)(?:^|[^A-Za-z0-9_])(?:DASHSCOPE_API_KEY|RAGFLOW_API_KEY|OPENAI_API_KEY|"
        r"api[_-]?key|client[_-]?secret)\s*[:=]\s*['\"]?([^\s'\"#]{12,})"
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

    def scan_lines(relative: str, lines: list[str], *, source: str) -> None:
        for line_number, line in enumerate(lines, start=1):
            if any(pattern.search(line) for pattern in _SECRET_PATTERNS):
                findings.append(
                    {
                        "path": relative.replace("\\", "/"),
                        "line": line_number,
                        "source": source,
                    }
                )

    scanned_working_paths: set[Path] = set()
    for relative in filter(None, listing.stdout.split("\0")):
        path = PROJECT_ROOT / relative
        if not path.is_file() or path.stat().st_size > 5 * 1024 * 1024:
            continue
        scanned_working_paths.add(path.resolve())
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        scan_lines(relative, lines, source="working_tree")

    # Runtime results are intentionally gitignored but are still forbidden from
    # containing credentials. Scan them line-by-line so a full JSONL benchmark
    # cannot evade the gate merely by exceeding the tracked-file size limit.
    for runtime_root in (PROJECT_ROOT / "results", PROJECT_ROOT / "reports"):
        if not runtime_root.is_dir():
            continue
        for path in runtime_root.rglob("*"):
            if (
                not path.is_file()
                or path.resolve() in scanned_working_paths
                or path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".pdf"}
            ):
                continue
            try:
                with path.open("r", encoding="utf-8", errors="replace") as stream:
                    for line_number, line in enumerate(stream, start=1):
                        if any(pattern.search(line) for pattern in _SECRET_PATTERNS):
                            findings.append(
                                {
                                    "path": path.relative_to(PROJECT_ROOT).as_posix(),
                                    "line": line_number,
                                    "source": "runtime_artifact",
                                }
                            )
            except OSError:
                continue

    # Also inspect staged blobs. A credential must not evade the release gate
    # by being staged and then removed only from the working-tree copy.
    staged = _command(["git", "ls-files", "--cached", "-z"], cwd=PROJECT_ROOT)
    if staged.returncode:
        raise RuntimeError(staged.stderr.strip())
    for relative in filter(None, staged.stdout.split("\0")):
        blob = _command(["git", "show", f":{relative}"], cwd=PROJECT_ROOT)
        if blob.returncode or len(blob.stdout.encode("utf-8", errors="replace")) > 5 * 1024 * 1024:
            continue
        scan_lines(relative, blob.stdout.splitlines(), source="git_index")

    findings = [
        dict(values)
        for values in {
            (item["path"], item["line"], item["source"]): item for item in findings
        }.values()
    ]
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
        if not report["ready"]:
            raise SystemExit(1)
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
