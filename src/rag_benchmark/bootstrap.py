from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from rag_benchmark.io import atomic_write_json
from rag_benchmark.settings import DEFAULT_EXTERNAL_DIR, PROJECT_ROOT, load_yaml


def _run(command: list[str], *, cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, check=check, text=True, capture_output=True)


def _git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(["git", *arguments], cwd=repo, check=check)


def clone_or_verify(name: str, spec: dict[str, Any], external_dir: Path) -> dict[str, Any]:
    destination = external_dir / str(spec["directory"])
    expected_url = str(spec["url"])
    expected_commit = str(spec["commit"])

    if not destination.exists():
        clone = ["git", "-c", "http.version=HTTP/1.1", "clone", "--filter=blob:none", "--no-checkout"]
        clone.extend([expected_url, str(destination)])
        _run(clone, cwd=external_dir)
        _git(destination, "checkout", "--detach", expected_commit)
    elif not (destination / ".git").is_dir():
        raise RuntimeError(f"Refusing to use non-git upstream path: {destination}")

    status = _git(destination, "status", "--porcelain").stdout
    if status:
        raise RuntimeError(f"Upstream {name} is dirty; refusing to alter it:\n{status}")

    origin = _git(destination, "remote", "get-url", "origin").stdout.strip()
    if origin.rstrip("/").removesuffix(".git") != expected_url.rstrip("/").removesuffix(".git"):
        raise RuntimeError(f"Upstream {name} origin mismatch: {origin}")

    commit = _git(destination, "rev-parse", "HEAD").stdout.strip()
    if commit != expected_commit:
        _git(destination, "cat-file", "-e", f"{expected_commit}^{{commit}}")
        _git(destination, "checkout", "--detach", expected_commit)
        commit = _git(destination, "rev-parse", "HEAD").stdout.strip()

    _git(destination, "diff", "--exit-code")
    return {
        "name": name,
        "path": str(destination),
        "url": origin,
        "commit": commit,
        "tag": spec.get("tag"),
        "clean": True,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified(path: Path, spec: dict[str, Any]) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == int(spec["size"])
        and sha256_file(path) == str(spec["sha256"])
    )


def download_dataset(lock: dict[str, Any], *, force: bool = False) -> list[dict[str, Any]]:
    dataset = lock["dataset"]
    revision = str(dataset["revision"])
    destination = PROJECT_ROOT / "data" / "raw" / "multihop" / revision
    destination.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for filename, spec in dataset["files"].items():
        target = destination / filename
        if target.exists() and not force and _verified(target, spec):
            results.append({"filename": filename, "path": str(target), "verified": True, "cached": True})
            continue
        if target.exists():
            suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = target.with_name(f"{target.name}.invalid-{suffix}")
            shutil.move(target, backup)

        url = f"{str(dataset['repository']).rstrip('/')}/resolve/{revision}/{filename}?download=true"
        partial = target.with_suffix(target.suffix + ".partial")
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        stream.write(chunk)
            partial.replace(target)
        finally:
            if partial.exists():
                partial.unlink()

        if not _verified(target, spec):
            raise RuntimeError(f"Checksum or size mismatch for {target}")
        results.append({"filename": filename, "path": str(target), "verified": True, "cached": False})

    atomic_write_json(
        destination / "manifest.json",
        {
            "source": dataset["repository"],
            "revision": revision,
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "files": results,
        },
    )
    return results


def bootstrap(*, external_dir: Path = DEFAULT_EXTERNAL_DIR, force_download: bool = False) -> dict[str, Any]:
    lock = load_yaml("upstreams.lock.yaml")
    external_dir = external_dir.resolve()
    external_dir.mkdir(parents=True, exist_ok=True)
    repositories = [
        clone_or_verify(name, spec, external_dir)
        for name, spec in lock["repositories"].items()
    ]
    files = download_dataset(lock, force=force_download)
    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "external_dir": str(external_dir),
        "repositories": repositories,
        "dataset_files": files,
    }
    atomic_write_json(PROJECT_ROOT / "reports" / "bootstrap.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Clone pinned read-only upstreams and verify MultiHop-RAG data"
    )
    parser.add_argument("--external-dir", type=Path, default=DEFAULT_EXTERNAL_DIR)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = bootstrap(external_dir=args.external_dir, force_download=args.force_download)
    except (RuntimeError, subprocess.CalledProcessError, httpx.HTTPError) as exc:
        print(f"bootstrap failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(
        f"Verified {len(result['repositories'])} clean upstreams "
        f"and {len(result['dataset_files'])} data files"
    )


if __name__ == "__main__":
    main()
