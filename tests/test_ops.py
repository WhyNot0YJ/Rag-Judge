from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from rag_benchmark import ops


def _completed(command: list[str], returncode: int = 0, stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, returncode, stdout, "")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Docker Compose version v2.24.4", (2, 24, 4)),
        ("Docker Compose version v5.3.1-desktop.1", (5, 3, 1)),
        ("not a version", None),
    ],
)
def test_parse_version(raw: str, expected: tuple[int, int, int] | None) -> None:
    assert ops._parse_version(raw) == expected


def test_dataset_integrity_verifies_locked_size_and_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = b"locked dataset"
    revision = "revision"
    target = tmp_path / "data" / "raw" / "multihop" / revision / "dataset.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(content)
    lock = {
        "dataset": {
            "revision": revision,
            "files": {
                "dataset.json": {
                    "size": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            },
        }
    }
    monkeypatch.setattr(ops, "load_yaml", lambda _: lock)

    result = ops.dataset_integrity(tmp_path)

    assert result["all_verified"] is True
    assert result["files"]["dataset.json"]["verified"] is True


def test_dataset_integrity_rejects_digest_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    revision = "revision"
    target = tmp_path / "data" / "raw" / "multihop" / revision / "dataset.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"wrong")
    lock = {
        "dataset": {
            "revision": revision,
            "files": {"dataset.json": {"size": 5, "sha256": "0" * 64}},
        }
    }
    monkeypatch.setattr(ops, "load_yaml", lambda _: lock)

    result = ops.dataset_integrity(tmp_path)

    assert result["all_verified"] is False
    assert result["files"]["dataset.json"]["verified"] is False


def test_compose_configuration_accepts_only_loopback_public_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ragflow_docker = tmp_path / "ragflow" / "docker"
    ragflow_docker.mkdir(parents=True)
    (ragflow_docker / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    monkeypatch.setattr(ops, "PROJECT_ROOT", tmp_path)
    override = tmp_path / "configs" / "ragflow.compose.override.yaml"
    override.parent.mkdir()
    override.write_text("services: {}\n", encoding="utf-8")
    rendered = {
        "name": ops.COMPOSE_PROJECT_NAME,
        "services": {
            "mysql": {},
            "redis": {"ports": []},
            "ragflow-cpu": {
                "ports": [
                    {"host_ip": "127.0.0.1", "published": "80", "target": 80, "protocol": "tcp"},
                    {
                        "host_ip": "127.0.0.1",
                        "published": "9380",
                        "target": 9380,
                        "protocol": "tcp",
                    },
                ]
            },
        },
    }
    responses = iter(
        [
            _completed([], stdout=""),
            _completed([], stdout=json.dumps(rendered)),
        ]
    )
    monkeypatch.setattr(ops, "_command", lambda *_args, **_kwargs: next(responses))

    result = ops.compose_configuration_check(tmp_path)

    assert result["valid"] is True
    assert result["safe_ports"] is True
    assert result["project_name"] is True


def test_compose_configuration_rejects_private_service_host_port(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ragflow_docker = tmp_path / "ragflow" / "docker"
    ragflow_docker.mkdir(parents=True)
    (ragflow_docker / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    monkeypatch.setattr(ops, "PROJECT_ROOT", tmp_path)
    override = tmp_path / "configs" / "ragflow.compose.override.yaml"
    override.parent.mkdir()
    override.write_text("services: {}\n", encoding="utf-8")
    rendered = {
        "name": ops.COMPOSE_PROJECT_NAME,
        "services": {
            "mysql": {"ports": [{"published": "3306", "target": 3306}]},
            "ragflow-cpu": {
                "ports": [
                    {"host_ip": "127.0.0.1", "published": "80", "target": 80},
                    {"host_ip": "127.0.0.1", "published": "9380", "target": 9380},
                ]
            },
        },
    }
    responses = iter([_completed([]), _completed([], stdout=json.dumps(rendered))])
    monkeypatch.setattr(ops, "_command", lambda *_args, **_kwargs: next(responses))

    result = ops.compose_configuration_check(tmp_path)

    assert result["safe_ports"] is False
    assert result["unexpected_published_services"] == ["mysql"]


def test_legacy_migration_guard_never_invokes_destructive_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ops,
        "_compose_project_has_containers",
        lambda name: name == ops.LEGACY_COMPOSE_PROJECT_NAME,
    )

    with pytest.raises(RuntimeError, match="no volume has been deleted or moved automatically"):
        ops._legacy_migration_guard()


def test_compose_image_provenance_records_repo_digests(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _completed([], stdout="container-id\n"),
            _completed(
                [],
                stdout=json.dumps(
                    {
                        "Config": {
                            "Image": "example/ragflow:v1",
                            "Labels": {"com.docker.compose.service": "ragflow-cpu"},
                        },
                        "Image": "sha256:image-id",
                    }
                ),
            ),
            _completed([], stdout=json.dumps(["example/ragflow@sha256:digest"])),
        ]
    )
    monkeypatch.setattr(ops, "_command", lambda *_args, **_kwargs: next(responses))

    result = ops.compose_image_provenance()

    assert result == [
        {
            "project_name": ops.COMPOSE_PROJECT_NAME,
            "service": "ragflow-cpu",
            "container_id": "container-id",
            "image_reference": "example/ragflow:v1",
            "image_id": "sha256:image-id",
            "repo_digests": ["example/ragflow@sha256:digest"],
        }
    ]


def test_check_action_exits_nonzero_when_strict_preflight_is_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ops, "environment_check", lambda: {"ready": False})

    with pytest.raises(SystemExit) as error:
        ops.main(["check"])

    assert error.value.code == 1


@pytest.mark.parametrize(
    ("variable", "value"),
    (
        ("RAGFLOW_API_KEY", "rag" + "flow-" + "abcdefghijklmnopqrstuvwxyz"),
        ("DASHSCOPE_API_KEY", "long-runtime-" + "secret-value"),
    ),
)
def test_secret_scan_detects_named_runtime_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
) -> None:
    tracked = tmp_path / "tracked.txt"
    tracked.write_text(f"{variable}={value}", encoding="utf-8")
    monkeypatch.setattr(ops, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        ops,
        "_command",
        lambda *_args, **_kwargs: _completed([], stdout="tracked.txt\0"),
    )

    result = ops.secret_scan()

    assert result["finding_count"] == 1


def test_secret_scan_includes_gitignored_runtime_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "results" / "small" / "record.jsonl"
    runtime.parent.mkdir(parents=True)
    runtime.write_text(
        "RAGFLOW_API_KEY=" + "rag" + "flow-" + "abcdefghijklmnopqrstuvwxyz",
        encoding="utf-8",
    )
    monkeypatch.setattr(ops, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        ops,
        "_command",
        lambda *_args, **_kwargs: _completed([], stdout=""),
    )

    result = ops.secret_scan()

    assert result["finding_count"] == 1
    assert result["findings"][0]["source"] == "runtime_artifact"


def test_live_configuration_reads_the_nested_bailian_model_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = tmp_path / "python.exe"
    worker.touch()
    for name, value in {
        "DASHSCOPE_API_KEY": "configured-at-runtime",
        "BAILIAN_REGION": "cn-beijing",
        "BAILIAN_WORKSPACE_ID": "workspace",
        "RAGFLOW_API_KEY": "configured-at-runtime",
        "RAGFLOW_RERANK_ID": "rerank@provider",
        "RAGCHECKER_PYTHON": str(worker),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        ops,
        "load_yaml",
        lambda path: (
            {"retrieval": {"rerank_mode": "ragflow_native"}}
            if str(path).endswith("e3_reranker.yaml")
            else {
                "bailian": {
                    role: {"model": f"model-{role}"}
                    for role in ("generator", "judge", "embedding", "reranker")
                }
            }
        ),
    )
    monkeypatch.setattr(ops, "_command", lambda *_args, **_kwargs: _completed([]))

    result = ops.live_configuration_check()

    assert result["model_configuration_valid"] is True
    assert result["ready"] is True


def test_live_configuration_allows_adapter_reranker_without_ragflow_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = tmp_path / "python.exe"
    worker.touch()
    for name, value in {
        "DASHSCOPE_API_KEY": "configured-at-runtime",
        "BAILIAN_REGION": "cn-beijing",
        "BAILIAN_WORKSPACE_ID": "workspace",
        "RAGFLOW_API_KEY": "configured-at-runtime",
        "RAGCHECKER_PYTHON": str(worker),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("RAGFLOW_RERANK_ID", raising=False)
    monkeypatch.setattr(
        ops,
        "load_yaml",
        lambda path: (
            {"retrieval": {"rerank_mode": "bailian_adapter"}}
            if str(path).endswith("e3_reranker.yaml")
            else {
                "bailian": {
                    role: {"model": f"model-{role}"}
                    for role in ("generator", "judge", "embedding", "reranker")
                }
            }
        ),
    )
    monkeypatch.setattr(ops, "_command", lambda *_args, **_kwargs: _completed([]))

    result = ops.live_configuration_check()

    assert result["rerank_mode"] == "bailian_adapter"
    assert result["reranker_configuration_valid"] is True
    assert result["ready"] is True


def test_compose_override_defines_isolated_name_and_safe_port_policy() -> None:
    override = ops.PROJECT_ROOT / "configs" / "ragflow.compose.override.yaml"
    raw = override.read_text(encoding="utf-8")

    assert "name: ragflow-multihop-benchmark" in raw
    assert '"127.0.0.1:80:80"' in raw
    assert '"127.0.0.1:9380:9380"' in raw
    assert "9381:9381" not in raw
    for service in ("es01", "minio", "mysql", "redis"):
        assert f"  {service}:\n    ports: !reset []" in raw


def test_compose_override_is_valid_yaml_after_removing_compose_tags() -> None:
    override = ops.PROJECT_ROOT / "configs" / "ragflow.compose.override.yaml"
    sanitized = override.read_text(encoding="utf-8").replace("!reset ", "").replace("!override\n", "\n")

    parsed = yaml.safe_load(sanitized)

    assert parsed["name"] == ops.COMPOSE_PROJECT_NAME
