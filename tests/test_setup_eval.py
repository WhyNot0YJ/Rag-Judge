from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import rag_benchmark.setup_eval as setup_eval


def test_setup_eval_uses_a_dedicated_frozen_uv_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(setup_eval, "PROJECT_ROOT", tmp_path)
    target = tmp_path / ".venv-eval"
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(command: list[str], **kwargs: Any) -> setup_eval.subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        if "sync" in command:
            executable = setup_eval._eval_python(target)  # noqa: SLF001 - contract test
            executable.parent.mkdir(parents=True)
            executable.touch()
        if command[-1].startswith("import importlib.metadata"):
            output = json.dumps(
                {"ragchecker": "0.1.9", "refchecker": "0.2.17", "spacy_model": True}
            )
        elif "--version" in command:
            output = "uv 0.8.22\n"
        else:
            output = ""
        return setup_eval.subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(setup_eval, "_run", fake_run)
    result = setup_eval.setup_eval_environment(target)

    sync_call = next(call for call in calls if "sync" in call[0])
    assert sync_call[0][-4:] == ["--extra", "eval", "--no-dev", "--frozen"]
    assert sync_call[1]["env"]["UV_PROJECT_ENVIRONMENT"] == str(target)
    assert any("check" in call[0] and "--python" in call[0] for call in calls)
    assert result["versions"]["ragchecker"] == "0.1.9"


def test_setup_eval_rejects_a_target_outside_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(setup_eval, "PROJECT_ROOT", tmp_path / "project")
    setup_eval.PROJECT_ROOT.mkdir()

    with pytest.raises(RuntimeError, match="inside the project"):
        setup_eval.setup_eval_environment(tmp_path / "outside")


def test_resolve_eval_python_prefers_explicit_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAGCHECKER_PYTHON", "environment-worker")

    assert setup_eval.resolve_eval_python("explicit-worker") == "explicit-worker"
    assert setup_eval.resolve_eval_python() == "environment-worker"


def test_resolve_eval_python_auto_detects_managed_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RAGCHECKER_PYTHON", raising=False)
    monkeypatch.setattr(setup_eval, "PROJECT_ROOT", tmp_path)
    executable = setup_eval.default_eval_python()
    executable.parent.mkdir(parents=True)
    executable.touch()

    assert setup_eval.resolve_eval_python() == str(executable.resolve())
