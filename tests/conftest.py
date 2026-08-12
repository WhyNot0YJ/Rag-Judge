from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from rag_benchmark.adapters.bailian import BailianClient
from rag_benchmark.adapters.multihop import MultiHopAdapter
from rag_benchmark.adapters.ragflow import RAGFlowClient
from rag_benchmark.retry import RetryPolicy
from rag_benchmark.settings import (
    PROJECT_ROOT,
    BailianEndpoints,
    load_local_env,
    load_yaml,
    resolve_bailian_endpoints,
)
from rag_benchmark.setup_eval import resolve_eval_python


class _FailOnSkip:
    """Turn credential-driven skips into a failing live release gate."""

    def __init__(self) -> None:
        self.skipped: list[str] = []

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(
        self, session: pytest.Session, exitstatus: int | pytest.ExitCode
    ) -> None:
        if self.skipped and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        if self.skipped:
            terminalreporter.write_sep(
                "=",
                f"live gate failed: {len(self.skipped)} test(s) skipped",
                red=True,
                bold=True,
            )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-live",
        action="store_true",
        default=False,
        help="Fail the test session when any selected live test is skipped.",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--require-live"):
        config.pluginmanager.register(_FailOnSkip(), "rag-benchmark-fail-on-skip")


def _configured(name: str) -> bool:
    return bool(os.getenv(name, "").strip())


@pytest.fixture(scope="session")
def bailian_configuration() -> BailianEndpoints:
    """Require the complete, workspace-scoped Bailian configuration.

    The fixture deliberately returns endpoint metadata only. The API key stays
    in the process environment and can therefore never appear in a pytest
    parameter representation or assertion diff.
    """

    load_local_env()
    required = ("DASHSCOPE_API_KEY", "BAILIAN_REGION", "BAILIAN_WORKSPACE_ID")
    missing = [name for name in required if not _configured(name)]
    if missing:
        pytest.skip("live Bailian test requires: " + ", ".join(missing))
    endpoints = resolve_bailian_endpoints(require=True)
    assert endpoints is not None
    return endpoints


@pytest.fixture()
def bailian_client(bailian_configuration: BailianEndpoints) -> Iterator[BailianClient]:
    del bailian_configuration
    client = BailianClient(
        timeout_seconds=90.0,
        retry_policy=RetryPolicy(
            max_retries=1,
            initial_seconds=0.25,
            max_seconds=0.25,
            jitter_ratio=0.0,
        ),
    )
    try:
        yield client
    finally:
        client.close()


@pytest.fixture(scope="session")
def ragflow_base_url() -> str:
    load_local_env()
    # An IPv4 loopback avoids slow IPv6 fallback on some Docker Desktop hosts.
    configured = os.getenv("RAGFLOW_BASE_URL", "").strip()
    return (configured or "http://127.0.0.1:9380").replace(
        "://localhost", "://127.0.0.1", 1
    )


@pytest.fixture()
def ragflow_client(ragflow_base_url: str) -> Iterator[RAGFlowClient]:
    client = RAGFlowClient(
        base_url=ragflow_base_url,
        timeout_seconds=45.0,
        retry_policy=RetryPolicy(max_retries=0),
    )
    try:
        yield client
    finally:
        client.close()


@pytest.fixture(scope="session")
def ragflow_import_state() -> dict[str, Any]:
    """Load a completed importer journal without deriving private API state."""

    load_local_env()
    if not _configured("RAGFLOW_API_KEY"):
        pytest.skip("knowledge retrieval requires RAGFLOW_API_KEY")
    configured_path = os.getenv("RAGFLOW_IMPORT_STATE_PATH", "").strip()
    state_path = (
        Path(configured_path).expanduser()
        if configured_path
        else PROJECT_ROOT / "data/state/import_state.json"
    )
    if not state_path.is_absolute():
        state_path = PROJECT_ROOT / state_path
    if not state_path.is_file():
        pytest.skip(f"knowledge retrieval requires importer state at {state_path}")

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        pytest.fail(f"RAGFlow importer state is unreadable: {type(exc).__name__}")
    if not isinstance(state, dict):
        pytest.fail("RAGFlow importer state must be a JSON object")
    dataset_id = state.get("dataset_id")
    documents = state.get("documents")
    if not isinstance(dataset_id, str) or not dataset_id:
        pytest.fail("RAGFlow importer state has no dataset_id")
    if not isinstance(documents, dict):
        pytest.fail("RAGFlow importer state has no documents mapping")
    completed = [
        value
        for value in documents.values()
        if isinstance(value, dict) and str(value.get("status", "")).upper() == "DONE"
    ]
    expected = int(load_yaml("configs/benchmark.yaml")["dataset"]["expected_documents"])
    if len(documents) != expected or len(completed) != expected:
        pytest.skip(
            "knowledge retrieval requires a complete import: "
            f"expected {expected} DONE documents, found {len(completed)}/{len(documents)}"
        )
    return state


@pytest.fixture(scope="session")
def multihop_adapter() -> MultiHopAdapter:
    lock = load_yaml("upstreams.lock.yaml")
    dataset = lock.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(dataset.get("revision"), str):
        pytest.fail("upstreams.lock.yaml has no pinned MultiHop-RAG dataset revision")
    data_dir = PROJECT_ROOT / "data/raw/multihop" / dataset["revision"]
    qa_path = data_dir / "MultiHopRAG.json"
    corpus_path = data_dir / "corpus.json"
    missing = [path.name for path in (qa_path, corpus_path) if not path.is_file()]
    if missing:
        pytest.skip("pinned MultiHop-RAG data is missing: " + ", ".join(missing))
    return MultiHopAdapter(qa_path, corpus_path)


@pytest.fixture(scope="session")
def ragchecker_python(bailian_configuration: BailianEndpoints) -> Path:
    del bailian_configuration
    configured = resolve_eval_python() or ""
    if not configured:
        pytest.skip("RAGChecker smoke requires RAGCHECKER_PYTHON")
    executable = Path(configured).expanduser()
    if not executable.is_absolute():
        executable = PROJECT_ROOT / executable
    if not executable.is_file():
        pytest.skip("RAGCHECKER_PYTHON does not point to an existing interpreter")

    probe = (
        "import importlib.metadata as m,json,spacy.util;"
        "print(json.dumps({'ragchecker':m.version('ragchecker'),"
        "'refchecker':m.version('refchecker'),"
        "'spacy_model':spacy.util.is_package('en_core_web_sm')}))"
    )
    try:
        completed = subprocess.run(
            [str(executable), "-c", probe],
            cwd=PROJECT_ROOT,
            env=os.environ.copy(),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"RAGChecker environment probe failed: {type(exc).__name__}")
    if completed.returncode != 0:
        pytest.skip("RAGChecker eval environment is not importable")
    try:
        versions = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        pytest.skip("RAGChecker eval environment returned no version metadata")
    if versions.get("ragchecker") != "0.1.9" or versions.get("refchecker") != "0.2.17":
        pytest.skip("RAGChecker eval environment does not contain the pinned package versions")
    if versions.get("spacy_model") is not True:
        pytest.skip("RAGChecker eval environment requires the en_core_web_sm model")
    return executable.resolve()
