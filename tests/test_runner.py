from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from rag_benchmark.adapters.bailian import BailianUsage, ChatResponse
from rag_benchmark.benchmark.experiments import load_experiment
from rag_benchmark.benchmark.runner import BenchmarkRunner, dataset_provenance_from_state
from rag_benchmark.governance import require_full_benchmark_approval
from rag_benchmark.io import latest_jsonl_by_key
from rag_benchmark.models import BenchmarkSample, RetrievedContext


class FakeDataset:
    def __init__(self, samples: list[BenchmarkSample]) -> None:
        self.samples = samples

    def select_samples(
        self,
        limit: int | None,
        *,
        seed: int,
        start_index: int = 0,
    ) -> list[BenchmarkSample]:
        del seed
        stop = None if limit is None else start_index + limit
        return self.samples[start_index:stop]


class FakeBailian:
    def __init__(self, *, failures: int = 0) -> None:
        self.calls = 0
        self.failures = failures
        self.messages: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> ChatResponse:
        self.messages.append(messages)
        del kwargs
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("transient generation failure")
        return ChatResponse(
            content="answer",
            usage=BailianUsage(prompt_tokens=12, completion_tokens=3, total_tokens=15),
            request_id=f"request-{self.calls}",
            model="qwen3-8b",
            finish_reason="stop",
            latency_ms=10.0,
        )


class InterruptingBailian(FakeBailian):
    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> ChatResponse:
        del messages, kwargs
        raise KeyboardInterrupt


class FakeRAGFlow:
    def retrieve(self, query: str, dataset_ids: list[str], **kwargs: Any) -> Any:
        del query, dataset_ids
        assert kwargs["page_size"] == 10
        contexts = [
            RetrievedContext(
                rank=rank,
                text=f"candidate {rank}",
                chunk_id=f"chunk-{rank}",
                document_id=f"document-{rank}",
            )
            for rank in range(1, 11)
        ]
        return SimpleNamespace(
            contexts=contexts,
            latency_ms=7.0,
            request_id="retrieval-request",
            total=10,
        )


def _sample(index: int) -> BenchmarkSample:
    return BenchmarkSample(
        id=f"query-{index}",
        source_index=index,
        query=f"question {index}",
        ground_truth_answer="answer",
        gold_evidence=(),
        metadata={"question_type": "null_query"},
    )


def _runner(tmp_path: Path, client: FakeBailian) -> BenchmarkRunner:
    return BenchmarkRunner(
        dataset=cast(Any, FakeDataset([_sample(0), _sample(1)])),
        bailian=cast(Any, client),
        experiment=load_experiment("e0_closed"),
        output_path=tmp_path / "run.jsonl",
        benchmark_config={
            "dataset": {"seed": 7},
            "generator": {"prompt_version": "test", "system_prompt": "fixed"},
            "context": {"max_chunks": 8, "max_characters": 1000},
        },
        models_config={
            "bailian": {
                "generator": {
                    "model": "qwen3-8b",
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "enable_thinking": False,
                },
                "reranker": {"model": "qwen3-rerank"},
            },
            "ragflow": {"embedding_model": "embedding@test"},
        },
    )


def _retrieval_runner(tmp_path: Path, client: FakeBailian) -> BenchmarkRunner:
    return BenchmarkRunner(
        dataset=cast(Any, FakeDataset([_sample(0)])),
        bailian=cast(Any, client),
        experiment=load_experiment("e1_vector"),
        output_path=tmp_path / "retrieval.jsonl",
        ragflow=cast(Any, FakeRAGFlow()),
        dataset_id="dataset-id",
        benchmark_config={
            "dataset": {"seed": 7},
            "generator": {"prompt_version": "test", "system_prompt": "fixed"},
            "context": {"max_chunks": 8, "max_characters": 1000},
        },
        models_config={
            "bailian": {
                "generator": {
                    "model": "qwen3-8b",
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "enable_thinking": False,
                },
                "reranker": {"model": "qwen3-rerank"},
            },
            "ragflow": {"embedding_model": "embedding@test"},
        },
    )


def test_runner_fsyncs_each_sample_and_skips_successes_on_resume(tmp_path: Path) -> None:
    client = FakeBailian()
    runner = _runner(tmp_path, client)
    first = runner.run(limit=2)
    assert first.successful_samples == 2
    assert client.calls == 2

    second = runner.run(limit=2, resume=True)
    assert second.resumed_samples == 2
    assert second.attempted_samples == 0
    assert client.calls == 2
    assert set(latest_jsonl_by_key(tmp_path / "run.jsonl")) == {"query-0", "query-1"}


def test_runner_records_failure_without_fake_answer_then_retries_on_resume(tmp_path: Path) -> None:
    client = FakeBailian(failures=1)
    runner = _runner(tmp_path, client)
    first = runner.run(limit=1)
    assert first.failed_samples == 1
    failed = latest_jsonl_by_key(tmp_path / "run.jsonl")["query-0"]
    assert failed["status"] == "error"
    assert failed["response"] is None

    second = runner.run(limit=1, resume=True)
    assert second.successful_samples == 1
    latest = latest_jsonl_by_key(tmp_path / "run.jsonl")["query-0"]
    assert latest["status"] == "ok"
    assert latest["response"] == "answer"


def test_runner_persists_top_ten_candidates_but_sends_only_eight_contexts(
    tmp_path: Path,
) -> None:
    client = FakeBailian()
    runner = _retrieval_runner(tmp_path, client)

    summary = runner.run(limit=1)

    assert summary.successful_samples == 1
    record = latest_jsonl_by_key(tmp_path / "retrieval.jsonl")["query-0"]
    assert [item["rank"] for item in record["retrieval_candidates"]] == list(range(1, 11))
    assert [item["rank"] for item in record["retrieved_context"]] == list(range(1, 9))
    assert record["metadata"]["retrieval_api_returned_candidates"] == 10
    assert record["metadata"]["retrieval_evaluation_depth"] == 10
    prompt = client.messages[0][1]["content"]
    assert "[Context 8]" in prompt
    assert "[Context 9]" not in prompt

    manifest = __import__("json").loads((tmp_path / "retrieval.manifest.json").read_text(encoding="utf-8"))
    assert manifest["contract"]["experiment"]["retrieval"]["page_size"] == 10


def test_runner_error_row_preserves_candidates_obtained_before_generation_failure(
    tmp_path: Path,
) -> None:
    runner = _retrieval_runner(tmp_path, FakeBailian(failures=1))

    summary = runner.run(limit=1)

    assert summary.failed_samples == 1
    record = latest_jsonl_by_key(tmp_path / "retrieval.jsonl")["query-0"]
    assert record["status"] == "error"
    assert len(record["retrieval_candidates"]) == 10
    assert len(record["retrieved_context"]) == 8


def test_runner_refuses_to_resume_rows_created_with_different_configuration(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path, FakeBailian())
    runner.run(limit=1)
    runner.models_config["bailian"]["generator"]["model"] = "different-model"

    with pytest.raises(RuntimeError, match="Cannot resume benchmark with a different"):
        runner.run(limit=1, resume=True)


def test_runner_refuses_resume_when_existing_rows_have_no_manifest(tmp_path: Path) -> None:
    runner = _runner(tmp_path, FakeBailian())
    runner.run(limit=1)
    (tmp_path / "run.manifest.json").unlink()

    with pytest.raises(RuntimeError, match="run manifest is missing"):
        runner.run(limit=1, resume=True)


def test_runner_persists_contract_before_first_external_request(tmp_path: Path) -> None:
    runner = _runner(tmp_path, cast(Any, InterruptingBailian()))

    with pytest.raises(KeyboardInterrupt):
        runner.run(limit=1)

    manifest = __import__("json").loads((tmp_path / "run.manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "running"
    assert manifest["run_fingerprint_sha256"]
    assert manifest["contract"]["selection"]["sample_ids"] == ["query-0"]


def test_dataset_provenance_requires_the_complete_parsed_corpus(tmp_path: Path) -> None:
    state = {
        "dataset_id": "dataset",
        "documents": {
            f"doc-{index}": {
                "ragflow_document_id": f"rf-{index}",
                "content_sha256": f"sha-{index}",
                "status": "DONE",
                "chunk_count": 1,
                "token_count": 2,
            }
            for index in range(609)
        },
        "corpus_revision": "revision",
        "parser_config": {"chunk_token_num": 256},
    }
    path = tmp_path / "state.json"
    path.write_text(__import__("json").dumps(state), encoding="utf-8")

    provenance = dataset_provenance_from_state(path)
    assert provenance["document_count"] == 609
    assert provenance["done_document_count"] == 609
    assert len(provenance["documents_sha256"]) == 64

    state["documents"]["doc-0"]["status"] = "FAIL"
    path.write_text(__import__("json").dumps(state), encoding="utf-8")
    with pytest.raises(RuntimeError, match="expected 609 DONE"):
        dataset_provenance_from_state(path)


def test_full_benchmark_requires_all_three_approval_signals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FULL_BENCHMARK_APPROVED", raising=False)
    monkeypatch.delenv("FULL_BENCHMARK_BUDGET_CNY", raising=False)
    with pytest.raises(RuntimeError, match="--require-full-approval"):
        require_full_benchmark_approval(cli_approved=False)
    with pytest.raises(RuntimeError, match="FULL_BENCHMARK_APPROVED"):
        require_full_benchmark_approval(cli_approved=True)

    monkeypatch.setenv("FULL_BENCHMARK_APPROVED", "true")
    monkeypatch.setenv("FULL_BENCHMARK_BUDGET_CNY", "250")
    assert require_full_benchmark_approval(cli_approved=True) == 250.0


_FIXTURES = Path(__file__).parent / "fixtures"


def test_create_runner_builds_ollama_generator_when_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_benchmark.adapters.ollama import OllamaGeneratorClient
    from rag_benchmark.benchmark.runner import create_runner

    monkeypatch.setenv("GENERATOR_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")

    runner = create_runner(
        "e0_closed",
        output_path=tmp_path / "run.jsonl",
        qa_path=_FIXTURES / "multihop_sample.json",
        corpus_path=_FIXTURES / "corpus_sample.json",
    )
    try:
        assert isinstance(runner.bailian, OllamaGeneratorClient)
        assert runner.generator_model  # provider switch must not break the label
    finally:
        runner.bailian.close()


def test_create_runner_rejects_unknown_generator_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_benchmark.benchmark.runner import create_runner

    monkeypatch.setenv("GENERATOR_PROVIDER", "vllm")

    with pytest.raises(ValueError, match="Unsupported generator_provider"):
        create_runner(
            "e0_closed",
            output_path=tmp_path / "run.jsonl",
            qa_path=_FIXTURES / "multihop_sample.json",
            corpus_path=_FIXTURES / "corpus_sample.json",
        )
