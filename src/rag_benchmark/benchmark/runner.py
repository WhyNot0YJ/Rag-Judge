"""Durable, experiment-controlled benchmark execution."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_benchmark.adapters.bailian import BailianClient
from rag_benchmark.adapters.multihop import MultiHopAdapter
from rag_benchmark.adapters.ragflow import RAGFlowClient
from rag_benchmark.benchmark.experiments import (
    ExperimentConfig,
    build_messages,
    load_benchmark_config,
    load_experiment,
)
from rag_benchmark.io import append_jsonl, atomic_write_json, latest_jsonl_by_key
from rag_benchmark.models import (
    BenchmarkResult,
    BenchmarkSample,
    RetrievedContext,
    context_to_dict,
    evidence_to_dict,
)
from rag_benchmark.settings import PROJECT_ROOT, load_yaml

_SECRET_TOKEN = re.compile(r"(?i)\b(?:sk|ak)-[A-Za-z0-9_-]{8,}\b")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_error(exc: Exception) -> dict[str, str]:
    """Return a bounded error record with configured credentials removed."""

    message = str(exc)
    for name in ("DASHSCOPE_API_KEY", "RAGFLOW_API_KEY", "OPENAI_API_KEY"):
        secret = os.getenv(name, "")
        if secret:
            message = message.replace(secret, "[REDACTED]")
    message = _SECRET_TOKEN.sub("[REDACTED]", message)
    return {"type": type(exc).__name__, "message": message[:2000]}


def _selected_contexts(
    contexts: Iterable[RetrievedContext], selected_texts: list[str]
) -> list[RetrievedContext]:
    source = [context for context in contexts if context.text.strip()]
    return [replace(source[index], text=text) for index, text in enumerate(selected_texts)]


def _oracle_contexts(sample: BenchmarkSample) -> list[RetrievedContext]:
    return [
        RetrievedContext(
            rank=rank,
            text=evidence.fact,
            document_id=evidence.document_id,
            document_name=evidence.title,
            canonical_document_id=evidence.document_id,
            metadata={"source": "gold_evidence", "url": evidence.url},
        )
        for rank, evidence in enumerate(sample.gold_evidence, start=1)
    ]


@dataclass(frozen=True)
class RunSummary:
    experiment: str
    output_path: str
    selected_samples: int
    attempted_samples: int
    successful_samples: int
    failed_samples: int
    resumed_samples: int
    started_at: str
    completed_at: str


class BenchmarkRunner:
    """Run one controlled experiment and fsync every sample as JSONL."""

    def __init__(
        self,
        *,
        dataset: MultiHopAdapter,
        bailian: BailianClient,
        experiment: ExperimentConfig,
        output_path: str | Path,
        ragflow: RAGFlowClient | None = None,
        dataset_id: str | None = None,
        benchmark_config: dict[str, Any] | None = None,
        models_config: dict[str, Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.bailian = bailian
        self.experiment = experiment
        self.output_path = Path(output_path)
        self.ragflow = ragflow
        self.dataset_id = dataset_id
        self.benchmark_config = benchmark_config or load_benchmark_config()
        self.models_config = models_config or load_yaml("configs/models.yaml")
        self._validate_runtime()

    def _validate_runtime(self) -> None:
        retrieval = self.experiment.retrieval
        generator = self.models_config.get("bailian", {}).get("generator", {})
        configured_limits = [
            name
            for name in ("max_tokens", "max_completion_tokens")
            if generator.get(name) is not None
        ]
        if len(configured_limits) != 1:
            raise ValueError(
                "Generator config must set exactly one of max_tokens or max_completion_tokens"
            )
        if retrieval.enabled and (self.ragflow is None or not self.dataset_id):
            raise RuntimeError("Retrieval experiments require RAGFlow and an imported dataset ID")
        if retrieval.rerank_mode == "ragflow_native" and not retrieval.rerank_id:
            raise RuntimeError(
                "RAGFLOW_RERANK_ID is required for the native reranker experiment"
            )

    @property
    def generator_model(self) -> str:
        return str(self.models_config["bailian"]["generator"]["model"])

    @property
    def embedding_model(self) -> str:
        return str(self.models_config["ragflow"]["embedding_model"])

    @property
    def rerank_model(self) -> str | None:
        if self.experiment.retrieval.rerank_mode == "none":
            return None
        return str(self.models_config["bailian"]["reranker"]["model"])

    def _retrieve(self, sample: BenchmarkSample) -> tuple[list[RetrievedContext], dict[str, Any]]:
        retrieval = self.experiment.retrieval
        if not retrieval.enabled:
            contexts = _oracle_contexts(sample) if self.experiment.use_gold_evidence else []
            return contexts, {
                "retrieval_latency_ms": None,
                "rerank_latency_ms": None,
                "retrieval_request_id": None,
                "rerank_request_id": None,
            }

        assert self.ragflow is not None and self.dataset_id is not None
        adapter_rerank = retrieval.rerank_mode == "bailian_adapter"
        page_size = (
            retrieval.candidate_page_size
            if adapter_rerank and retrieval.candidate_page_size is not None
            else retrieval.page_size
        )
        response = self.ragflow.retrieve(
            sample.query,
            [self.dataset_id],
            page_size=page_size,
            similarity_threshold=retrieval.similarity_threshold,
            vector_similarity_weight=retrieval.vector_similarity_weight,
            top_k=retrieval.top_k,
            rerank_id=retrieval.rerank_id if retrieval.rerank_mode == "ragflow_native" else None,
            keyword=retrieval.keyword,
        )
        contexts = list(response.contexts)
        rerank_latency: float | None = None
        rerank_request_id: str | None = None

        if adapter_rerank and contexts:
            reranker = self.models_config["bailian"]["reranker"]
            reranked = self.bailian.rerank(
                sample.query,
                [context.text for context in contexts],
                model=str(reranker["model"]),
                top_n=retrieval.page_size,
                instruct=str(reranker.get("instruct") or "") or None,
            )
            contexts = [
                replace(
                    contexts[item.index],
                    rank=rank,
                    rerank_score=item.relevance_score,
                )
                for rank, item in enumerate(reranked.results, start=1)
            ]
            rerank_latency = reranked.latency_ms
            rerank_request_id = reranked.request_id

        return contexts, {
            "retrieval_latency_ms": response.latency_ms,
            # Native RAGFlow does not expose model-only rerank latency.
            "rerank_latency_ms": rerank_latency,
            "retrieval_request_id": response.request_id,
            "rerank_request_id": rerank_request_id,
            "retrieval_total_candidates": response.total,
            "native_rerank_included_in_retrieval_latency": (
                retrieval.rerank_mode == "ragflow_native"
            ),
        }

    def _run_sample(self, sample: BenchmarkSample) -> BenchmarkResult:
        started_at = _utc_now()
        started = time.perf_counter()
        retrieval_latency: float | None = None
        rerank_latency: float | None = None
        request_ids: dict[str, str | None] = {}
        selected_contexts: list[RetrievedContext] = []
        metadata: dict[str, Any] = {
            "question_type": sample.metadata.get("question_type"),
            "prompt_version": self.benchmark_config["generator"]["prompt_version"],
        }
        try:
            contexts, telemetry = self._retrieve(sample)
            retrieval_latency = telemetry.pop("retrieval_latency_ms")
            rerank_latency = telemetry.pop("rerank_latency_ms")
            request_ids["retrieval"] = telemetry.pop("retrieval_request_id")
            request_ids["rerank"] = telemetry.pop("rerank_request_id")
            metadata.update(telemetry)

            messages, selected_texts = build_messages(
                sample,
                contexts,
                benchmark_config=self.benchmark_config,
            )
            selected_contexts = _selected_contexts(contexts, selected_texts)
            generator = self.models_config["bailian"]["generator"]
            completion = self.bailian.chat(
                messages,
                model=str(generator["model"]),
                temperature=float(generator["temperature"]),
                max_completion_tokens=(
                    int(generator["max_completion_tokens"])
                    if generator.get("max_completion_tokens") is not None
                    else None
                ),
                max_tokens=(
                    int(generator["max_tokens"])
                    if generator.get("max_tokens") is not None
                    else None
                ),
                enable_thinking=bool(generator["enable_thinking"]),
            )
            request_ids["generation"] = completion.request_id
            return BenchmarkResult(
                id=sample.id,
                query=sample.query,
                gt_answer=sample.ground_truth_answer,
                gold_evidence=[evidence_to_dict(item) for item in sample.gold_evidence],
                retrieved_context=[context_to_dict(item) for item in selected_contexts],
                response=completion.content,
                experiment=self.experiment.id,
                retrieval_latency_ms=retrieval_latency,
                rerank_latency_ms=rerank_latency,
                generation_latency_ms=completion.latency_ms,
                total_latency_ms=(time.perf_counter() - started) * 1000,
                input_tokens=completion.usage.prompt_tokens,
                output_tokens=completion.usage.completion_tokens,
                generator_model=completion.model,
                embedding_model=self.embedding_model,
                rerank_model=self.rerank_model,
                status="ok",
                source_index=sample.source_index,
                question_type=str(sample.metadata.get("question_type") or ""),
                started_at=started_at,
                completed_at=_utc_now(),
                request_ids=request_ids,
                metadata=metadata,
            )
        except Exception as exc:
            return BenchmarkResult(
                id=sample.id,
                query=sample.query,
                gt_answer=sample.ground_truth_answer,
                gold_evidence=[evidence_to_dict(item) for item in sample.gold_evidence],
                retrieved_context=[context_to_dict(item) for item in selected_contexts],
                response=None,
                experiment=self.experiment.id,
                retrieval_latency_ms=retrieval_latency,
                rerank_latency_ms=rerank_latency,
                generation_latency_ms=None,
                total_latency_ms=(time.perf_counter() - started) * 1000,
                input_tokens=None,
                output_tokens=None,
                generator_model=self.generator_model,
                embedding_model=self.embedding_model,
                rerank_model=self.rerank_model,
                status="error",
                error=_safe_error(exc),
                source_index=sample.source_index,
                question_type=str(sample.metadata.get("question_type") or ""),
                started_at=started_at,
                completed_at=_utc_now(),
                request_ids=request_ids,
                metadata=metadata,
            )

    def run(
        self,
        *,
        limit: int | None,
        start_index: int = 0,
        resume: bool = False,
        seed: int | None = None,
    ) -> RunSummary:
        if self.output_path.exists() and not resume:
            raise FileExistsError(
                f"{self.output_path} already exists; choose another output or pass --resume"
            )
        selected_seed = int(
            seed if seed is not None else self.benchmark_config["dataset"]["seed"]
        )
        samples = self.dataset.select_samples(
            limit,
            seed=selected_seed,
            start_index=start_index,
        )
        existing = latest_jsonl_by_key(self.output_path) if resume else {}
        started_at = _utc_now()
        attempted = successful = failed = resumed = 0

        for sample in samples:
            previous = existing.get(sample.id)
            if previous is not None and previous.get("status") == "ok":
                resumed += 1
                continue
            attempted += 1
            result = self._run_sample(sample)
            append_jsonl(self.output_path, result.to_dict())
            if result.status == "ok":
                successful += 1
            else:
                failed += 1

        summary = RunSummary(
            experiment=self.experiment.id,
            output_path=str(self.output_path.resolve()),
            selected_samples=len(samples),
            attempted_samples=attempted,
            successful_samples=successful,
            failed_samples=failed,
            resumed_samples=resumed,
            started_at=started_at,
            completed_at=_utc_now(),
        )
        manifest = {
            "schema_version": 1,
            "artifact_type": "benchmark_run_manifest",
            "summary": asdict(summary),
            "selection": {
                "seed": selected_seed,
                "limit": limit,
                "start_index": start_index,
                "sample_ids": [sample.id for sample in samples],
            },
            "experiment": asdict(self.experiment),
            "generator": self.models_config["bailian"]["generator"],
            "embedding_model": self.embedding_model,
            "rerank_model": self.rerank_model,
        }
        atomic_write_json(self.output_path.with_suffix(".manifest.json"), manifest)
        return summary


def default_dataset_paths() -> tuple[Path, Path]:
    lock = load_yaml("upstreams.lock.yaml")
    revision = str(lock["dataset"]["revision"])
    directory = PROJECT_ROOT / "data" / "raw" / "multihop" / revision
    return directory / "MultiHopRAG.json", directory / "corpus.json"


def dataset_id_from_state(path: str | Path = PROJECT_ROOT / "data/state/import_state.json") -> str:
    state_path = Path(path)
    if not state_path.is_file():
        raise RuntimeError(f"Import state not found at {state_path}; run make import first")
    import json

    with state_path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    dataset_id = value.get("dataset_id") if isinstance(value, dict) else None
    if not dataset_id:
        raise RuntimeError(f"Import state at {state_path} has no dataset_id")
    return str(dataset_id)


def create_runner(
    experiment_name: str,
    *,
    output_path: str | Path,
    qa_path: str | Path | None = None,
    corpus_path: str | Path | None = None,
    state_path: str | Path = PROJECT_ROOT / "data/state/import_state.json",
) -> BenchmarkRunner:
    default_qa, default_corpus = default_dataset_paths()
    experiment = load_experiment(experiment_name)
    if (
        experiment.retrieval.rerank_mode == "ragflow_native"
        and not experiment.retrieval.rerank_id
    ):
        raise RuntimeError("RAGFLOW_RERANK_ID is required for the native reranker experiment")
    dataset = MultiHopAdapter(qa_path or default_qa, corpus_path or default_corpus)
    models = load_yaml("configs/models.yaml")
    ragflow: RAGFlowClient | None = None
    dataset_id: str | None = None
    if experiment.retrieval.enabled:
        if not os.getenv("RAGFLOW_API_KEY", "").strip():
            raise RuntimeError("RAGFLOW_API_KEY is required for retrieval experiments")
        ragflow = RAGFlowClient(base_url=str(models["ragflow"]["base_url"]))
        dataset_id = dataset_id_from_state(state_path)
    return BenchmarkRunner(
        dataset=dataset,
        bailian=BailianClient(),
        ragflow=ragflow,
        dataset_id=dataset_id,
        experiment=experiment,
        output_path=output_path,
        models_config=models,
    )


__all__ = [
    "BenchmarkRunner",
    "RunSummary",
    "create_runner",
    "dataset_id_from_state",
    "default_dataset_paths",
]
