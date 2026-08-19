"""Durable, experiment-controlled benchmark execution."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from rag_benchmark.adapters.bailian import BailianClient
from rag_benchmark.adapters.base import ChatClient
from rag_benchmark.adapters.multihop import MultiHopAdapter
from rag_benchmark.adapters.ollama import OllamaGeneratorClient
from rag_benchmark.adapters.ragflow import RAGFlowClient
from rag_benchmark.benchmark.experiments import (
    ExperimentConfig,
    build_messages,
    load_benchmark_config,
    load_experiment,
)
from rag_benchmark.io import (
    append_jsonl,
    atomic_write_json,
    latest_jsonl_by_key,
    read_json,
    utc_now_iso,
)
from rag_benchmark.models import (
    BenchmarkResult,
    BenchmarkSample,
    RetrievedContext,
)
from rag_benchmark.settings import PROJECT_ROOT, load_yaml

_SECRET_TOKEN = re.compile(r"(?i)\b(?:sk|ak)-[A-Za-z0-9_-]{8,}\b")
_RETRIEVAL_METRIC_DEPTH = 10


def _safe_error(exc: Exception) -> dict[str, str]:
    """Return a bounded error record with configured credentials removed."""

    message = str(exc)
    for name in ("DASHSCOPE_API_KEY", "RAGFLOW_API_KEY", "OPENAI_API_KEY"):
        secret = os.getenv(name, "")
        if secret:
            message = message.replace(secret, "[REDACTED]")
    message = _SECRET_TOKEN.sub("[REDACTED]", message)
    return {"type": type(exc).__name__, "message": message[:2000]}


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _integration_commit() -> str | None:
    """Return the integration commit used by this runner without reading upstream code."""

    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def _integration_dirty() -> bool | None:
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return bool(completed.stdout) if completed.returncode == 0 else None


def integration_tree_sha256() -> str:
    """Fingerprint executable integration code, including uncommitted edits."""

    digest = hashlib.sha256()
    roots = [PROJECT_ROOT / "src", PROJECT_ROOT / "configs"]
    files = [
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".py", ".yaml", ".yml"}
    ]
    files.extend(
        path
        for path in (
            PROJECT_ROOT / "pyproject.toml",
            PROJECT_ROOT / "upstreams.lock.yaml",
            PROJECT_ROOT / "uv.lock",
        )
        if path.is_file()
    )
    for path in sorted(files):
        relative = path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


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
        bailian: ChatClient,
        experiment: ExperimentConfig,
        output_path: str | Path,
        ragflow: RAGFlowClient | None = None,
        dataset_id: str | None = None,
        benchmark_config: dict[str, Any] | None = None,
        models_config: dict[str, Any] | None = None,
        dataset_provenance: dict[str, Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.bailian = bailian
        self.experiment = experiment
        self.output_path = Path(output_path)
        self.ragflow = ragflow
        self.dataset_id = dataset_id
        self.benchmark_config = benchmark_config or load_benchmark_config()
        self.models_config = models_config or load_yaml("configs/models.yaml")
        self.dataset_provenance = dataset_provenance or {}
        self._validate_runtime()

    def _validate_runtime(self) -> None:
        retrieval = self.experiment.retrieval
        generator = self.models_config.get("bailian", {}).get("generator", {})
        configured_limits = [
            name for name in ("max_tokens", "max_completion_tokens") if generator.get(name) is not None
        ]
        if len(configured_limits) != 1:
            raise ValueError("Generator config must set exactly one of max_tokens or max_completion_tokens")
        if retrieval.enabled and (self.ragflow is None or not self.dataset_id):
            raise RuntimeError("Retrieval experiments require RAGFlow and an imported dataset ID")
        if retrieval.enabled and retrieval.page_size < _RETRIEVAL_METRIC_DEPTH:
            raise ValueError(
                "Retrieval experiments must request at least 10 final candidates for @10 metrics"
            )
        if retrieval.rerank_mode == "ragflow_native" and not retrieval.rerank_id:
            raise RuntimeError("RAGFLOW_RERANK_ID is required for the native reranker experiment")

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

    def _retrieve(
        self,
        sample: BenchmarkSample,
        *,
        progress: dict[str, Any] | None = None,
    ) -> tuple[list[RetrievedContext], dict[str, Any]]:
        retrieval = self.experiment.retrieval
        telemetry: dict[str, Any]
        if not retrieval.enabled:
            contexts = _oracle_contexts(sample) if self.experiment.use_gold_evidence else []
            telemetry = {
                "retrieval_latency_ms": None,
                "rerank_latency_ms": None,
                "retrieval_request_id": None,
                "rerank_request_id": None,
            }
            if progress is not None:
                progress.update({"contexts": list(contexts), "telemetry": dict(telemetry)})
            return contexts, telemetry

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
        api_returned_candidates = len(contexts)
        rerank_latency: float | None = None
        rerank_request_id: str | None = None

        telemetry = {
            "retrieval_latency_ms": response.latency_ms,
            "rerank_latency_ms": None,
            "retrieval_request_id": response.request_id,
            "rerank_request_id": None,
            "retrieval_total_candidates": response.total,
            "retrieval_api_page_size": page_size,
            "retrieval_api_returned_candidates": api_returned_candidates,
            "retrieval_evaluation_depth": _RETRIEVAL_METRIC_DEPTH,
            "retrieval_returned_candidates": min(_RETRIEVAL_METRIC_DEPTH, api_returned_candidates),
            "retrieval_candidate_stage": "retrieval",
            "native_rerank_included_in_retrieval_latency": (retrieval.rerank_mode == "ragflow_native"),
        }
        if progress is not None:
            progress.update(
                {
                    "contexts": list(contexts[:_RETRIEVAL_METRIC_DEPTH]),
                    "telemetry": dict(telemetry),
                }
            )

        if adapter_rerank and contexts:
            reranker = self.models_config["bailian"]["reranker"]
            reranked = self.bailian.rerank(
                sample.query,
                [context.text for context in contexts],
                model=str(reranker["model"]),
                top_n=_RETRIEVAL_METRIC_DEPTH,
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
            expected = min(_RETRIEVAL_METRIC_DEPTH, api_returned_candidates)
            if len(contexts) < expected:
                raise RuntimeError(
                    "Bailian reranker returned fewer candidates than its requested top_n: "
                    f"expected {expected}, got {len(contexts)}"
                )
            rerank_latency = reranked.latency_ms
            rerank_request_id = reranked.request_id

        contexts = contexts[:_RETRIEVAL_METRIC_DEPTH]
        telemetry.update(
            {
                # Native RAGFlow does not expose model-only rerank latency.
                "rerank_latency_ms": rerank_latency,
                "rerank_request_id": rerank_request_id,
                "retrieval_returned_candidates": len(contexts),
                "retrieval_candidate_shortfall": max(0, _RETRIEVAL_METRIC_DEPTH - len(contexts)),
                "retrieval_candidates_complete_for_api_return": (
                    len(contexts) == min(_RETRIEVAL_METRIC_DEPTH, api_returned_candidates)
                ),
                "retrieval_candidate_stage": ("reranked" if adapter_rerank else "retrieval"),
            }
        )
        if progress is not None:
            progress.update({"contexts": list(contexts), "telemetry": dict(telemetry)})
        return contexts, telemetry

    def _run_sample(self, sample: BenchmarkSample) -> BenchmarkResult:
        started_at = utc_now_iso()
        started = time.perf_counter()
        retrieval_latency: float | None = None
        rerank_latency: float | None = None
        request_ids: dict[str, str | None] = {}
        selected_contexts: list[RetrievedContext] = []
        retrieval_candidates: list[RetrievedContext] = []
        retrieval_progress: dict[str, Any] = {"contexts": [], "telemetry": {}}
        metadata: dict[str, Any] = {
            "question_type": sample.metadata.get("question_type"),
            "prompt_version": self.benchmark_config["generator"]["prompt_version"],
        }

        def capture_telemetry(telemetry: dict[str, Any]) -> None:
            nonlocal retrieval_latency, rerank_latency
            retrieval_latency = telemetry.get("retrieval_latency_ms")
            rerank_latency = telemetry.get("rerank_latency_ms")
            request_ids["retrieval"] = telemetry.get("retrieval_request_id")
            request_ids["rerank"] = telemetry.get("rerank_request_id")
            metadata.update(
                {
                    key: value
                    for key, value in telemetry.items()
                    if key
                    not in {
                        "retrieval_latency_ms",
                        "rerank_latency_ms",
                        "retrieval_request_id",
                        "rerank_request_id",
                    }
                }
            )

        try:
            contexts, telemetry = self._retrieve(sample, progress=retrieval_progress)
            retrieval_candidates = list(contexts)
            capture_telemetry(telemetry)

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
                    int(generator["max_tokens"]) if generator.get("max_tokens") is not None else None
                ),
                enable_thinking=bool(generator["enable_thinking"]),
            )
            request_ids["generation"] = completion.request_id
            return BenchmarkResult(
                id=sample.id,
                query=sample.query,
                gt_answer=sample.ground_truth_answer,
                gold_evidence=[asdict(item) for item in sample.gold_evidence],
                retrieved_context=[asdict(item) for item in selected_contexts],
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
                retrieval_candidates=[asdict(item) for item in retrieval_candidates],
                status="ok",
                source_index=sample.source_index,
                question_type=str(sample.metadata.get("question_type") or ""),
                started_at=started_at,
                completed_at=utc_now_iso(),
                request_ids=request_ids,
                metadata=metadata,
            )
        except Exception as exc:
            if not retrieval_candidates:
                partial_contexts = retrieval_progress.get("contexts")
                if isinstance(partial_contexts, list):
                    retrieval_candidates = [
                        item for item in partial_contexts if isinstance(item, RetrievedContext)
                    ]
            partial_telemetry = retrieval_progress.get("telemetry")
            if isinstance(partial_telemetry, dict):
                capture_telemetry(partial_telemetry)
            return BenchmarkResult(
                id=sample.id,
                query=sample.query,
                gt_answer=sample.ground_truth_answer,
                gold_evidence=[asdict(item) for item in sample.gold_evidence],
                retrieved_context=[asdict(item) for item in selected_contexts],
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
                retrieval_candidates=[asdict(item) for item in retrieval_candidates],
                status="error",
                error=_safe_error(exc),
                source_index=sample.source_index,
                question_type=str(sample.metadata.get("question_type") or ""),
                started_at=started_at,
                completed_at=utc_now_iso(),
                request_ids=request_ids,
                metadata=metadata,
            )

    def _run_contract(
        self,
        samples: list[BenchmarkSample],
        *,
        selected_seed: int,
        limit: int | None,
        start_index: int,
    ) -> dict[str, Any]:
        sample_content = [
            {
                "id": sample.id,
                "source_index": sample.source_index,
                "query": sample.query,
                "ground_truth_answer": sample.ground_truth_answer,
                "question_type": sample.metadata.get("question_type"),
                "gold_evidence": [asdict(item) for item in sample.gold_evidence],
            }
            for sample in samples
        ]
        bailian_config = self.models_config.get("bailian", {})
        return {
            "schema_version": 1,
            "selection": {
                "seed": selected_seed,
                "limit": limit,
                "start_index": start_index,
                "sample_ids": [sample.id for sample in samples],
                "sample_content_sha256": _canonical_sha256(sample_content),
            },
            "experiment": asdict(self.experiment),
            "benchmark": {
                "generator": self.benchmark_config.get("generator"),
                "context": self.benchmark_config.get("context"),
            },
            "models": {
                "generator": bailian_config.get("generator"),
                "embedding_model": self.embedding_model,
                "reranker": (bailian_config.get("reranker") if self.rerank_model is not None else None),
            },
            "runtime": {
                "dataset_id": self.dataset_id,
                "dataset_provenance": self.dataset_provenance,
                "bailian_region": bailian_config.get("region"),
                "integration_commit": _integration_commit(),
                "integration_dirty": _integration_dirty(),
                "integration_tree_sha256": integration_tree_sha256(),
            },
        }

    def _prepare_manifest(self, contract: dict[str, Any], *, resume: bool) -> dict[str, Any]:
        manifest_path = self.output_path.with_suffix(".manifest.json")
        fingerprint = _canonical_sha256(contract)

        def resume_fingerprint(value: dict[str, Any]) -> str:
            # Integration provenance (commit/dirty/tree sha) is excluded so a
            # resume survives code changes that do not affect generation. The
            # generation-relevant contract (question set, experiment, models,
            # prompt, context, dataset, region) must still match exactly.
            runtime = {
                key: item
                for key, item in (value.get("runtime") or {}).items()
                if key
                not in ("integration_commit", "integration_dirty", "integration_tree_sha256")
            }
            return _canonical_sha256({**value, "runtime": runtime})

        if resume and (self.output_path.exists() or manifest_path.exists()):
            if not manifest_path.is_file():
                raise RuntimeError(f"Cannot safely resume {self.output_path}: run manifest is missing")
            existing = read_json(manifest_path)
            if not isinstance(existing, dict):
                raise RuntimeError(f"Cannot safely resume {self.output_path}: invalid manifest")
            existing_contract = existing.get("contract")
            if not isinstance(existing_contract, dict):
                raise RuntimeError(f"Cannot safely resume {self.output_path}: manifest has no contract")
            if resume_fingerprint(existing_contract) != resume_fingerprint(contract):
                raise RuntimeError(
                    "Cannot resume benchmark with a different question set, experiment, "
                    "model, prompt, context, dataset, or region; choose a new output path"
                )
        manifest = {
            "schema_version": 2,
            "artifact_type": "benchmark_run_manifest",
            "run_fingerprint_sha256": fingerprint,
            "status": "running",
            "contract": contract,
            "summary": None,
        }
        # Persist the scientific contract before the first external request so
        # a crash can never leave resumable rows without their provenance.
        atomic_write_json(manifest_path, manifest)
        return manifest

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
        selected_seed = int(seed if seed is not None else self.benchmark_config["dataset"]["seed"])
        samples = self.dataset.select_samples(
            limit,
            seed=selected_seed,
            start_index=start_index,
        )
        contract = self._run_contract(
            samples,
            selected_seed=selected_seed,
            limit=limit,
            start_index=start_index,
        )
        manifest = self._prepare_manifest(contract, resume=resume)
        existing = latest_jsonl_by_key(self.output_path) if resume else {}
        started_at = utc_now_iso()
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
            completed_at=utc_now_iso(),
        )
        manifest["status"] = "completed" if failed == 0 else "completed_with_failures"
        manifest["summary"] = asdict(summary)
        atomic_write_json(self.output_path.with_suffix(".manifest.json"), manifest)
        return summary


def default_dataset_paths() -> tuple[Path, Path]:
    lock = load_yaml("upstreams.lock.yaml")
    revision = str(lock["dataset"]["revision"])
    directory = PROJECT_ROOT / "data" / "raw" / "multihop" / revision
    return directory / "MultiHopRAG.json", directory / "corpus.json"


def dataset_provenance_from_state(
    path: str | Path = PROJECT_ROOT / "data/state/import_state.json",
) -> dict[str, Any]:
    state_path = Path(path)
    if not state_path.is_file():
        raise RuntimeError(f"Import state not found at {state_path}; run make import first")
    value = read_json(state_path)
    dataset_id = value.get("dataset_id") if isinstance(value, dict) else None
    if not dataset_id:
        raise RuntimeError(f"Import state at {state_path} has no dataset_id")
    if not isinstance(value, dict):
        raise RuntimeError(f"Import state at {state_path} is not an object")
    documents = value.get("documents")
    if not isinstance(documents, dict):
        raise RuntimeError(f"Import state at {state_path} has no documents mapping")
    document_contract = {
        str(document_id): {
            "ragflow_document_id": record.get("ragflow_document_id"),
            "content_sha256": record.get("content_sha256"),
            "status": record.get("status"),
            "chunk_count": record.get("chunk_count"),
            "token_count": record.get("token_count"),
        }
        for document_id, record in sorted(documents.items())
        if isinstance(record, dict)
    }
    expected_documents = int(load_yaml("configs/benchmark.yaml")["dataset"]["expected_documents"])
    done = sum(item.get("status") == "DONE" for item in document_contract.values())
    if len(document_contract) != expected_documents or done != expected_documents:
        raise RuntimeError(
            f"Import state is incomplete: expected {expected_documents} DONE documents, "
            f"found {done}/{len(document_contract)}"
        )
    return {
        "dataset_id": str(dataset_id),
        "dataset_name": value.get("dataset_name"),
        "embedding_model": value.get("embedding_model"),
        "corpus_revision": value.get("corpus_revision"),
        "corpus_files": value.get("corpus_files"),
        "parser_config": value.get("parser_config"),
        "documents_sha256": _canonical_sha256(document_contract),
        "document_count": len(document_contract),
        "done_document_count": done,
    }


def dataset_id_from_state(path: str | Path = PROJECT_ROOT / "data/state/import_state.json") -> str:
    return str(dataset_provenance_from_state(path)["dataset_id"])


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
    if experiment.retrieval.rerank_mode == "ragflow_native" and not experiment.retrieval.rerank_id:
        raise RuntimeError("RAGFLOW_RERANK_ID is required for the native reranker experiment")
    dataset = MultiHopAdapter(qa_path or default_qa, corpus_path or default_corpus)
    models = load_yaml("configs/models.yaml")
    ragflow: RAGFlowClient | None = None
    dataset_id: str | None = None
    dataset_provenance: dict[str, Any] = {}
    if experiment.retrieval.enabled:
        if not os.getenv("RAGFLOW_API_KEY", "").strip():
            raise RuntimeError("RAGFLOW_API_KEY is required for retrieval experiments")
        dataset_provenance = dataset_provenance_from_state(state_path)
        dataset_id = str(dataset_provenance["dataset_id"])
        ragflow = RAGFlowClient(base_url=str(models["ragflow"]["base_url"]))
    generator_provider = str(models.get("generator_provider") or "bailian").strip().lower()
    if generator_provider not in {"bailian", "ollama"}:
        raise ValueError(
            f"Unsupported generator_provider {generator_provider!r}; expected 'bailian' or 'ollama'"
        )
    if generator_provider == "ollama" and experiment.retrieval.rerank_mode == "bailian_adapter":
        raise RuntimeError(
            "generator_provider=ollama cannot serve the bailian_adapter rerank "
            "experiment; use ragflow_native reranking instead"
        )
    bailian: ChatClient | None = None
    try:
        if generator_provider == "ollama":
            bailian = OllamaGeneratorClient(
                base_url=str(models["local"]["ollama_base_url"]),
            )
        else:
            bailian = BailianClient()
        return BenchmarkRunner(
            dataset=dataset,
            bailian=bailian,
            ragflow=ragflow,
            dataset_id=dataset_id,
            experiment=experiment,
            output_path=output_path,
            models_config=models,
            dataset_provenance=dataset_provenance,
        )
    except BaseException:
        if bailian is not None:
            bailian.close()
        if ragflow is not None:
            ragflow.close()
        raise


__all__ = [
    "BenchmarkRunner",
    "RunSummary",
    "create_runner",
    "dataset_id_from_state",
    "dataset_provenance_from_state",
    "default_dataset_paths",
    "integration_tree_sha256",
]
