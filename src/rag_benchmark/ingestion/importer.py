"""Idempotently import the pinned MultiHop-RAG corpus through RAGFlow's API."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_benchmark.adapters.ragflow import (
    DocumentPollingTimeout,
    DocumentStatus,
    RAGFlowClient,
)
from rag_benchmark.io import atomic_write_json, read_json
from rag_benchmark.models import CorpusDocument
from rag_benchmark.settings import PROJECT_ROOT, load_yaml

_SECRET_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalise_run(value: Any, progress: Any = None) -> str:
    lookup = {
        0: "UNSTART",
        1: "RUNNING",
        2: "CANCEL",
        3: "DONE",
        4: "FAIL",
        "0": "UNSTART",
        "1": "RUNNING",
        "2": "CANCEL",
        "3": "DONE",
        "4": "FAIL",
    }
    result = lookup.get(value, str(value or "UNKNOWN").upper())
    try:
        if result not in {"DONE", "FAIL", "CANCEL"} and float(progress) >= 1.0:
            return "DONE"
    except (TypeError, ValueError):
        pass
    return result


def _safe_error(exc: BaseException) -> str:
    """Remove known credentials before an exception reaches disk."""

    message = str(exc)
    for name in ("DASHSCOPE_API_KEY", "RAGFLOW_API_KEY"):
        value = os.getenv(name, "")
        if value:
            message = message.replace(value, "[REDACTED]")
    return _SECRET_PATTERN.sub("sk-[REDACTED]", message)[:2000]


def _safe_text(value: str) -> str:
    return _safe_error(RuntimeError(value))


def _batches(values: Sequence[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield list(values[start : start + size])


@dataclass(frozen=True)
class ImportSummary:
    dataset_id: str
    dataset_name: str
    dataset_created: bool
    total_documents: int
    uploaded_documents: int
    reused_documents: int
    parsed_documents: int
    done_documents: int
    failed_documents: int
    pending_documents: int
    duration_ms: float
    state_path: str
    failure_report_path: str


class CorpusImporter:
    """A restart-safe corpus importer with an on-disk reconciliation journal."""

    def __init__(
        self,
        client: RAGFlowClient,
        *,
        dataset_name: str,
        embedding_model: str,
        state_path: str | Path = PROJECT_ROOT / "data/state/import_state.json",
        failure_report_path: str | Path = PROJECT_ROOT
        / "reports/generated/import_failures.json",
        parse_batch_size: int = 20,
        polling_timeout_seconds: float = 1800.0,
        polling_interval_seconds: float = 2.0,
    ) -> None:
        if not dataset_name:
            raise ValueError("dataset_name must not be empty")
        if not embedding_model:
            raise ValueError("embedding_model must not be empty")
        if parse_batch_size <= 0:
            raise ValueError("parse_batch_size must be greater than zero")
        if polling_timeout_seconds <= 0 or polling_interval_seconds <= 0:
            raise ValueError("polling timeout and interval must be greater than zero")
        self.client = client
        self.dataset_name = dataset_name
        self.embedding_model = embedding_model
        self.state_path = Path(state_path)
        self.failure_report_path = Path(failure_report_path)
        self.parse_batch_size = parse_batch_size
        self.polling_timeout_seconds = polling_timeout_seconds
        self.polling_interval_seconds = polling_interval_seconds

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"schema_version": 1, "documents": {}}
        value = read_json(self.state_path)
        if not isinstance(value, dict) or not isinstance(value.get("documents"), dict):
            raise ValueError(f"Invalid import state file: {self.state_path}")
        if value.get("schema_version") != 1:
            raise ValueError(f"Unsupported import state schema in {self.state_path}")
        return value

    def _load_failures(self) -> dict[str, dict[str, Any]]:
        if not self.failure_report_path.exists():
            return {}
        value = read_json(self.failure_report_path)
        if not isinstance(value, dict) or not isinstance(value.get("failures"), list):
            return {}
        return {
            str(item["document_id"]): item
            for item in value["failures"]
            if isinstance(item, dict) and item.get("document_id")
        }

    def _save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = _now()
        atomic_write_json(self.state_path, state)

    def _save_failures(self, failures: Mapping[str, dict[str, Any]]) -> None:
        atomic_write_json(
            self.failure_report_path,
            {
                "schema_version": 1,
                "generated_at": _now(),
                "dataset_name": self.dataset_name,
                "failure_count": len(failures),
                "failures": [failures[key] for key in sorted(failures)],
            },
        )

    def _record_failure(
        self,
        failures: dict[str, dict[str, Any]],
        document: CorpusDocument,
        *,
        stage: str,
        exc: BaseException | str,
    ) -> None:
        failures[document.id] = {
            "document_id": document.id,
            "upload_filename": document.upload_filename,
            "stage": stage,
            "error_type": type(exc).__name__ if isinstance(exc, BaseException) else "Error",
            "message": _safe_error(exc) if isinstance(exc, BaseException) else _safe_text(str(exc)),
            "timestamp": _now(),
        }
        self._save_failures(failures)

    @staticmethod
    def _metadata(document: CorpusDocument) -> dict[str, Any]:
        return {
            "canonical_document_id": document.id,
            "source_index": document.source_index,
            "title": document.title,
            "author": document.author or "",
            "source": document.source,
            "published_at": document.published_at,
            "category": document.category,
            "url": document.url,
        }

    @staticmethod
    def _validate_documents(documents: Sequence[CorpusDocument]) -> None:
        ids: set[str] = set()
        names: set[str] = set()
        for document in documents:
            if not document.id or document.id in ids:
                raise ValueError(f"Duplicate or empty corpus document id: {document.id!r}")
            invalid_filename = (
                not document.upload_filename
                or Path(document.upload_filename).name != document.upload_filename
            )
            if invalid_filename:
                raise ValueError(f"Unsafe upload filename: {document.upload_filename!r}")
            if document.upload_filename in names:
                raise ValueError(f"Duplicate upload filename: {document.upload_filename!r}")
            if not document.body:
                raise ValueError(f"Corpus document {document.id!r} has an empty body")
            ids.add(document.id)
            names.add(document.upload_filename)

    def _apply_terminal_status(
        self,
        status: DocumentStatus,
        by_ragflow_id: Mapping[str, CorpusDocument],
        state: dict[str, Any],
        failures: dict[str, dict[str, Any]],
    ) -> None:
        document = by_ragflow_id[status.document_id]
        record = state["documents"][document.id]
        record.update(
            {
                "status": status.status,
                "chunk_count": status.chunk_count,
                "token_count": status.token_count,
                "progress": status.progress,
                "stage": "complete" if status.successful else "parse",
                "updated_at": _now(),
            }
        )
        if status.successful:
            failures.pop(document.id, None)
        else:
            self._record_failure(
                failures,
                document,
                stage="parse",
                exc=f"RAGFlow parsing ended in {status.status}: {status.progress_message}",
            )
        self._save_state(state)

    def _parse_and_wait(
        self,
        dataset_id: str,
        to_parse: Sequence[str],
        to_wait: Sequence[str],
        by_ragflow_id: Mapping[str, CorpusDocument],
        state: dict[str, Any],
        failures: dict[str, dict[str, Any]],
    ) -> int:
        submitted = 0
        wait_ids = list(dict.fromkeys(to_wait))
        for batch in _batches(list(dict.fromkeys(to_parse)), self.parse_batch_size):
            try:
                self.client.parse_documents(dataset_id, batch)
            except Exception as exc:
                for ragflow_id in batch:
                    document = by_ragflow_id[ragflow_id]
                    state["documents"][document.id].update(
                        {"status": "FAILED", "stage": "parse_submit", "updated_at": _now()}
                    )
                    self._record_failure(
                        failures, document, stage="parse_submit", exc=exc
                    )
                self._save_state(state)
                continue
            submitted += len(batch)
            wait_ids.extend(batch)
            for ragflow_id in batch:
                document = by_ragflow_id[ragflow_id]
                state["documents"][document.id].update(
                    {"status": "RUNNING", "stage": "parse", "updated_at": _now()}
                )
                self._save_state(state)

        for batch in _batches(list(dict.fromkeys(wait_ids)), self.parse_batch_size):
            try:
                statuses = self.client.wait_for_documents(
                    dataset_id,
                    batch,
                    timeout_seconds=self.polling_timeout_seconds,
                    poll_interval_seconds=self.polling_interval_seconds,
                )
            except DocumentPollingTimeout as exc:
                statuses = exc.terminal_statuses
                for ragflow_id in exc.pending_document_ids:
                    document = by_ragflow_id[ragflow_id]
                    record = state["documents"][document.id]
                    record.update({"status": "PENDING", "stage": "poll", "updated_at": _now()})
                    self._record_failure(failures, document, stage="poll", exc=exc)
                self._save_state(state)
            except Exception as exc:
                statuses = {}
                for ragflow_id in batch:
                    document = by_ragflow_id[ragflow_id]
                    state["documents"][document.id].update(
                        {"status": "PENDING", "stage": "poll", "updated_at": _now()}
                    )
                    self._record_failure(failures, document, stage="poll", exc=exc)
                self._save_state(state)
            for status in statuses.values():
                self._apply_terminal_status(status, by_ragflow_id, state, failures)
        return submitted

    def run(self, documents: Iterable[CorpusDocument]) -> ImportSummary:
        started = time.perf_counter()
        corpus = list(documents)
        self._validate_documents(corpus)
        state = self._load_state()
        failures = self._load_failures()
        dataset, created = self.client.get_or_create_dataset(
            self.dataset_name,
            embedding_model=self.embedding_model,
            description="Pinned MultiHop-RAG corpus for reproducible retrieval evaluation",
            chunk_method="naive",
            parser_config={"chunk_token_num": 256, "delimiter": "\n"},
        )
        dataset_id = str(dataset["id"])
        dataset_lock = load_yaml("upstreams.lock.yaml")["dataset"]
        state.update(
            {
                "schema_version": 1,
                "dataset_name": self.dataset_name,
                "dataset_id": dataset_id,
                "embedding_model": self.embedding_model,
                "parser_config": {
                    "chunk_method": "naive",
                    "chunk_token_num": 256,
                    "delimiter": "\n",
                },
                "corpus_revision": dataset_lock["revision"],
                "corpus_files": {
                    filename: {"size": spec["size"], "sha256": spec["sha256"]}
                    for filename, spec in dataset_lock["files"].items()
                },
            }
        )
        self._save_state(state)

        remote_documents = self.client.list_all_documents(dataset_id)
        remote_by_name: dict[str, dict[str, Any]] = {}
        for remote_document in remote_documents:
            name = str(
                remote_document.get("name") or remote_document.get("location") or ""
            )
            if not name:
                continue
            if name in remote_by_name:
                raise RuntimeError(f"RAGFlow dataset contains duplicate document name {name!r}")
            remote_by_name[name] = remote_document

        uploaded = 0
        reused = 0
        to_parse: list[str] = []
        to_wait: list[str] = []
        by_ragflow_id: dict[str, CorpusDocument] = {}
        for document in corpus:
            record = state["documents"].get(document.id)
            if not isinstance(record, dict):
                record = {}
                state["documents"][document.id] = record
            content_hash = _sha256(document.body)
            previous_hash = record.get("content_sha256")
            if previous_hash and previous_hash != content_hash:
                exc = RuntimeError(
                    "Pinned corpus content changed for an existing import state; use a new dataset version"
                )
                record.update({"status": "FAILED", "stage": "reconcile", "updated_at": _now()})
                self._record_failure(failures, document, stage="reconcile", exc=exc)
                self._save_state(state)
                continue

            remote = remote_by_name.get(document.upload_filename)
            operation_stage = "upload"
            try:
                if remote is None:
                    remote = self.client.upload_document(
                        dataset_id,
                        filename=document.upload_filename,
                        content=document.body,
                    )
                    remote_by_name[document.upload_filename] = remote
                    uploaded += 1
                else:
                    reused += 1
                ragflow_id = str(remote["id"])
                by_ragflow_id[ragflow_id] = document
                metadata_already_synced = bool(
                    record.get("metadata_synced")
                    and record.get("ragflow_document_id") == ragflow_id
                    and record.get("content_sha256") == content_hash
                )
                record.update(
                    {
                        "document_id": document.id,
                        "upload_filename": document.upload_filename,
                        "ragflow_document_id": ragflow_id,
                        "content_sha256": content_hash,
                        "attempts": int(record.get("attempts", 0)) + 1,
                        "status": _normalise_run(remote.get("run"), remote.get("progress")),
                        "stage": "metadata",
                        "updated_at": _now(),
                    }
                )
                self._save_state(state)
                # Metadata provides a lossless evidence mapping.  The stable
                # filename remains a fallback for RAGFlow deployments that do
                # not return reference metadata.
                operation_stage = "metadata"
                if not metadata_already_synced:
                    self.client.update_document(
                        dataset_id,
                        ragflow_id,
                        metadata=self._metadata(document),
                    )
                record["metadata_synced"] = True
                record["updated_at"] = _now()
                failures.pop(document.id, None)
                self._save_state(state)
                self._save_failures(failures)
            except Exception as exc:
                record.update(
                    {"status": "FAILED", "stage": operation_stage, "updated_at": _now()}
                )
                self._record_failure(failures, document, stage=operation_stage, exc=exc)
                self._save_state(state)
                continue

            remote_status = _normalise_run(remote.get("run"), remote.get("progress"))
            if remote_status == "DONE":
                record.update(
                    {
                        "status": "DONE",
                        "chunk_count": remote.get("chunk_count"),
                        "token_count": remote.get("token_count"),
                        "stage": "complete",
                        "updated_at": _now(),
                    }
                )
                failures.pop(document.id, None)
                self._save_state(state)
            elif remote_status == "RUNNING":
                to_wait.append(ragflow_id)
            else:
                to_parse.append(ragflow_id)

        parsed = self._parse_and_wait(
            dataset_id,
            to_parse,
            to_wait,
            by_ragflow_id,
            state,
            failures,
        )
        self._save_failures(failures)

        corpus_ids = {document.id for document in corpus}
        records = [state["documents"].get(document_id, {}) for document_id in corpus_ids]
        done = sum(record.get("status") == "DONE" for record in records)
        failed = sum(record.get("status") in {"FAIL", "FAILED", "CANCEL"} for record in records)
        pending = len(corpus) - done - failed
        state["summary"] = {
            "total_documents": len(corpus),
            "done_documents": done,
            "failed_documents": failed,
            "pending_documents": pending,
        }
        self._save_state(state)
        return ImportSummary(
            dataset_id=dataset_id,
            dataset_name=self.dataset_name,
            dataset_created=created,
            total_documents=len(corpus),
            uploaded_documents=uploaded,
            reused_documents=reused,
            parsed_documents=parsed,
            done_documents=done,
            failed_documents=failed,
            pending_documents=pending,
            duration_ms=(time.perf_counter() - started) * 1000,
            state_path=str(self.state_path),
            failure_report_path=str(self.failure_report_path),
        )

    import_documents = run


# Descriptive alias retained for callers that use the upstream system name.
RAGFlowImporter = CorpusImporter


def _default_dataset_paths() -> tuple[Path, Path]:
    lock = load_yaml("upstreams.lock.yaml")
    revision = str(lock["dataset"]["revision"])
    directory = PROJECT_ROOT / "data/raw/multihop" / revision
    return directory / "MultiHopRAG.json", directory / "corpus.json"


def build_parser() -> argparse.ArgumentParser:
    qa_default, corpus_default = _default_dataset_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-path", type=Path, default=qa_default)
    parser.add_argument("--corpus-path", type=Path, default=corpus_default)
    parser.add_argument("--dataset-name")
    parser.add_argument("--embedding-model")
    parser.add_argument("--state-path", type=Path, default=PROJECT_ROOT / "data/state/import_state.json")
    parser.add_argument(
        "--failure-report",
        type=Path,
        default=PROJECT_ROOT / "reports/generated/import_failures.json",
    )
    parser.add_argument("--parse-batch-size", type=int, default=20)
    parser.add_argument("--poll-timeout", type=float, default=1800.0)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    models = load_yaml("configs/models.yaml")
    ragflow_config = models.get("ragflow", {})
    dataset_name = args.dataset_name or ragflow_config.get("dataset_name")
    embedding_model = args.embedding_model or ragflow_config.get("embedding_model")
    if not dataset_name or not embedding_model:
        raise RuntimeError("RAGFlow dataset name and embedding model are required")

    # Delayed import keeps the API adapter usable independently of the dataset
    # files and avoids importing upstream code.
    from rag_benchmark.adapters.multihop import MultiHopAdapter

    adapter = MultiHopAdapter(args.qa_path, args.corpus_path)
    with RAGFlowClient(base_url=ragflow_config.get("base_url")) as client:
        importer = CorpusImporter(
            client,
            dataset_name=str(dataset_name),
            embedding_model=str(embedding_model),
            state_path=args.state_path,
            failure_report_path=args.failure_report,
            parse_batch_size=args.parse_batch_size,
            polling_timeout_seconds=args.poll_timeout,
            polling_interval_seconds=args.poll_interval,
        )
        summary = importer.run(adapter.load_corpus())
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    return 0 if summary.failed_documents == 0 and summary.pending_documents == 0 else 1


if __name__ == "__main__":  # pragma: no cover - exercised through the console entrypoint
    raise SystemExit(main())
