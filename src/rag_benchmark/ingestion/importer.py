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
from pathlib import Path
from typing import Any

from rag_benchmark.adapters.ragflow import (
    DocumentPollingTimeout,
    DocumentStatus,
    RAGFlowAPIError,
    RAGFlowClient,
    is_ambiguous_mutation_error,
)
from rag_benchmark.io import atomic_write_json, read_json, utc_now_iso
from rag_benchmark.models import CorpusDocument
from rag_benchmark.settings import PROJECT_ROOT, load_yaml

_SECRET_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_UPLOAD_FORMAT_VERSION = "multihop-readable-text-v1"
_CHUNK_METHOD = "naive"
_PARSER_CONFIG: dict[str, Any] = {"chunk_token_num": 256, "delimiter": "\n"}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _render_document(document: CorpusDocument) -> str:
    """Render searchable provenance headers followed by the unmodified body."""

    headers = [
        f"Title: {document.title}",
        f"Source: {document.source}",
        f"Published: {document.published_at}",
        f"Category: {document.category}",
        f"Author: {document.author or ''}",
        f"URL: {document.url}",
    ]
    return "\n".join([*headers, "", document.body])


def _mapping_mismatch(
    actual: Mapping[str, Any], expected: Mapping[str, Any], *, prefix: str
) -> str | None:
    for key, expected_value in expected.items():
        path = f"{prefix}.{key}"
        if key not in actual:
            return f"{path} is missing"
        actual_value = actual[key]
        if isinstance(expected_value, Mapping):
            if not isinstance(actual_value, Mapping):
                return f"{path} is not an object"
            mismatch = _mapping_mismatch(actual_value, expected_value, prefix=path)
            if mismatch:
                return mismatch
        elif actual_value != expected_value:
            return f"{path} is {actual_value!r}, expected {expected_value!r}"
    return None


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
        state["updated_at"] = utc_now_iso()
        atomic_write_json(self.state_path, state)

    def _save_failures(self, failures: Mapping[str, dict[str, Any]]) -> None:
        atomic_write_json(
            self.failure_report_path,
            {
                "schema_version": 1,
                "generated_at": utc_now_iso(),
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
            "timestamp": utc_now_iso(),
        }
        self._save_failures(failures)

    @staticmethod
    def _metadata(
        document: CorpusDocument,
        *,
        content_sha256: str,
        body_sha256: str,
        corpus_revision: str,
    ) -> dict[str, Any]:
        return {
            "canonical_document_id": document.id,
            "source_index": document.source_index,
            "title": document.title,
            "author": document.author or "",
            "source": document.source,
            "published_at": document.published_at,
            "category": document.category,
            "url": document.url,
            "content_sha256": content_sha256,
            "body_sha256": body_sha256,
            "corpus_revision": corpus_revision,
            "upload_format_version": _UPLOAD_FORMAT_VERSION,
        }

    @staticmethod
    def _dataset_description(dataset_lock: Mapping[str, Any]) -> str:
        corpus_spec = dataset_lock["files"]["corpus.json"]
        return (
            "ragflow-multihop-benchmark "
            f"revision={dataset_lock['revision']} "
            f"corpus_sha256={corpus_spec['sha256']} "
            f"upload_format={_UPLOAD_FORMAT_VERSION}"
        )

    @staticmethod
    def _remote_name(remote: Mapping[str, Any]) -> str:
        return str(remote.get("name") or remote.get("location") or "")

    @classmethod
    def _index_remote_documents(
        cls,
        remote_documents: Sequence[Mapping[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        remote_by_name: dict[str, dict[str, Any]] = {}
        for item in remote_documents:
            name = cls._remote_name(item)
            if not name:
                raise RuntimeError("RAGFlow returned a document without name/location")
            if name in remote_by_name:
                raise RuntimeError(
                    f"RAGFlow dataset contains duplicate document name {name!r}"
                )
            remote_by_name[name] = dict(item)
        return remote_by_name

    @staticmethod
    def _validate_remote_document(
        remote: Mapping[str, Any],
        document: CorpusDocument,
        *,
        rendered_content: str,
        expected_metadata: Mapping[str, Any],
        require_metadata: bool,
    ) -> None:
        name = str(remote.get("name") or remote.get("location") or "")
        if name != document.upload_filename:
            raise RuntimeError(
                f"RAGFlow document name is {name!r}, expected {document.upload_filename!r}"
            )
        expected_size = len(rendered_content.encode("utf-8"))
        try:
            actual_size = int(remote["size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"RAGFlow document {name!r} does not expose a valid size"
            ) from exc
        if actual_size != expected_size:
            raise RuntimeError(
                f"RAGFlow document {name!r} size is {actual_size}, expected {expected_size}; "
                "content provenance cannot be established"
            )
        if remote.get("chunk_method") != _CHUNK_METHOD:
            raise RuntimeError(
                f"RAGFlow document {name!r} chunk_method is "
                f"{remote.get('chunk_method')!r}, expected {_CHUNK_METHOD!r}"
            )
        parser_config = remote.get("parser_config")
        if not isinstance(parser_config, Mapping):
            raise RuntimeError(
                f"RAGFlow document {name!r} does not expose parser_config"
            )
        parser_mismatch = _mapping_mismatch(
            parser_config,
            _PARSER_CONFIG,
            prefix="parser_config",
        )
        if parser_mismatch:
            raise RuntimeError(f"RAGFlow document {name!r}: {parser_mismatch}")
        metadata = remote.get("meta_fields")
        if require_metadata or (isinstance(metadata, Mapping) and bool(metadata)):
            if not isinstance(metadata, Mapping):
                raise RuntimeError(
                    f"RAGFlow document {name!r} does not expose meta_fields provenance"
                )
            metadata_mismatch = _mapping_mismatch(
                metadata,
                expected_metadata,
                prefix="meta_fields",
            )
            if metadata_mismatch:
                raise RuntimeError(
                    f"RAGFlow document {name!r} provenance mismatch: {metadata_mismatch}"
                )

    def _reconcile_uploaded_document(
        self,
        dataset_id: str,
        document: CorpusDocument,
        *,
        rendered_content: str,
        expected_metadata: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        for retry_number in range(1, 4):
            remote_by_name = self._index_remote_documents(
                self.client.list_all_documents(dataset_id)
            )
            remote = remote_by_name.get(document.upload_filename)
            if remote is not None:
                self._validate_remote_document(
                    remote,
                    document,
                    rendered_content=rendered_content,
                    expected_metadata=expected_metadata,
                    require_metadata=False,
                )
                return remote
            if retry_number < 3:
                self.client.sleep(float(retry_number))
        return None

    def _upload_with_reconciliation(
        self,
        dataset_id: str,
        document: CorpusDocument,
        *,
        rendered_content: str,
        expected_metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Upload once, reconciling ambiguous outcomes before one safe retry."""

        for upload_attempt in range(1, 3):
            try:
                remote = self.client.upload_document(
                    dataset_id,
                    filename=document.upload_filename,
                    content=rendered_content,
                )
                self._validate_remote_document(
                    remote,
                    document,
                    rendered_content=rendered_content,
                    expected_metadata=expected_metadata,
                    require_metadata=False,
                )
                return remote
            except Exception as exc:
                if not is_ambiguous_mutation_error(exc):
                    raise
                reconciled = self._reconcile_uploaded_document(
                    dataset_id,
                    document,
                    rendered_content=rendered_content,
                    expected_metadata=expected_metadata,
                )
                if reconciled is not None:
                    return reconciled
                if upload_attempt == 2:
                    raise RAGFlowAPIError(
                        f"Upload for {document.upload_filename!r} had an ambiguous "
                        "outcome and could not be reconciled after two bounded attempts"
                    ) from exc
        raise AssertionError("unreachable")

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
                "updated_at": utc_now_iso(),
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
            remaining = list(batch)
            accepted: set[str] = set()
            last_error: BaseException | None = None
            for submit_attempt in range(1, 3):
                try:
                    self.client.parse_documents(dataset_id, remaining)
                except Exception as exc:
                    last_error = exc
                    # A parse submission can succeed before its response is
                    # lost, or return "already processing" when resumed.  Read
                    # current public status before considering any replay.
                    try:
                        page = self.client.list_documents(
                            dataset_id,
                            page=1,
                            page_size=100,
                            document_ids=remaining,
                        )
                    except Exception:
                        break
                    returned: dict[str, str] = {
                        str(item.get("id") or ""): _normalise_run(
                            item.get("run"), item.get("progress")
                        )
                        for item in page.documents
                    }
                    still_unstarted: list[str] = []
                    for ragflow_id in remaining:
                        remote_status_name = returned.get(ragflow_id, "UNKNOWN")
                        if remote_status_name in {"RUNNING", "DONE", "FAIL", "CANCEL"}:
                            accepted.add(ragflow_id)
                        else:
                            still_unstarted.append(ragflow_id)
                    remaining = still_unstarted
                    if not remaining:
                        break
                    if not is_ambiguous_mutation_error(exc) or submit_attempt == 2:
                        break
                    # Only IDs explicitly observed as unstarted are safe to
                    # submit once more.  The mutation transport itself never
                    # retries.
                    continue
                else:
                    accepted.update(remaining)
                    remaining = []
                    break

            submitted += len(accepted)
            wait_ids.extend(sorted(accepted))
            for ragflow_id in accepted:
                document = by_ragflow_id[ragflow_id]
                state["documents"][document.id].update(
                    {"status": "RUNNING", "stage": "parse", "updated_at": utc_now_iso()}
                )
                self._save_state(state)
            for ragflow_id in remaining:
                document = by_ragflow_id[ragflow_id]
                state["documents"][document.id].update(
                    {"status": "FAILED", "stage": "parse_submit", "updated_at": utc_now_iso()}
                )
                self._record_failure(
                    failures,
                    document,
                    stage="parse_submit",
                    exc=last_error or RuntimeError("parse submission could not be reconciled"),
                )
            if remaining:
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
                    record.update({"status": "PENDING", "stage": "poll", "updated_at": utc_now_iso()})
                    self._record_failure(failures, document, stage="poll", exc=exc)
                self._save_state(state)
            except Exception as exc:
                statuses = {}
                for ragflow_id in batch:
                    document = by_ragflow_id[ragflow_id]
                    state["documents"][document.id].update(
                        {"status": "PENDING", "stage": "poll", "updated_at": utc_now_iso()}
                    )
                    self._record_failure(failures, document, stage="poll", exc=exc)
                self._save_state(state)
            for terminal_status in statuses.values():
                self._apply_terminal_status(
                    terminal_status, by_ragflow_id, state, failures
                )
        return submitted

    def run(self, documents: Iterable[CorpusDocument]) -> ImportSummary:
        started = time.perf_counter()
        corpus = list(documents)
        self._validate_documents(corpus)
        state = self._load_state()
        failures = self._load_failures()
        dataset_lock = load_yaml("upstreams.lock.yaml")["dataset"]
        corpus_revision = str(dataset_lock["revision"])
        dataset_description = self._dataset_description(dataset_lock)
        desired_state = {
            "dataset_name": self.dataset_name,
            "embedding_model": self.embedding_model,
            "parser_config": {
                "chunk_method": _CHUNK_METHOD,
                **_PARSER_CONFIG,
            },
            "corpus_revision": corpus_revision,
            "upload_format_version": _UPLOAD_FORMAT_VERSION,
        }
        if state["documents"]:
            mismatch = _mapping_mismatch(state, desired_state, prefix="state")
            if mismatch:
                raise RuntimeError(
                    f"Import journal provenance mismatch: {mismatch}; "
                    "use a new versioned dataset and state file"
                )
        dataset, created = self.client.get_or_create_dataset(
            self.dataset_name,
            embedding_model=self.embedding_model,
            description=dataset_description,
            chunk_method=_CHUNK_METHOD,
            parser_config=_PARSER_CONFIG,
        )
        dataset_id = str(dataset["id"])
        previous_dataset_id = state.get("dataset_id")
        if previous_dataset_id and previous_dataset_id != dataset_id:
            raise RuntimeError(
                f"Import journal targets dataset {previous_dataset_id!r}, not {dataset_id!r}; "
                "refusing to relabel remote provenance"
            )
        state.update(
            {
                "schema_version": 1,
                "dataset_id": dataset_id,
                **desired_state,
                "corpus_files": {
                    filename: {"size": spec["size"], "sha256": spec["sha256"]}
                    for filename, spec in dataset_lock["files"].items()
                },
            }
        )
        self._save_state(state)

        remote_documents = self.client.list_all_documents(dataset_id)
        remote_by_name = self._index_remote_documents(remote_documents)
        expected_names = {document.upload_filename for document in corpus}
        unexpected_names = sorted(set(remote_by_name) - expected_names)
        if unexpected_names:
            preview = ", ".join(repr(name) for name in unexpected_names[:5])
            raise RuntimeError(
                f"RAGFlow dataset contains {len(unexpected_names)} unexpected documents "
                f"({preview}); use a clean versioned dataset"
            )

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
            rendered_content = _render_document(document)
            content_hash = _sha256(rendered_content)
            body_hash = _sha256(document.body)
            expected_metadata = self._metadata(
                document,
                content_sha256=content_hash,
                body_sha256=body_hash,
                corpus_revision=corpus_revision,
            )
            previous_hash = record.get("content_sha256")
            if previous_hash and previous_hash != content_hash:
                exc = RuntimeError(
                    "Pinned corpus content changed for an existing import state; use a new dataset version"
                )
                record.update({"status": "FAILED", "stage": "reconcile", "updated_at": utc_now_iso()})
                self._record_failure(failures, document, stage="reconcile", exc=exc)
                self._save_state(state)
                continue

            remote = remote_by_name.get(document.upload_filename)
            operation_stage = "upload"
            try:
                newly_uploaded = remote is None
                if remote is None:
                    remote = self._upload_with_reconciliation(
                        dataset_id,
                        document,
                        rendered_content=rendered_content,
                        expected_metadata=expected_metadata,
                    )
                    remote_by_name[document.upload_filename] = remote
                    uploaded += 1
                else:
                    reused += 1
                ragflow_id = str(remote["id"])
                journal_allows_metadata_repair = bool(
                    not record.get("metadata_synced")
                    and record.get("ragflow_document_id") == ragflow_id
                    and record.get("content_sha256") == content_hash
                    and record.get("body_sha256") == body_hash
                )
                self._validate_remote_document(
                    remote,
                    document,
                    rendered_content=rendered_content,
                    expected_metadata=expected_metadata,
                    require_metadata=not (
                        newly_uploaded or journal_allows_metadata_repair
                    ),
                )
                by_ragflow_id[ragflow_id] = document
                remote_metadata = remote.get("meta_fields")
                metadata_already_synced = bool(
                    isinstance(remote_metadata, Mapping)
                    and _mapping_mismatch(
                        remote_metadata,
                        expected_metadata,
                        prefix="meta_fields",
                    )
                    is None
                )
                record.update(
                    {
                        "document_id": document.id,
                        "upload_filename": document.upload_filename,
                        "ragflow_document_id": ragflow_id,
                        "content_sha256": content_hash,
                        "body_sha256": body_hash,
                        "upload_size_bytes": len(rendered_content.encode("utf-8")),
                        "upload_format_version": _UPLOAD_FORMAT_VERSION,
                        "attempts": int(record.get("attempts", 0)) + 1,
                        "status": _normalise_run(remote.get("run"), remote.get("progress")),
                        "stage": "metadata",
                        "updated_at": utc_now_iso(),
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
                        metadata=expected_metadata,
                    )
                record["metadata_synced"] = True
                record["updated_at"] = utc_now_iso()
                failures.pop(document.id, None)
                self._save_state(state)
                self._save_failures(failures)
            except Exception as exc:
                record.update(
                    {"status": "FAILED", "stage": operation_stage, "updated_at": utc_now_iso()}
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
                        "updated_at": utc_now_iso(),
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

        # Re-read authoritative public fields after every mutation.  A clean
        # import is only possible when the remote corpus is exactly the pinned
        # corpus: no auto-renamed extras, no missing files, and complete
        # content/configuration metadata provenance for every document.
        final_remote_by_name = self._index_remote_documents(
            self.client.list_all_documents(dataset_id)
        )
        final_unexpected = sorted(set(final_remote_by_name) - expected_names)
        if final_unexpected:
            preview = ", ".join(repr(name) for name in final_unexpected[:5])
            raise RuntimeError(
                f"RAGFlow dataset contains unexpected documents after import ({preview}); "
                "use a clean versioned dataset"
            )
        for document in corpus:
            remote = final_remote_by_name.get(document.upload_filename)
            rendered_content = _render_document(document)
            expected_metadata = self._metadata(
                document,
                content_sha256=_sha256(rendered_content),
                body_sha256=_sha256(document.body),
                corpus_revision=corpus_revision,
            )
            if remote is None:
                record = state["documents"][document.id]
                record.update(
                    {"status": "FAILED", "stage": "reconcile", "updated_at": utc_now_iso()}
                )
                if document.id not in failures:
                    self._record_failure(
                        failures,
                        document,
                        stage="reconcile",
                        exc="Expected document is missing from RAGFlow after import",
                    )
                continue
            try:
                self._validate_remote_document(
                    remote,
                    document,
                    rendered_content=rendered_content,
                    expected_metadata=expected_metadata,
                    require_metadata=True,
                )
            except Exception as exc:
                record = state["documents"][document.id]
                record.update(
                    {"status": "FAILED", "stage": "reconcile", "updated_at": utc_now_iso()}
                )
                if document.id not in failures:
                    self._record_failure(
                        failures,
                        document,
                        stage="reconcile",
                        exc=exc,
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
