"""RAGFlow v0.26 public REST API adapter.

No RAGFlow implementation module is imported here.  All ingestion and
retrieval operations go through the versioned public ``/api/v1`` surface.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from rag_benchmark.adapters.http import HTTPRequestError, SyncHTTPClient
from rag_benchmark.models import RetrievedContext
from rag_benchmark.retry import RetryPolicy
from rag_benchmark.settings import env_float, env_int, load_local_env, load_yaml


class RAGFlowAPIError(RuntimeError):
    def __init__(self, message: str, *, code: int | str | None = None, request_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.request_id = request_id


def is_ambiguous_mutation_error(exc: BaseException) -> bool:
    """Whether a failed mutation may already have reached RAGFlow.

    Connection failures, malformed success responses, and server-side 5xx
    responses are ambiguous.  Validation/authentication errors are not.
    Callers must reconcile through a public GET before deciding whether a
    mutation can safely be attempted again.
    """

    if isinstance(exc, HTTPRequestError):
        status = exc.status_code
        return (
            status is None
            or status >= 500
            or 200 <= status <= 299
            or status in {408, 425, 429}
        )
    if isinstance(exc, RAGFlowAPIError):
        code = exc.code
        if code is None:
            return False
        try:
            return int(code) >= 500
        except (TypeError, ValueError):
            return False
    return False


class DocumentPollingTimeout(TimeoutError):
    def __init__(
        self,
        pending_document_ids: Sequence[str],
        timeout_seconds: float,
        terminal_statuses: Mapping[str, DocumentStatus] | None = None,
    ):
        pending = tuple(pending_document_ids)
        super().__init__(
            f"Timed out after {timeout_seconds:g}s waiting for {len(pending)} RAGFlow documents"
        )
        self.pending_document_ids = pending
        self.timeout_seconds = timeout_seconds
        self.terminal_statuses = dict(terminal_statuses or {})


@dataclass(frozen=True)
class RAGFlowHealth:
    ok: bool
    details: dict[str, Any]
    latency_ms: float


@dataclass(frozen=True)
class DocumentPage:
    documents: tuple[dict[str, Any], ...]
    total: int
    page: int
    page_size: int


@dataclass(frozen=True)
class DocumentStatus:
    document_id: str
    status: str
    chunk_count: int | None
    token_count: int | None
    progress: float | None
    progress_message: Any = None

    @property
    def successful(self) -> bool:
        return self.status == "DONE"


@dataclass(frozen=True)
class RetrievalResponse:
    contexts: tuple[RetrievedContext, ...]
    total: int
    latency_ms: float
    request_id: str | None
    document_aggregations: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @property
    def chunks(self) -> tuple[RetrievedContext, ...]:
        return self.contexts


_STATUS_NAMES = {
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
_TERMINAL_STATUSES = {"DONE", "FAIL", "CANCEL"}


def _default_retry_policy() -> RetryPolicy:
    configured = load_yaml("configs/models.yaml").get("http", {})
    return RetryPolicy(
        max_retries=env_int("HTTP_MAX_RETRIES", int(configured.get("max_retries", 4))),
        initial_seconds=env_float(
            "HTTP_BACKOFF_INITIAL_SECONDS",
            float(configured.get("backoff_initial_seconds", 1.0)),
        ),
        max_seconds=env_float(
            "HTTP_BACKOFF_MAX_SECONDS",
            float(configured.get("backoff_max_seconds", 16.0)),
        ),
    )


def _api_root(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/api/v1"):
        return value
    if value.endswith("/api"):
        return value + "/v1"
    return value + "/api/v1"


def _request_id(payload: Mapping[str, Any], response: httpx.Response) -> str | None:
    value = payload.get("request_id") or response.headers.get("x-request-id")
    return str(value) if value not in (None, "") else None


def _number(value: Any, kind: type[int] | type[float]) -> int | float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def _normalise_status(value: Any, progress: Any = None) -> str:
    status = _STATUS_NAMES.get(value, str(value or "UNKNOWN").upper())
    if status not in _TERMINAL_STATUSES:
        numeric_progress = _number(progress, float)
        if numeric_progress is not None and numeric_progress >= 1.0:
            return "DONE"
    return status


def _configuration_mismatch(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    prefix: str,
) -> str | None:
    """Return the first missing/different configured field.

    RAGFlow expands parser configuration with server defaults, so an exact
    dictionary comparison would reject a correctly configured dataset.  Every
    value explicitly requested by this project must nevertheless be present
    and equal in the public API response.
    """

    for key, expected_value in expected.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in actual:
            return f"{path} is not exposed by the public API"
        actual_value = actual[key]
        if isinstance(expected_value, Mapping):
            if not isinstance(actual_value, Mapping):
                return f"{path} is not an object"
            mismatch = _configuration_mismatch(
                actual_value,
                expected_value,
                prefix=path,
            )
            if mismatch:
                return mismatch
        elif actual_value != expected_value:
            return f"{path} is {actual_value!r}, expected {expected_value!r}"
    return None


class RAGFlowClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        retry_policy: RetryPolicy | None = None,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        load_local_env()
        configured_base = base_url or os.getenv("RAGFLOW_BASE_URL") or "http://localhost:9380"
        root = _api_root(configured_base)
        api_key = os.getenv("RAGFLOW_API_KEY", "").strip()
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._has_api_key = bool(api_key)
        resolved_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else env_float(
                "HTTP_TIMEOUT_SECONDS",
                float(
                    load_yaml("configs/models.yaml")
                    .get("http", {})
                    .get("timeout_seconds", 60.0)
                ),
            )
        )
        self._http = SyncHTTPClient(
            base_url=root,
            headers=headers,
            timeout_seconds=resolved_timeout,
            retry_policy=retry_policy or _default_retry_policy(),
            client=http_client,
            sleep=sleep,
        )
        # Dataset creation, document upload, and parse submission are
        # non-idempotent and RAGFlow exposes no idempotency-key field.  They
        # must never inherit the generic transport's blind retry policy.
        # Higher layers reconcile through public GET/list endpoints first.
        self._mutation_http = SyncHTTPClient(
            base_url=root,
            headers=headers,
            timeout_seconds=resolved_timeout,
            retry_policy=RetryPolicy(max_retries=0),
            client=http_client,
            sleep=sleep,
        )
        self._sleep = sleep
        self._clock = clock

    def close(self) -> None:
        self._mutation_http.close()
        self._http.close()

    def sleep(self, seconds: float) -> None:
        self._sleep(seconds)

    def __enter__(self) -> RAGFlowClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _require_api_key(self) -> None:
        if not self._has_api_key:
            raise RuntimeError(
                "RAGFLOW_API_KEY is not configured; create a public API token in RAGFlow first"
            )

    def _request_json(
        self, method: str, path: str, **kwargs: Any
    ) -> tuple[dict[str, Any], httpx.Response]:
        return self._request_json_with(self._http, method, path, **kwargs)

    def _request_json_with(
        self,
        client: SyncHTTPClient,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], httpx.Response]:
        self._require_api_key()
        body, response = client.request_json_with_response(method, path, **kwargs)
        code = body.get("code")
        if code not in (0, "0"):
            request_id = _request_id(body, response)
            message = body.get("message") or body.get("msg") or "unknown RAGFlow API error"
            raise RAGFlowAPIError(
                f"RAGFlow API returned code {code}: {message}",
                code=code,
                request_id=request_id,
            )
        return body, response

    def health(self) -> RAGFlowHealth:
        started = time.perf_counter()
        try:
            body = self._http.request_json("GET", "system/healthz")
        except HTTPRequestError as exc:
            return RAGFlowHealth(
                ok=False,
                details={
                    "http_status": exc.status_code,
                    "error": type(exc).__name__,
                    "message": str(exc),
                },
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        # The health endpoint returns component statuses rather than the normal
        # {code, data} API envelope.  HTTP 200 is authoritative for health.
        return RAGFlowHealth(
            ok=True,
            details=body,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def is_healthy(self) -> bool:
        return self.health().ok

    def list_datasets(
        self,
        *,
        name: str | None = None,
        dataset_id: str | None = None,
        page: int = 1,
        page_size: int = 100,
        include_parsing_status: bool = False,
    ) -> list[dict[str, Any]]:
        if page <= 0 or page_size <= 0:
            raise ValueError("page and page_size must be greater than zero")
        if page_size > 100:
            raise ValueError("RAGFlow public API page_size cannot exceed 100")
        params: dict[str, Any] = {
            "page": page,
            "page_size": page_size,
            "orderby": "create_time",
            "desc": "true",
            "include_parsing_status": str(include_parsing_status).lower(),
        }
        if name:
            params["name"] = name
        if dataset_id:
            params["id"] = dataset_id
        body, _ = self._request_json("GET", "datasets", params=params)
        data = body.get("data")
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise RAGFlowAPIError("RAGFlow list datasets response is missing a data array")
        return data

    def list_all_datasets(self, *, page_size: int = 100) -> list[dict[str, Any]]:
        """List datasets without a name filter.

        In the locked v0.26.4 API, filtering by an absent name returns
        application error 102 instead of an empty list.  Unfiltered pagination
        is therefore the only public-API discovery path that can distinguish
        "not found" from an actual API failure.
        """

        if page_size <= 0 or page_size > 100:
            raise ValueError("page_size must be between 1 and 100")
        datasets: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        page = 1
        while True:
            items = self.list_datasets(page=page, page_size=page_size)
            added = 0
            for item in items:
                dataset_id = str(item.get("id") or "")
                if not dataset_id:
                    raise RAGFlowAPIError("RAGFlow dataset listing contains an item without id")
                if dataset_id in seen_ids:
                    continue
                seen_ids.add(dataset_id)
                datasets.append(item)
                added += 1
            if len(items) < page_size:
                return datasets
            if added == 0:
                raise RAGFlowAPIError("RAGFlow dataset pagination made no progress")
            page += 1

    @staticmethod
    def _validate_dataset_configuration(
        dataset: Mapping[str, Any],
        *,
        name: str,
        embedding_model: str,
        chunk_method: str,
        parser_config: Mapping[str, Any] | None,
        description: str | None = None,
    ) -> None:
        dataset_id = str(dataset.get("id") or "")
        if not dataset_id:
            raise RAGFlowAPIError("RAGFlow dataset response is missing id")
        actual_name = dataset.get("name")
        if not isinstance(actual_name, str) or actual_name.casefold() != name.casefold():
            raise RAGFlowAPIError(
                f"Dataset {dataset_id!r} does not expose the expected name {name!r}"
            )
        actual_embedding = dataset.get("embedding_model")
        if actual_embedding != embedding_model:
            raise RAGFlowAPIError(
                f"Dataset {name!r} uses embedding model {actual_embedding!r}, "
                f"not configured model {embedding_model!r}"
            )
        actual_chunk_method = dataset.get("chunk_method")
        if actual_chunk_method != chunk_method:
            raise RAGFlowAPIError(
                f"Dataset {name!r} uses chunk method {actual_chunk_method!r}, "
                f"not configured method {chunk_method!r}"
            )
        if description is not None and dataset.get("description") != description:
            raise RAGFlowAPIError(
                f"Dataset {name!r} provenance description does not match; "
                "use a new versioned dataset name"
            )
        if parser_config is not None:
            actual_parser = dataset.get("parser_config")
            if not isinstance(actual_parser, Mapping):
                raise RAGFlowAPIError(
                    f"Dataset {name!r} does not expose parser_config; "
                    "use a new versioned dataset name"
                )
            mismatch = _configuration_mismatch(
                actual_parser,
                parser_config,
                prefix="parser_config",
            )
            if mismatch:
                raise RAGFlowAPIError(
                    f"Dataset {name!r} parser configuration mismatch: {mismatch}; "
                    "use a new versioned dataset name"
                )

    def create_dataset(
        self,
        name: str,
        *,
        embedding_model: str,
        description: str | None = None,
        chunk_method: str = "naive",
        parser_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not name:
            raise ValueError("dataset name must not be empty")
        if not embedding_model or "@" not in embedding_model:
            raise ValueError("embedding_model must use RAGFlow's model_name@provider format")
        payload: dict[str, Any] = {
            "name": name,
            "embedding_model": embedding_model,
            "permission": "me",
            "chunk_method": chunk_method,
        }
        if description:
            payload["description"] = description
        if parser_config is not None:
            payload["parser_config"] = dict(parser_config)
        body, _ = self._request_json_with(
            self._mutation_http,
            "POST",
            "datasets",
            json=payload,
        )
        data = body.get("data")
        if not isinstance(data, dict) or not data.get("id"):
            raise RAGFlowAPIError("RAGFlow create dataset response is missing data.id")
        return data

    def get_or_create_dataset(
        self,
        name: str,
        *,
        embedding_model: str,
        description: str | None = None,
        chunk_method: str = "naive",
        parser_config: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        matches = [
            item
            for item in self.list_all_datasets()
            if str(item.get("name", "")).casefold() == name.casefold()
        ]
        if len(matches) > 1:
            raise RAGFlowAPIError(f"Multiple RAGFlow datasets have the name {name!r}")
        if matches:
            existing = matches[0]
            self._validate_dataset_configuration(
                existing,
                name=name,
                embedding_model=embedding_model,
                chunk_method=chunk_method,
                parser_config=parser_config,
                description=description,
            )
            return existing, False
        try:
            created = self.create_dataset(
                name,
                embedding_model=embedding_model,
                description=description,
                chunk_method=chunk_method,
                parser_config=parser_config,
            )
        except Exception as exc:
            if not is_ambiguous_mutation_error(exc):
                raise
            # POST /datasets has no idempotency key and duplicate names may be
            # automatically renamed.  Poll only; never replay the POST.
            created = {}
            for retry_number in range(1, 4):
                matches = [
                    item
                    for item in self.list_all_datasets()
                    if str(item.get("name", "")).casefold() == name.casefold()
                ]
                if len(matches) > 1:
                    raise RAGFlowAPIError(
                        f"Multiple RAGFlow datasets have the name {name!r} after create"
                    ) from exc
                if matches:
                    created = matches[0]
                    break
                if retry_number < 3:
                    self.sleep(float(retry_number))
            if not created:
                raise RAGFlowAPIError(
                    f"Dataset creation for {name!r} had an ambiguous outcome and "
                    "could not be reconciled; the POST was not replayed"
                ) from exc
        self._validate_dataset_configuration(
            created,
            name=name,
            embedding_model=embedding_model,
            chunk_method=chunk_method,
            parser_config=parser_config,
            description=description,
        )
        return created, True

    def upload_document(
        self,
        dataset_id: str,
        *,
        filename: str,
        content: str | bytes,
        content_type: str = "text/plain; charset=utf-8",
    ) -> dict[str, Any]:
        safe_name = Path(filename).name
        if not safe_name or safe_name != filename:
            raise ValueError("filename must be a plain file name without path components")
        blob = content.encode("utf-8") if isinstance(content, str) else content
        body, _ = self._request_json_with(
            self._mutation_http,
            "POST",
            f"datasets/{dataset_id}/documents",
            files={"file": (safe_name, blob, content_type)},
        )
        data = body.get("data")
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise RAGFlowAPIError("RAGFlow upload response did not contain exactly one document")
        if not data[0].get("id"):
            raise RAGFlowAPIError("RAGFlow upload response document is missing id")
        return data[0]

    def upload_documents(
        self,
        dataset_id: str,
        documents: Sequence[tuple[str, str | bytes]],
    ) -> list[dict[str, Any]]:
        """Upload multiple documents in one public multipart request."""

        if not documents:
            return []
        files: list[tuple[str, tuple[str, bytes, str]]] = []
        for filename, content in documents:
            safe_name = Path(filename).name
            if not safe_name or safe_name != filename:
                raise ValueError("filename must be a plain file name without path components")
            blob = content.encode("utf-8") if isinstance(content, str) else content
            files.append(("file", (safe_name, blob, "text/plain; charset=utf-8")))
        body, _ = self._request_json_with(
            self._mutation_http,
            "POST",
            f"datasets/{dataset_id}/documents",
            files=files,
        )
        data = body.get("data")
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise RAGFlowAPIError("RAGFlow upload response is missing its document array")
        return data

    def update_document(
        self,
        dataset_id: str,
        document_id: str,
        *,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        chunk_method: str | None = None,
        parser_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if metadata is not None:
            payload["meta_fields"] = dict(metadata)
        if chunk_method is not None:
            payload["chunk_method"] = chunk_method
        if parser_config is not None:
            payload["parser_config"] = dict(parser_config)
        if not payload:
            raise ValueError("at least one document update field is required")
        body, _ = self._request_json(
            "PATCH", f"datasets/{dataset_id}/documents/{document_id}", json=payload
        )
        data = body.get("data")
        return data if isinstance(data, dict) else {}

    def list_documents(
        self,
        dataset_id: str,
        *,
        page: int = 1,
        page_size: int = 100,
        name: str | None = None,
        document_id: str | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> DocumentPage:
        if page <= 0 or page_size <= 0:
            raise ValueError("page and page_size must be greater than zero")
        if page_size > 100:
            raise ValueError("RAGFlow public API page_size cannot exceed 100")
        if document_id and document_ids:
            raise ValueError("document_id and document_ids are mutually exclusive")
        params: list[tuple[str, Any]] = [
            ("page", page),
            ("page_size", page_size),
            ("orderby", "create_time"),
            ("desc", "true"),
        ]
        if name:
            params.append(("name", name))
        if document_id:
            params.append(("id", document_id))
        for item in document_ids or ():
            params.append(("ids", item))
        body, _ = self._request_json(
            "GET", f"datasets/{dataset_id}/documents", params=params
        )
        data = body.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("docs"), list):
            raise RAGFlowAPIError("RAGFlow list documents response is missing data.docs")
        documents = data["docs"]
        if any(not isinstance(item, dict) for item in documents):
            raise RAGFlowAPIError("RAGFlow list documents returned a non-object document")
        total_value = _number(data.get("total"), int)
        return DocumentPage(
            documents=tuple(documents),
            total=int(total_value if total_value is not None else len(documents)),
            page=page,
            page_size=page_size,
        )

    def list_all_documents(self, dataset_id: str, *, page_size: int = 100) -> list[dict[str, Any]]:
        if page_size > 100:
            raise ValueError("RAGFlow public API page_size cannot exceed 100")
        documents: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        page_number = 1
        while True:
            result = self.list_documents(dataset_id, page=page_number, page_size=page_size)
            added = 0
            for document in result.documents:
                document_id = str(document.get("id", ""))
                if document_id and document_id in seen_ids:
                    continue
                if document_id:
                    seen_ids.add(document_id)
                documents.append(document)
                added += 1
            if len(documents) >= result.total or len(result.documents) < page_size:
                return documents
            if added == 0:
                raise RAGFlowAPIError("RAGFlow document pagination made no progress")
            page_number += 1

    def parse_documents(self, dataset_id: str, document_ids: Sequence[str]) -> None:
        ids = list(dict.fromkeys(document_ids))
        if not ids:
            raise ValueError("document_ids must not be empty")
        self._request_json_with(
            self._mutation_http,
            "POST", f"datasets/{dataset_id}/chunks", json={"document_ids": ids}
        )

    def wait_for_documents(
        self,
        dataset_id: str,
        document_ids: Sequence[str],
        *,
        timeout_seconds: float = 1800.0,
        poll_interval_seconds: float = 2.0,
    ) -> dict[str, DocumentStatus]:
        if timeout_seconds <= 0 or poll_interval_seconds <= 0:
            raise ValueError("poll timeout and interval must be greater than zero")
        pending = set(document_ids)
        if not pending:
            return {}
        terminal: dict[str, DocumentStatus] = {}
        started = self._clock()
        while pending:
            page = self.list_documents(
                dataset_id,
                page=1,
                page_size=100,
                document_ids=sorted(pending),
            )
            for document in page.documents:
                document_id = str(document.get("id", ""))
                if document_id not in pending:
                    continue
                status = _normalise_status(document.get("run"), document.get("progress"))
                if status in _TERMINAL_STATUSES:
                    terminal[document_id] = DocumentStatus(
                        document_id=document_id,
                        status=status,
                        chunk_count=_number(document.get("chunk_count"), int),  # type: ignore[arg-type]
                        token_count=_number(document.get("token_count"), int),  # type: ignore[arg-type]
                        progress=_number(document.get("progress"), float),  # type: ignore[arg-type]
                        progress_message=document.get("progress_msg"),
                    )
                    pending.remove(document_id)
            elapsed = self._clock() - started
            if pending and elapsed >= timeout_seconds:
                raise DocumentPollingTimeout(
                    sorted(pending), timeout_seconds, terminal_statuses=terminal
                )
            if pending:
                self._sleep(min(poll_interval_seconds, max(0.0, timeout_seconds - elapsed)))
        return terminal

    # Alias matching the terminology used in the benchmark specification.
    poll_documents = wait_for_documents

    def retrieve(
        self,
        question: str,
        dataset_ids: Sequence[str],
        *,
        page: int = 1,
        page_size: int = 8,
        similarity_threshold: float = 0.2,
        vector_similarity_weight: float = 0.3,
        top_k: int = 1024,
        rerank_id: str | None = None,
        keyword: bool = False,
        document_ids: Sequence[str] | None = None,
        metadata_condition: Mapping[str, Any] | None = None,
        include_metadata: bool = True,
    ) -> RetrievalResponse:
        if not question.strip():
            raise ValueError("retrieval question must not be empty")
        dataset_ids_list = list(dataset_ids)
        if not dataset_ids_list:
            raise ValueError("dataset_ids must not be empty")
        if page <= 0 or page_size <= 0 or top_k <= 0:
            raise ValueError("page, page_size, and top_k must be greater than zero")
        if page_size > 100:
            raise ValueError("RAGFlow public API page_size cannot exceed 100")
        if not 0 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between zero and one")
        if not 0 <= vector_similarity_weight <= 1:
            raise ValueError("vector_similarity_weight must be between zero and one")

        payload: dict[str, Any] = {
            "question": question,
            "dataset_ids": dataset_ids_list,
            "document_ids": list(document_ids or ()),
            "page": page,
            "page_size": page_size,
            "similarity_threshold": similarity_threshold,
            "vector_similarity_weight": vector_similarity_weight,
            "top_k": top_k,
            "keyword": keyword,
            "highlight": False,
        }
        if rerank_id:
            payload["rerank_id"] = rerank_id
        if metadata_condition:
            payload["metadata_condition"] = dict(metadata_condition)
        if include_metadata:
            payload["reference_metadata"] = {"include": True}

        started = time.perf_counter()
        body, response = self._request_json("POST", "retrieval", json=payload)
        latency_ms = (time.perf_counter() - started) * 1000
        data = body.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
            raise RAGFlowAPIError("RAGFlow retrieval response is missing data.chunks")
        chunks = data["chunks"]
        if any(not isinstance(item, dict) for item in chunks):
            raise RAGFlowAPIError("RAGFlow retrieval returned a non-object chunk")

        aggregations = data.get("doc_aggs")
        if not isinstance(aggregations, list):
            aggregations = []
        names_by_id = {
            str(item.get("doc_id")): str(item.get("doc_name"))
            for item in aggregations
            if isinstance(item, Mapping) and item.get("doc_id") and item.get("doc_name")
        }
        contexts: list[RetrievedContext] = []
        for rank, chunk in enumerate(chunks, start=1):
            document_id = str(chunk.get("document_id") or "") or None
            document_keyword = chunk.get("document_keyword")
            document_name = names_by_id.get(document_id or "")
            if not document_name and isinstance(document_keyword, str):
                document_name = document_keyword
            document_metadata = chunk.get("document_metadata")
            metadata_dict = dict(document_metadata) if isinstance(document_metadata, Mapping) else {}
            canonical_id = metadata_dict.get("canonical_document_id")
            if not canonical_id and document_name:
                stem = Path(document_name).stem
                if stem.startswith("doc-"):
                    canonical_id = stem
            content = chunk.get("content", chunk.get("content_with_weight", ""))
            contexts.append(
                RetrievedContext(
                    rank=rank,
                    text=str(content or ""),
                    chunk_id=str(chunk.get("id") or "") or None,
                    document_id=document_id,
                    document_name=document_name,
                    canonical_document_id=str(canonical_id) if canonical_id else None,
                    similarity=_number(chunk.get("similarity"), float),  # type: ignore[arg-type]
                    term_similarity=_number(chunk.get("term_similarity"), float),  # type: ignore[arg-type]
                    vector_similarity=_number(chunk.get("vector_similarity"), float),  # type: ignore[arg-type]
                    metadata={
                        "dataset_id": chunk.get("dataset_id"),
                        "document_metadata": metadata_dict,
                        "important_keywords": chunk.get("important_keywords"),
                    },
                )
            )
        total_value = _number(data.get("total"), int)
        return RetrievalResponse(
            contexts=tuple(contexts),
            total=int(total_value if total_value is not None else len(contexts)),
            latency_ms=latency_ms,
            request_id=_request_id(body, response),
            document_aggregations=tuple(
                dict(item) for item in aggregations if isinstance(item, Mapping)
            ),
        )


# Backward-friendly aliases for code that calls the integration an "adapter".
RAGFlowAdapter = RAGFlowClient
RagflowClient = RAGFlowClient
