from __future__ import annotations

import json

import httpx
import pytest

from rag_benchmark.adapters.ragflow import RAGFlowAPIError, RAGFlowClient
from rag_benchmark.retry import RetryPolicy


@pytest.fixture(autouse=True)
def ragflow_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGFLOW_API_KEY", "ragflow-test-token")


def _raw_client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(base_url="https://ragflow.test/api/v1/", transport=handler)


def _client(handler: httpx.MockTransport, **kwargs: object) -> RAGFlowClient:
    return RAGFlowClient(
        base_url="https://ragflow.test",
        http_client=_raw_client(handler),
        retry_policy=RetryPolicy(max_retries=0),
        **kwargs,
    )


def test_health_uses_current_public_endpoint_without_api_envelope() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/system/healthz"
        return httpx.Response(200, json={"database": "ok", "redis": "ok"}, request=request)

    result = _client(httpx.MockTransport(handler)).health()
    assert result.ok
    assert result.details == {"database": "ok", "redis": "ok"}


def test_get_or_create_dataset_reuses_exact_name_and_checks_embedding() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": [
                    {
                        "id": "dataset-one",
                        "name": "MultiHop",
                        "embedding_model": "embed@OpenAI-API-Compatible",
                        "chunk_method": "naive",
                        "parser_config": {},
                    }
                ],
            },
            request=request,
        )

    client = _client(httpx.MockTransport(handler))
    dataset, created = client.get_or_create_dataset(
        "multihop", embedding_model="embed@OpenAI-API-Compatible"
    )
    assert dataset["id"] == "dataset-one"
    assert not created
    assert calls == ["GET"]

    with pytest.raises(RAGFlowAPIError, match="not configured model"):
        client.get_or_create_dataset("multihop", embedding_model="other@Provider")


def test_get_or_create_discovers_absent_name_without_filtered_error() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            # Locked RAGFlow returns code 102 for a filtered absent name, so
            # get_or_create must discover via the unfiltered collection.
            assert "name" not in request.url.params
            return httpx.Response(200, json={"code": 0, "data": []}, request=request)
        payload = json.loads(request.content)
        return httpx.Response(
            200,
            json={"code": 0, "data": {"id": "created", **payload}},
            request=request,
        )

    dataset, created = _client(httpx.MockTransport(handler)).get_or_create_dataset(
        "new-dataset",
        embedding_model="embed@Provider",
        chunk_method="naive",
        parser_config={"chunk_token_num": 256},
    )
    assert created
    assert dataset["id"] == "created"
    assert [request.method for request in requests] == ["GET", "POST"]


def test_ambiguous_dataset_create_reconciles_without_replaying_post() -> None:
    created = False
    post_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal created, post_calls
        dataset = {
            "id": "created",
            "name": "new-dataset",
            "embedding_model": "embed@Provider",
            "chunk_method": "naive",
            "parser_config": {"chunk_token_num": 256},
        }
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"code": 0, "data": [dataset] if created else []},
                request=request,
            )
        post_calls += 1
        created = True
        raise httpx.ReadTimeout("response lost after create", request=request)

    raw = httpx.Client(
        base_url="https://ragflow.test/api/v1/",
        transport=httpx.MockTransport(handler),
    )
    client = RAGFlowClient(
        base_url="https://ragflow.test",
        http_client=raw,
        retry_policy=RetryPolicy(
            max_retries=4,
            initial_seconds=0,
            max_seconds=0,
            jitter_ratio=0,
        ),
        sleep=lambda _: None,
    )
    dataset, was_created = client.get_or_create_dataset(
        "new-dataset",
        embedding_model="embed@Provider",
        parser_config={"chunk_token_num": 256},
    )
    assert was_created
    assert dataset["id"] == "created"
    assert post_calls == 1


def test_non_idempotent_upload_and_parse_never_use_transport_retry() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        raise httpx.ReadTimeout("ambiguous mutation", request=request)

    raw = httpx.Client(
        base_url="https://ragflow.test/api/v1/",
        transport=httpx.MockTransport(handler),
    )
    client = RAGFlowClient(
        base_url="https://ragflow.test",
        http_client=raw,
        retry_policy=RetryPolicy(
            max_retries=4,
            initial_seconds=0,
            max_seconds=0,
            jitter_ratio=0,
        ),
        sleep=lambda _: None,
    )
    with pytest.raises(Exception, match="ReadTimeout"):
        client.upload_document("dataset", filename="one.txt", content="body")
    with pytest.raises(Exception, match="ReadTimeout"):
        client.parse_documents("dataset", ["document"])
    assert calls == [
        "/api/v1/datasets/dataset/documents",
        "/api/v1/datasets/dataset/chunks",
    ]


def test_create_upload_update_and_parse_use_only_public_api() -> None:
    paths: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append((request.method, request.url.path))
        if request.url.path.endswith("/datasets"):
            payload = json.loads(request.content)
            assert payload["embedding_model"] == "embed@Provider"
            return httpx.Response(
                200,
                json={"code": 0, "data": {"id": "dataset", **payload}},
                request=request,
            )
        if request.method == "POST" and request.url.path.endswith("/documents"):
            assert b'filename="doc-one.txt"' in request.content
            assert b"document body" in request.content
            return httpx.Response(
                200,
                json={"code": 0, "data": [{"id": "rf-doc", "run": "UNSTART"}]},
                request=request,
            )
        if request.method == "PATCH":
            payload = json.loads(request.content)
            assert payload["meta_fields"]["canonical_document_id"] == "doc-one"
            return httpx.Response(200, json={"code": 0, "data": payload}, request=request)
        if request.url.path.endswith("/chunks"):
            assert json.loads(request.content) == {"document_ids": ["rf-doc"]}
            return httpx.Response(200, json={"code": 0}, request=request)
        raise AssertionError(request.url)

    client = _client(httpx.MockTransport(handler))
    dataset = client.create_dataset("name", embedding_model="embed@Provider")
    document = client.upload_document(
        dataset["id"], filename="doc-one.txt", content="document body"
    )
    client.update_document(
        dataset["id"],
        document["id"],
        metadata={"canonical_document_id": "doc-one"},
    )
    client.parse_documents(dataset["id"], [document["id"]])
    assert all(path.startswith("/api/v1/") for _, path in paths)
    assert ("PATCH", "/api/v1/datasets/dataset/documents/rf-doc") in paths


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


def test_polling_stops_when_documents_reach_terminal_states() -> None:
    polls = 0
    clock = _Clock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        polls += 1
        assert request.url.params.get_list("ids") == ["rf-doc"]
        status = "RUNNING" if polls == 1 else "DONE"
        progress = 0.5 if polls == 1 else 1.0
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "total": 1,
                    "docs": [
                        {
                            "id": "rf-doc",
                            "run": status,
                            "progress": progress,
                            "chunk_count": 4,
                            "token_count": 55,
                        }
                    ],
                },
            },
            request=request,
        )

    client = _client(
        httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
    )
    statuses = client.wait_for_documents(
        "dataset", ["rf-doc"], timeout_seconds=10, poll_interval_seconds=1
    )
    assert statuses["rf-doc"].successful
    assert statuses["rf-doc"].chunk_count == 4
    assert polls == 2
    assert clock.value == 1


def test_retrieve_maps_scores_and_canonical_evidence_id() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"x-request-id": "retrieval-request"},
            json={
                "code": 0,
                "data": {
                    "total": 1,
                    "chunks": [
                        {
                            "id": "chunk-one",
                            "content": "evidence text",
                            "document_id": "rf-doc",
                            "document_keyword": "doc-fallback.txt",
                            "dataset_id": "dataset",
                            "similarity": 0.9,
                            "term_similarity": 0.8,
                            "vector_similarity": 0.95,
                            "document_metadata": {
                                "canonical_document_id": "doc-canonical"
                            },
                        }
                    ],
                    "doc_aggs": [
                        {"doc_id": "rf-doc", "doc_name": "doc-canonical.txt", "count": 1}
                    ],
                },
            },
            request=request,
        )

    result = _client(httpx.MockTransport(handler)).retrieve(
        "question",
        ["dataset"],
        page_size=8,
        similarity_threshold=0.2,
        vector_similarity_weight=0.3,
        top_k=64,
        rerank_id="qwen3-rerank@Tongyi-Qianwen",
        keyword=False,
    )
    context = result.contexts[0]
    assert context.rank == 1
    assert context.text == "evidence text"
    assert context.canonical_document_id == "doc-canonical"
    assert context.document_name == "doc-canonical.txt"
    assert context.similarity == 0.9
    assert result.request_id == "retrieval-request"
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["vector_similarity_weight"] == 0.3
    assert payload["reference_metadata"] == {"include": True}
    assert payload["rerank_id"] == "qwen3-rerank@Tongyi-Qianwen"


def test_api_envelope_error_is_not_treated_as_success() -> None:
    handler = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"code": 102, "message": "dataset missing"},
            request=request,
        )
    )
    with pytest.raises(RAGFlowAPIError, match="dataset missing"):
        _client(handler).list_datasets()


def test_protected_operation_requires_environment_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAGFLOW_API_KEY", "")
    handler = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"code": 0, "data": []}, request=request)
    )
    with pytest.raises(RuntimeError, match="RAGFLOW_API_KEY"):
        _client(handler).list_datasets()
