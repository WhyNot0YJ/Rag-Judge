from __future__ import annotations

import httpx
import pytest

from rag_benchmark.adapters.http import HTTPRequestError, InvalidJSONResponse, SyncHTTPClient
from rag_benchmark.retry import RetryPolicy


def _client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler, base_url="https://service.test/v1/")


def test_retries_only_transient_responses_with_exponential_backoff() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, json={"error": "busy"}, request=request)
        if calls == 2:
            return httpx.Response(503, json={"error": "down"}, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    delays: list[float] = []
    http = SyncHTTPClient(
        base_url="https://service.test/v1",
        client=_client(httpx.MockTransport(handler)),
        retry_policy=RetryPolicy(
            max_retries=3, initial_seconds=0.25, max_seconds=1, jitter_ratio=0
        ),
        sleep=delays.append,
    )

    assert http.request_json("POST", "/work", json={"a": 1}) == {"ok": True}
    assert calls == 3
    assert delays == [0.25, 0.5]


def test_does_not_retry_non_transient_http_error_and_redacts_key() -> None:
    calls = 0
    secret = "placeholder-that-must-never-reach-artifacts"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, text=f"invalid {secret}", request=request)

    http = SyncHTTPClient(
        base_url="https://service.test/v1",
        headers={"Authorization": f"Bearer {secret}"},
        client=_client(httpx.MockTransport(handler)),
        retry_policy=RetryPolicy(max_retries=3, jitter_ratio=0),
        sleep=lambda _: None,
    )

    with pytest.raises(HTTPRequestError) as raised:
        http.request("GET", "bad")
    assert calls == 1
    assert raised.value.status_code == 400
    assert not raised.value.retryable
    assert secret not in str(raised.value)
    assert secret not in (raised.value.response_body or "")


def test_network_error_stops_at_finite_retry_limit() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("offline", request=request)

    http = SyncHTTPClient(
        base_url="https://service.test/v1",
        client=_client(httpx.MockTransport(handler)),
        retry_policy=RetryPolicy(max_retries=2, initial_seconds=0, jitter_ratio=0),
        sleep=lambda _: None,
    )
    with pytest.raises(HTTPRequestError, match="ConnectError"):
        http.request("GET", "health")
    assert calls == 3


def test_rejects_successful_non_object_json() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=[1, 2], request=request)
    )
    http = SyncHTTPClient(base_url="https://service.test", client=_client(transport))
    with pytest.raises(InvalidJSONResponse, match="non-object"):
        http.request_json("GET", "items")
