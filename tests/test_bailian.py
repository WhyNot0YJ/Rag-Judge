from __future__ import annotations

import httpx
import pytest

from rag_benchmark.adapters.bailian import BailianAPIError, BailianClient
from rag_benchmark.retry import RetryPolicy


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-placeholder-not-a-real-key")


def _http(base_url: str, handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(base_url=base_url, transport=handler)


def test_chat_sends_non_thinking_request_and_parses_usage() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["payload"] = __import__("json").loads(request.content)
        captured["authorization"] = request.headers["authorization"]
        return httpx.Response(
            200,
            headers={"x-request-id": "req-chat"},
            json={
                "id": "chatcmpl-one",
                "model": "qwen3-8b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "answer", "reasoning_content": None},
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 3,
                    "total_tokens": 14,
                },
            },
            request=request,
        )

    chat_http = _http("https://chat.test/compatible-mode/v1/", httpx.MockTransport(handler))
    rerank_http = _http(
        "https://chat.test/compatible-api/v1/",
        httpx.MockTransport(lambda request: httpx.Response(500, request=request)),
    )
    client = BailianClient(
        chat_base_url="https://chat.test/compatible-mode/v1",
        rerank_base_url="https://chat.test/compatible-api/v1",
        http_client=chat_http,
        rerank_http_client=rerank_http,
        retry_policy=RetryPolicy(max_retries=0),
    )
    result = client.chat(
        [{"role": "user", "content": "question"}],
        max_tokens=128,
        enable_thinking=False,
    )

    assert captured["path"] == "/compatible-mode/v1/chat/completions"
    assert captured["authorization"] == "Bearer test-placeholder-not-a-real-key"
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["max_tokens"] == 128
    assert "max_completion_tokens" not in payload
    assert payload["enable_thinking"] is False
    assert payload["stream"] is False
    assert result.content == "answer"
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 3
    assert result.request_id == "req-chat"
    assert result.finish_reason == "stop"
    assert result.latency_ms >= 0


def test_chat_keeps_max_completion_tokens_for_supported_judge_models() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = __import__("json").loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "qwen3.7-plus",
                "choices": [{"finish_reason": "stop", "message": {"content": "claim"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
            request=request,
        )

    http = _http("https://chat.test/v1/", httpx.MockTransport(handler))
    client = BailianClient(
        chat_base_url="https://chat.test/v1",
        rerank_base_url="https://rerank.test/v1",
        http_client=http,
        rerank_http_client=_http("https://rerank.test/v1/", httpx.MockTransport(handler)),
    )
    client.chat(
        [{"role": "user", "content": "extract claims"}],
        model="qwen3.7-plus",
        max_completion_tokens=2048,
    )
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["max_completion_tokens"] == 2048
    assert "max_tokens" not in payload


def test_embeddings_are_sorted_by_response_index() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen3.7-text-embedding",
                "data": [
                    {"index": 1, "embedding": [3, 4]},
                    {"index": 0, "embedding": [1, 2]},
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            },
            request=request,
        )

    http = _http("https://chat.test/v1/", httpx.MockTransport(handler))
    client = BailianClient(
        chat_base_url="https://chat.test/v1",
        rerank_base_url="https://rerank.test/v1",
        http_client=http,
        rerank_http_client=_http("https://rerank.test/v1/", httpx.MockTransport(handler)),
    )
    result = client.embeddings(["one", "two"], dimensions=2)
    assert result.embeddings == ((1.0, 2.0), (3.0, 4.0))
    assert result.vectors == result.embeddings
    assert result.usage.total_tokens == 5


def test_rerank_maps_scores_back_to_original_documents() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = __import__("json").loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "rerank-request",
                "model": "qwen3-rerank",
                "results": [
                    {"index": 2, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.22},
                ],
                "usage": {"total_tokens": 79},
            },
            request=request,
        )

    rerank_http = _http("https://rerank.test/v1/", httpx.MockTransport(handler))
    client = BailianClient(
        chat_base_url="https://chat.test/v1",
        rerank_base_url="https://rerank.test/v1",
        http_client=_http("https://chat.test/v1/", httpx.MockTransport(handler)),
        rerank_http_client=rerank_http,
    )
    result = client.rerank(
        "query",
        ["first", "second", "third"],
        top_n=2,
        instruct="Retrieve relevant passages.",
    )
    assert [(item.index, item.document) for item in result.results] == [
        (2, "third"),
        (0, "first"),
    ]
    assert result.request_id == "rerank-request"
    assert result.usage.total_tokens == 79
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["top_n"] == 2
    assert payload["instruct"] == "Retrieve relevant passages."


def test_invalid_paid_api_shape_never_falls_back_to_a_default_answer() -> None:
    handler = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"code": "InvalidApiKey", "message": "denied"},
            request=request,
        )
    )
    client = BailianClient(
        chat_base_url="https://chat.test/v1",
        rerank_base_url="https://rerank.test/v1",
        http_client=_http("https://chat.test/v1/", handler),
        rerank_http_client=_http("https://rerank.test/v1/", handler),
        retry_policy=RetryPolicy(max_retries=0),
    )
    with pytest.raises(BailianAPIError, match="InvalidApiKey"):
        client.chat([{"role": "user", "content": "question"}])


def test_constructor_requires_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")
    with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
        BailianClient(
            chat_base_url="https://chat.test/v1",
            rerank_base_url="https://rerank.test/v1",
        )
