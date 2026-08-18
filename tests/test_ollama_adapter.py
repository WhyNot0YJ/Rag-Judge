from __future__ import annotations

import json

import httpx
import pytest

from rag_benchmark.adapters.ollama import OllamaGeneratorClient
from rag_benchmark.retry import RetryPolicy


def _client(handler: httpx.MockTransport) -> OllamaGeneratorClient:
    return OllamaGeneratorClient(
        base_url="http://ollama.test/v1",
        retry_policy=RetryPolicy(max_retries=0),
        client=httpx.Client(base_url="http://ollama.test/v1/", transport=handler),
    )


def _chat_response(content: str = "answer") -> dict[str, object]:
    return {
        "id": "ollama-chat-1",
        "model": "qwen3:4b-instruct",
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }


def test_chat_posts_openai_payload_and_parses_response() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=_chat_response(), request=request)

    client = _client(httpx.MockTransport(handler))
    result = client.chat(
        [{"role": "user", "content": "question"}],
        model="qwen3:4b-instruct",
        temperature=0.0,
        max_tokens=768,
        enable_thinking=False,
    )

    assert captured["path"] == "/v1/chat/completions"
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["model"] == "qwen3:4b-instruct"
    assert payload["max_tokens"] == 768
    assert payload["stream"] is False
    assert payload["temperature"] == 0.0
    # Ollama ignores unknown DashScope-style fields, so the adapter must not
    # send enable_thinking at all (verified against Ollama 0.32.13).
    assert "enable_thinking" not in payload
    assert result.content == "answer"
    assert result.model == "qwen3:4b-instruct"
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 3
    assert result.usage.total_tokens == 14
    assert result.request_id == "ollama-chat-1"
    assert result.finish_reason == "stop"
    assert result.latency_ms >= 0.0
    client.close()


def test_chat_maps_max_completion_tokens_onto_max_tokens() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=_chat_response(), request=request)

    client = _client(httpx.MockTransport(handler))
    client.chat(
        [{"role": "user", "content": "question"}],
        model="qwen3:4b-instruct",
        max_completion_tokens=512,
    )
    client.close()

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["max_tokens"] == 512
    assert "max_completion_tokens" not in payload


def test_chat_omits_token_limit_when_none_supplied() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=_chat_response(), request=request)

    client = _client(httpx.MockTransport(handler))
    client.chat([{"role": "user", "content": "question"}], model="qwen3:4b-instruct")
    client.close()

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert "max_tokens" not in payload


def test_chat_refuses_enable_thinking() -> None:
    client = _client(
        httpx.MockTransport(
            lambda request: httpx.Response(200, json=_chat_response(), request=request)
        )
    )
    with pytest.raises(ValueError, match="enable_thinking=True is not supported"):
        client.chat(
            [{"role": "user", "content": "question"}],
            model="qwen3:4b-instruct",
            enable_thinking=True,
        )
    client.close()


def test_chat_requires_explicit_model() -> None:
    client = _client(
        httpx.MockTransport(
            lambda request: httpx.Response(200, json=_chat_response(), request=request)
        )
    )
    with pytest.raises(ValueError, match="explicit model name"):
        client.chat([{"role": "user", "content": "question"}])
    client.close()


def test_chat_rejects_empty_content() -> None:
    client = _client(
        httpx.MockTransport(
            lambda request: httpx.Response(
                200, json=_chat_response(content="   "), request=request
            )
        )
    )
    with pytest.raises(RuntimeError, match="empty content"):
        client.chat([{"role": "user", "content": "question"}], model="qwen3:4b-instruct")
    client.close()


def test_chat_rejects_response_without_choices() -> None:
    client = _client(
        httpx.MockTransport(
            lambda request: httpx.Response(200, json={"id": "x"}, request=request)
        )
    )
    with pytest.raises(RuntimeError, match="no choices"):
        client.chat([{"role": "user", "content": "question"}], model="qwen3:4b-instruct")
    client.close()


def test_constructor_requires_base_url() -> None:
    with pytest.raises(ValueError, match="base_url is required"):
        OllamaGeneratorClient(base_url="   ")
