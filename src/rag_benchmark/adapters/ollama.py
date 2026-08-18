"""Synchronous generator client for a local Ollama server.

Talks to Ollama's OpenAI-compatible endpoint (``POST {base_url}/chat/completions``
where ``base_url`` ends with ``/v1``) and returns the same ``ChatResponse``
shape as the Bailian client, so ``BenchmarkRunner`` can consume either one
without changes.

Behaviour verified against Ollama 0.32.13 with ``qwen3:4b-instruct``:

* ``max_tokens`` is the accepted limit field; ``max_completion_tokens`` is
  mapped onto it (Ollama rejects the latter).
* Ollama silently ignores unknown OpenAI-style fields such as DashScope's
  ``enable_thinking``, so this client never sends it and refuses to run with
  ``enable_thinking=True`` — pair this provider with a non-thinking instruct
  model instead of relying on a flag the server does not honour.
* No API key is required; retries and timeouts reuse the shared
  ``SyncHTTPClient`` layer.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from rag_benchmark.adapters.bailian import BailianUsage, ChatResponse
from rag_benchmark.adapters.http import SyncHTTPClient
from rag_benchmark.retry import RetryPolicy

_DEFAULT_TIMEOUT_SECONDS = 300.0


class OllamaGeneratorClient:
    """Minimal ``ChatClient`` implementation backed by a local Ollama server."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        retry_policy: RetryPolicy | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url is required for the Ollama generator client")
        self._http = SyncHTTPClient(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            retry_policy=retry_policy,
            client=client,
        )

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool = False,
        extra_body: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        if enable_thinking:
            raise ValueError(
                "enable_thinking=True is not supported by the Ollama generator; "
                "use a non-thinking instruct model (e.g. qwen3:4b-instruct)"
            )
        if not model or not str(model).strip():
            raise ValueError("Ollama chat requires an explicit model name (e.g. qwen3:4b-instruct)")

        started = time.perf_counter()
        token_limit = (
            max_completion_tokens if max_completion_tokens is not None else max_tokens
        )
        payload: dict[str, Any] = {
            "model": str(model),
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
            "stream": False,
        }
        if token_limit is not None:
            payload["max_tokens"] = int(token_limit)
        if extra_body:
            payload.update(dict(extra_body))

        body = self._http.request_json("POST", "/chat/completions", json=payload)

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"Ollama chat response for model {model!r} contains no choices")
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"Ollama chat returned empty content for model {model!r}")

        usage_raw = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        usage = BailianUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            total_tokens=int(usage_raw.get("total_tokens") or 0),
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return ChatResponse(
            content=content,
            usage=usage,
            request_id=str(body.get("id") or ""),
            model=str(body.get("model") or model),
            finish_reason=str(first.get("finish_reason") or "stop"),
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OllamaGeneratorClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
