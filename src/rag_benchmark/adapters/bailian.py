"""Alibaba Cloud Model Studio (Bailian) public HTTP API adapter."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from rag_benchmark.adapters.http import SyncHTTPClient
from rag_benchmark.retry import RetryPolicy
from rag_benchmark.settings import (
    env_float,
    env_int,
    load_yaml,
    require_secret,
    resolve_bailian_endpoints,
)


class BailianAPIError(RuntimeError):
    """The service returned a successful HTTP status but an invalid API body."""


@dataclass(frozen=True)
class BailianUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatResponse:
    content: str
    usage: BailianUsage
    request_id: str | None
    model: str
    finish_reason: str | None
    latency_ms: float
    reasoning_content: str | None = None


@dataclass(frozen=True)
class EmbeddingResponse:
    embeddings: tuple[tuple[float, ...], ...]
    usage: BailianUsage
    request_id: str | None
    model: str
    latency_ms: float

    @property
    def vectors(self) -> tuple[tuple[float, ...], ...]:
        """Compatibility alias used by retrieval code."""

        return self.embeddings


@dataclass(frozen=True)
class RerankResult:
    index: int
    relevance_score: float
    document: str


@dataclass(frozen=True)
class RerankResponse:
    results: tuple[RerankResult, ...]
    usage: BailianUsage
    request_id: str | None
    model: str
    latency_ms: float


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


def _token(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _usage(value: Any) -> BailianUsage:
    raw = dict(value) if isinstance(value, Mapping) else {}
    prompt = _token(raw.get("prompt_tokens", raw.get("input_tokens")))
    completion = _token(raw.get("completion_tokens", raw.get("output_tokens")))
    total = _token(raw.get("total_tokens"))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return BailianUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        raw=raw,
    )


def _request_id(payload: Mapping[str, Any], response: httpx.Response) -> str | None:
    value = payload.get("request_id") or response.headers.get("x-request-id") or payload.get("id")
    return str(value) if value not in (None, "") else None


def _api_shape_error(operation: str, payload: Mapping[str, Any], detail: str) -> BailianAPIError:
    error = payload.get("error")
    code = payload.get("code")
    if not code and isinstance(error, Mapping):
        code = error.get("code")
    message = payload.get("message")
    if message is None and isinstance(error, Mapping):
        message = error.get("message")
    suffix = f" (code={code}, message={message})" if code or message else ""
    return BailianAPIError(f"Invalid Bailian {operation} response: {detail}{suffix}")


class BailianClient:
    """Synchronous client for chat, embeddings, and qwen3-rerank.

    The API key is intentionally not accepted as a constructor argument.  It is
    read from ``DASHSCOPE_API_KEY`` so callers cannot accidentally serialize a
    secret into configuration or benchmark artifacts.
    """

    def __init__(
        self,
        *,
        chat_base_url: str | None = None,
        rerank_base_url: str | None = None,
        generator_model: str | None = None,
        embedding_model: str | None = None,
        rerank_model: str | None = None,
        timeout_seconds: float | None = None,
        retry_policy: RetryPolicy | None = None,
        http_client: httpx.Client | None = None,
        rerank_http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        credential = require_secret("DASHSCOPE_API_KEY")
        if not chat_base_url or not rerank_base_url:
            endpoints = resolve_bailian_endpoints(require=True)
            if endpoints is None:  # pragma: no cover - require=True guarantees this
                raise RuntimeError("Bailian endpoints could not be resolved")
            chat_base_url = chat_base_url or endpoints.chat_base_url
            rerank_base_url = rerank_base_url or endpoints.rerank_base_url

        configured_http = load_yaml("configs/models.yaml").get("http", {})
        timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else env_float(
                "HTTP_TIMEOUT_SECONDS",
                float(configured_http.get("timeout_seconds", 60.0)),
            )
        )
        policy = retry_policy or _default_retry_policy()
        headers = {
            "Authorization": f"Bearer {credential}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        self._chat_http = SyncHTTPClient(
            base_url=chat_base_url,
            headers=headers,
            timeout_seconds=timeout,
            retry_policy=policy,
            client=http_client,
            sleep=sleep,
        )
        self._rerank_http = SyncHTTPClient(
            base_url=rerank_base_url,
            headers=headers,
            timeout_seconds=timeout,
            retry_policy=policy,
            client=rerank_http_client,
            sleep=sleep,
        )
        self.generator_model = (
            generator_model or os.getenv("GENERATOR_MODEL") or "qwen3-8b"
        )
        self.embedding_model = (
            embedding_model
            or os.getenv("EMBEDDING_MODEL")
            or "qwen3.7-text-embedding"
        )
        self.rerank_model = rerank_model or os.getenv("RERANK_MODEL") or "qwen3-rerank"

    def close(self) -> None:
        self._chat_http.close()
        self._rerank_http.close()

    def __enter__(self) -> BailianClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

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
        if not messages:
            raise ValueError("messages must not be empty")
        if max_completion_tokens is not None and max_tokens is not None:
            raise ValueError("Use only one of max_completion_tokens and max_tokens")
        token_limit = max_completion_tokens if max_completion_tokens is not None else max_tokens
        if token_limit is not None and token_limit <= 0:
            raise ValueError("max completion tokens must be greater than zero")
        if not 0 <= temperature < 2:
            raise ValueError("temperature must be in the range [0, 2)")

        selected_model = model or self.generator_model
        payload: dict[str, Any] = dict(extra_body or {})
        reserved = {
            "model",
            "messages",
            "stream",
            "temperature",
            "enable_thinking",
            "max_tokens",
            "max_completion_tokens",
        }
        collision = reserved.intersection(payload)
        if collision:
            raise ValueError(f"extra_body cannot override reserved fields: {sorted(collision)}")
        payload.update(
            {
                "model": selected_model,
                "messages": [dict(message) for message in messages],
                "stream": False,
                "temperature": temperature,
                "enable_thinking": enable_thinking,
            }
        )
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens
        elif max_tokens is not None:
            payload["max_tokens"] = max_tokens

        started = time.perf_counter()
        body, response = self._chat_http.request_json_with_response(
            "POST", "chat/completions", json=payload
        )
        latency_ms = (time.perf_counter() - started) * 1000
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise _api_shape_error("chat", body, "missing choices[0]")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise _api_shape_error("chat", body, "missing choices[0].message")
        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise _api_shape_error("chat", body, "message content is not text")
        reasoning = message.get("reasoning_content")
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = str(reasoning)

        return ChatResponse(
            content=content,
            usage=_usage(body.get("usage")),
            request_id=_request_id(body, response),
            model=str(body.get("model") or selected_model),
            finish_reason=(
                str(choice["finish_reason"]) if choice.get("finish_reason") is not None else None
            ),
            latency_ms=latency_ms,
            reasoning_content=reasoning,
        )

    def embeddings(
        self,
        inputs: str | Sequence[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> EmbeddingResponse:
        if isinstance(inputs, str):
            if not inputs:
                raise ValueError("embedding input must not be empty")
            api_input: str | list[str] = inputs
        else:
            api_input = list(inputs)
            if not api_input or any(not isinstance(item, str) or not item for item in api_input):
                raise ValueError("embedding inputs must contain non-empty strings")
        if dimensions is not None and dimensions <= 0:
            raise ValueError("dimensions must be greater than zero")

        selected_model = model or self.embedding_model
        payload: dict[str, Any] = {"model": selected_model, "input": api_input}
        if dimensions is not None:
            payload["dimensions"] = dimensions
        started = time.perf_counter()
        body, response = self._chat_http.request_json_with_response(
            "POST", "embeddings", json=payload
        )
        latency_ms = (time.perf_counter() - started) * 1000
        data = body.get("data")
        if not isinstance(data, list):
            raise _api_shape_error("embedding", body, "missing data array")

        ordered: list[tuple[int, tuple[float, ...]]] = []
        for fallback_index, item in enumerate(data):
            if not isinstance(item, Mapping) or not isinstance(item.get("embedding"), list):
                raise _api_shape_error("embedding", body, "invalid embedding item")
            try:
                vector = tuple(float(value) for value in item["embedding"])
                index = int(item.get("index", fallback_index))
            except (TypeError, ValueError) as exc:
                raise _api_shape_error("embedding", body, "non-numeric embedding data") from exc
            ordered.append((index, vector))
        ordered.sort(key=lambda pair: pair[0])
        expected_count = 1 if isinstance(api_input, str) else len(api_input)
        if [index for index, _ in ordered] != list(range(expected_count)):
            raise _api_shape_error(
                "embedding", body, "embedding indexes do not match the request inputs"
            )
        vector_lengths = {len(vector) for _, vector in ordered}
        if not vector_lengths or 0 in vector_lengths or len(vector_lengths) != 1:
            raise _api_shape_error("embedding", body, "embedding vectors have invalid dimensions")
        if dimensions is not None and vector_lengths != {dimensions}:
            raise _api_shape_error(
                "embedding", body, f"service did not return the requested {dimensions} dimensions"
            )

        return EmbeddingResponse(
            embeddings=tuple(vector for _, vector in ordered),
            usage=_usage(body.get("usage")),
            request_id=_request_id(body, response),
            model=str(body.get("model") or selected_model),
            latency_ms=latency_ms,
        )

    # Singular spelling is convenient for one-off health/integration tests.
    def embedding(self, text: str, **kwargs: Any) -> EmbeddingResponse:
        return self.embeddings(text, **kwargs)

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        model: str | None = None,
        top_n: int | None = None,
        instruct: str | None = None,
    ) -> RerankResponse:
        candidates = list(documents)
        if not query:
            raise ValueError("rerank query must not be empty")
        if not candidates or any(not isinstance(item, str) or not item for item in candidates):
            raise ValueError("rerank documents must contain non-empty strings")
        if len(candidates) > 500:
            raise ValueError("qwen3-rerank accepts at most 500 documents per request")
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n must be greater than zero")

        selected_model = model or self.rerank_model
        payload: dict[str, Any] = {
            "model": selected_model,
            "query": query,
            "documents": candidates,
            "top_n": min(top_n or len(candidates), len(candidates)),
        }
        if instruct:
            payload["instruct"] = instruct
        started = time.perf_counter()
        body, response = self._rerank_http.request_json_with_response(
            "POST", "reranks", json=payload
        )
        latency_ms = (time.perf_counter() - started) * 1000
        items = body.get("results")
        if not isinstance(items, list):
            raise _api_shape_error("rerank", body, "missing results array")

        results: list[RerankResult] = []
        seen: set[int] = set()
        for item in items:
            if not isinstance(item, Mapping):
                raise _api_shape_error("rerank", body, "invalid result item")
            try:
                index = int(item["index"])
                score = float(item["relevance_score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise _api_shape_error("rerank", body, "invalid index or relevance score") from exc
            if index < 0 or index >= len(candidates) or index in seen:
                raise _api_shape_error("rerank", body, f"invalid or duplicate document index {index}")
            if not 0.0 <= score <= 1.0:
                raise _api_shape_error("rerank", body, f"relevance score is outside [0, 1]: {score}")
            seen.add(index)
            results.append(
                RerankResult(index=index, relevance_score=score, document=candidates[index])
            )
        if len(results) != payload["top_n"]:
            raise _api_shape_error(
                "rerank", body, "result count does not match the requested top_n"
            )

        return RerankResponse(
            results=tuple(results),
            usage=_usage(body.get("usage")),
            request_id=_request_id(body, response),
            model=str(body.get("model") or selected_model),
            latency_ms=latency_ms,
        )
