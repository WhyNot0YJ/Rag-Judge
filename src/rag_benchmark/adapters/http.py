"""Small synchronous HTTP layer shared by the public API adapters.

The project deliberately uses HTTP instead of importing either upstream's
implementation packages.  This module centralises the operational behaviour
that must be identical for every paid/external call: a finite timeout, finite
exponential backoff, and retries only for transient failures.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from rag_benchmark.retry import RetryPolicy, retry_call

_TRANSIENT_STATUS_CODES = {408, 425, 429}
_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")


class HTTPRequestError(RuntimeError):
    """A sanitised HTTP error suitable for persisted failure reports."""

    def __init__(
        self,
        message: str,
        *,
        method: str,
        url: str,
        status_code: int | None = None,
        retryable: bool = False,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.method = method
        self.url = url
        self.status_code = status_code
        self.retryable = retryable
        self.response_body = response_body


class InvalidJSONResponse(HTTPRequestError):
    """Raised when a successful endpoint unexpectedly returns non-JSON data."""


def _is_transient_status(status_code: int) -> bool:
    return status_code in _TRANSIENT_STATUS_CODES or 500 <= status_code <= 599


def _response_excerpt(response: httpx.Response, limit: int = 1000) -> str:
    """Return a bounded body excerpt without ever including request headers."""

    try:
        value = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        text = response.text
    else:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    authorization = response.request.headers.get("authorization", "")
    if authorization:
        _, _, credential = authorization.partition(" ")
        if credential:
            text = text.replace(credential, "[REDACTED]")
    text = _KEY_PATTERN.sub("sk-[REDACTED]", text)
    return text[:limit]


class SyncHTTPClient:
    """`httpx` wrapper with deterministic, injectable retry behaviour.

    ``max_retries`` in :class:`RetryPolicy` is the number of retries after the
    initial attempt, so every operation remains bounded.  A supplied
    ``httpx.Client`` is not closed by this wrapper because its lifecycle belongs
    to the caller (which is particularly useful for ``MockTransport`` tests).
    """

    def __init__(
        self,
        *,
        base_url: str,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 60.0,
        retry_policy: RetryPolicy | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        parsed_base = httpx.URL(base_url)
        if parsed_base.scheme not in {"http", "https"} or not parsed_base.host:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        self.base_url = base_url.rstrip("/") + "/"
        self.retry_policy = retry_policy or RetryPolicy()
        self._sleep = sleep
        self._owns_client = client is None
        if client is None:
            self._client = httpx.Client(
                base_url=self.base_url,
                headers=dict(headers or {}),
                timeout=httpx.Timeout(timeout_seconds),
                limits=httpx.Limits(max_keepalive_connections=20, keepalive_expiry=60.0),
            )
        else:
            self._client = client
            if headers:
                self._client.headers.update(headers)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> SyncHTTPClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        method_upper = method.upper()
        relative_path = path.lstrip("/")

        def operation() -> httpx.Response:
            try:
                response = self._client.request(method_upper, relative_path, **kwargs)
            except httpx.RequestError as exc:
                # Do not stringify the request headers: they contain bearer keys.
                try:
                    request_url = str(exc.request.url)
                except RuntimeError:
                    request_url = self.base_url + relative_path
                raise HTTPRequestError(
                    f"{method_upper} {request_url} failed: {type(exc).__name__}",
                    method=method_upper,
                    url=request_url,
                    retryable=True,
                ) from exc

            if response.is_error:
                status = response.status_code
                excerpt = _response_excerpt(response)
                raise HTTPRequestError(
                    f"{method_upper} {response.request.url} returned HTTP {status}: {excerpt}",
                    method=method_upper,
                    url=str(response.request.url),
                    status_code=status,
                    retryable=_is_transient_status(status),
                    response_body=excerpt,
                )
            return response

        return retry_call(
            operation,
            policy=self.retry_policy,
            retry_if=lambda exc: isinstance(exc, HTTPRequestError) and exc.retryable,
            sleep=self._sleep,
        )

    def request_json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        value, _ = self.request_json_with_response(method, path, **kwargs)
        return value

    def request_json_with_response(
        self, method: str, path: str, **kwargs: Any
    ) -> tuple[dict[str, Any], httpx.Response]:
        response = self.request(method, path, **kwargs)
        try:
            value = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise InvalidJSONResponse(
                f"{method.upper()} {response.request.url} returned invalid JSON",
                method=method.upper(),
                url=str(response.request.url),
                status_code=response.status_code,
                response_body=_response_excerpt(response),
            ) from exc
        if not isinstance(value, dict):
            raise InvalidJSONResponse(
                f"{method.upper()} {response.request.url} returned a non-object JSON value",
                method=method.upper(),
                url=str(response.request.url),
                status_code=response.status_code,
                response_body=_response_excerpt(response),
            )
        return value, response


# More concise alias used by adapters and retained as part of the public API.
HTTPClient = SyncHTTPClient
