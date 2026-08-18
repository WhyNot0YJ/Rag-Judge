"""Minimal chat-client protocol shared by the generator adapters.

``BenchmarkRunner`` only needs a synchronous ``.chat()`` and ``.close()`` from
the generator backend.  Both the DashScope (Bailian) client and the local
Ollama client satisfy this structural protocol, which keeps provider switching
a configuration concern (``generator_provider``) instead of a runner code
change.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from rag_benchmark.adapters.bailian import ChatResponse


class ChatClient(Protocol):
    """Structural interface consumed by ``BenchmarkRunner`` for generation."""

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
    ) -> ChatResponse: ...

    def close(self) -> None: ...
