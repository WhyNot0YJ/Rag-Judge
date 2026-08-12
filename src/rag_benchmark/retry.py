from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 4
    initial_seconds: float = 1.0
    max_seconds: float = 16.0
    jitter_ratio: float = 0.1

    def delay(self, retry_number: int) -> float:
        base = min(self.max_seconds, self.initial_seconds * (2 ** max(0, retry_number - 1)))
        jitter = base * self.jitter_ratio
        return max(0.0, base + random.uniform(-jitter, jitter))


def retry_call(
    operation: Callable[[], T],
    *,
    policy: RetryPolicy,
    retry_if: Callable[[BaseException], bool],
    on_retry: Callable[[BaseException, int, float], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    retry_number = 0
    while True:
        try:
            return operation()
        except BaseException as exc:
            if not retry_if(exc) or retry_number >= policy.max_retries:
                raise
            retry_number += 1
            delay = policy.delay(retry_number)
            if on_retry:
                on_retry(exc, retry_number, delay)
            sleep(delay)
