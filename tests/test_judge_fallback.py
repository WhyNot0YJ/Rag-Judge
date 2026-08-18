"""Tests for the automatic judge fallback helpers in run_all."""

from __future__ import annotations

import httpx

from rag_benchmark.run_all import QUOTA_ERROR_SIGNATURES, _is_quota_failure, _judge_fallback_chain


def test_quota_signature_detected_in_direct_message() -> None:
    exc = RuntimeError(
        "HTTPRequestError: 403 Free quota exhausted for model. AllocationQuota.FreeTierOnly"
    )
    assert _is_quota_failure(exc)


def test_quota_signature_detected_through_cause_chain() -> None:
    inner = RuntimeError("code: AllocationQuota.FreeTierOnly, message: free quota used up")
    outer = RuntimeError("RAGChecker worker exited with status 1: see stderr")
    outer.__cause__ = inner
    assert _is_quota_failure(outer)


def test_arrearage_signature_detected() -> None:
    assert _is_quota_failure(RuntimeError("code: Arrearage, please recharge"))


def test_non_billing_errors_do_not_match() -> None:
    assert not _is_quota_failure(RuntimeError("connection reset by peer"))
    assert not _is_quota_failure(httpx.ReadTimeout("timed out"))
    assert not _is_quota_failure(RuntimeError("Throttling.RateQuota: request too fast"))


def test_cyclic_exception_chain_terminates() -> None:
    first = RuntimeError("AllocationQuota")  # ensure search would loop if unguarded
    second = RuntimeError("RAGChecker worker exited with status 1")
    first.__context__ = second
    second.__context__ = first
    assert _is_quota_failure(first)

    third = RuntimeError("ordinary failure")
    fourth = RuntimeError("another failure")
    third.__context__ = fourth
    fourth.__context__ = third
    assert not _is_quota_failure(third)


def test_fallback_chain_reads_env_in_order(monkeypatch) -> None:
    monkeypatch.setenv("JUDGE_MODEL", "qwen3.8-max")
    monkeypatch.delenv("JUDGE_FALLBACK_MODELS", raising=False)
    assert _judge_fallback_chain() == ["qwen3.8-max"]

    monkeypatch.setenv("JUDGE_FALLBACK_MODELS", "glm-5.2, deepseek-v4-pro ,,deepseek-v4-pro-0813")
    assert _judge_fallback_chain() == [
        "qwen3.8-max",
        "glm-5.2",
        "deepseek-v4-pro",
        "deepseek-v4-pro-0813",
    ]


def test_fallback_chain_deduplicates_and_drops_empties(monkeypatch) -> None:
    monkeypatch.setenv("JUDGE_MODEL", "glm-5.2")
    monkeypatch.setenv("JUDGE_FALLBACK_MODELS", "glm-5.2,,qwen3.8-max,glm-5.2")
    assert _judge_fallback_chain() == ["glm-5.2", "qwen3.8-max"]


def test_quota_signatures_are_the_billing_ones() -> None:
    assert QUOTA_ERROR_SIGNATURES == ("AllocationQuota", "Arrearage")
