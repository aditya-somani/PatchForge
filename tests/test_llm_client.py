"""Unit tests for the Groq circular round-robin API key pool."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from task_factory.llm_client import (
    GroqKeyPool,
    GroqPoolError,
    GroqPoolExhaustedError,
    parse_api_keys,
)


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://api.groq.com/openai/v1/chat/completions",
        code=code,
        msg="error",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b"{}"),
    )


def test_parse_api_keys_handles_spaces_and_empties() -> None:
    assert parse_api_keys(" gsk_1 , , gsk_2,gsk_3 ") == ["gsk_1", "gsk_2", "gsk_3"]
    assert parse_api_keys("") == []
    assert parse_api_keys(None) == []


def test_pool_loads_comma_separated_keys_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEYS", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text('GROQ_API_KEYS="gsk_a, gsk_b, gsk_c"\n', encoding="utf-8")

    pool = GroqKeyPool(dotenv_path=env_file)
    assert pool.size == 3
    assert [pool.next_key(), pool.next_key(), pool.next_key(), pool.next_key()] == [
        "gsk_a",
        "gsk_b",
        "gsk_c",
        "gsk_a",
    ]


def test_pool_fails_over_on_429_and_rotates_circularly() -> None:
    used_keys: list[str] = []

    def fake_transport(url: str, payload: dict[str, Any], api_key: str, timeout: int) -> dict[str, Any]:
        used_keys.append(api_key)
        if api_key == "k1":
            raise _http_error(429)
        return {"choices": [{"message": {"content": f"ok from {api_key}"}}]}

    pool = GroqKeyPool(api_keys=["k1", "k2", "k3"], transport=fake_transport)

    # First call hits k1 (429) -> automatically fails over to k2
    res1 = pool.chat_completion([{"role": "user", "content": "hi"}])
    assert res1 == "ok from k2"

    # Next call continues circularly to k3
    res2 = pool.chat_completion([{"role": "user", "content": "hi again"}])
    assert res2 == "ok from k3"
    assert used_keys == ["k1", "k2", "k3"]


def test_pool_raises_when_all_keys_exhausted() -> None:
    def always_429(url: str, payload: dict[str, Any], api_key: str, timeout: int) -> dict[str, Any]:
        raise _http_error(429)

    pool = GroqKeyPool(api_keys=["k1", "k2"], transport=always_429)
    with pytest.raises(GroqPoolExhaustedError, match="All 2 Groq API key"):
        pool.chat_completion([{"role": "user", "content": "hi"}])


def test_pool_requires_at_least_one_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEYS", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(GroqPoolError, match="No Groq API keys found"):
        GroqKeyPool(dotenv_path=tmp_path / "missing.env")
