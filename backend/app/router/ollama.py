"""Minimal Ollama HTTP client (JSON chat + token streaming) with short availability caching."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

import httpx

from app.config import get_settings


class LLMUnavailable(Exception):
    """Ollama is not reachable, the model is missing, or the call timed out."""


_avail_cache: dict[str, tuple[float, bool, str]] = {}


def check_available(force: bool = False) -> tuple[bool, str]:
    """(available, reason). Cached for 10 s so a missing Ollama does not slow every request."""
    s = get_settings()
    key = f"{s.ollama_url}|{s.ollama_model}"
    now = time.monotonic()
    if not force and key in _avail_cache and now - _avail_cache[key][0] < 10:
        return _avail_cache[key][1], _avail_cache[key][2]
    try:
        r = httpx.get(f"{s.ollama_url}/api/tags", timeout=2.0)
        r.raise_for_status()
        names = {m.get("name", "") for m in r.json().get("models", [])}
        want = s.ollama_model
        ok = want in names or f"{want}:latest" in names
        reason = "" if ok else f"model '{want}' is not pulled (run: ollama pull {want})"
    except Exception as exc:
        ok, reason = False, f"Ollama not reachable at {s.ollama_url} ({type(exc).__name__})"
    _avail_cache[key] = (now, ok, reason)
    return ok, reason


def reset_availability_cache() -> None:
    _avail_cache.clear()


def chat_json(messages: list[dict[str, str]], timeout: float | None = None) -> str:
    """One non-streaming chat call constrained to JSON output; returns the raw message content."""
    s = get_settings()
    body = {
        "model": s.ollama_model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "keep_alive": "30m",
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 256},
    }
    try:
        r = httpx.post(f"{s.ollama_url}/api/chat", json=body, timeout=timeout or s.ollama_timeout_s)
        r.raise_for_status()
        return str(r.json()["message"]["content"])
    except Exception as exc:
        reset_availability_cache()
        raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc


def chat_stream(
    messages: list[dict[str, str]], timeout: float | None = None, temperature: float = 0.1
) -> Iterator[str]:
    """Stream answer tokens."""
    s = get_settings()
    body: dict[str, Any] = {
        "model": s.ollama_model,
        "messages": messages,
        "stream": True,
        "keep_alive": "30m",
        "options": {"temperature": temperature, "num_ctx": 4096},
    }
    try:
        with httpx.stream(
            "POST", f"{s.ollama_url}/api/chat", json=body, timeout=timeout or s.ollama_timeout_s
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                tok = chunk.get("message", {}).get("content", "")
                if tok:
                    yield tok
                if chunk.get("done"):
                    break
    except Exception as exc:
        reset_availability_cache()
        raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc


def warm_up() -> bool:
    """Load the LLM into memory (used at start-up in demo mode). Never raises."""
    ok, _ = check_available(force=True)
    if not ok:
        return False
    try:
        chat_json([{"role": "user", "content": 'Reply with {"ok": true}'}])
        return True
    except LLMUnavailable:
        return False
