"""Lazy, thread-safe model loading with status and latency bookkeeping.

Models are loaded once on first use (or at start-up warm-up in demo mode) and cached.
Each registered model knows how to *probe* for fine-tuned weights in ``models/`` so the UI can
show a "fine-tuned" or "pretrained" badge without loading anything.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.core.device import resolved_profile, torch_device
from app.core.logging import get_logger

log = get_logger("models")


@dataclass
class LoadedModel:
    """What a loader returns: the live object plus provenance."""

    obj: Any
    name: str
    version: str
    finetuned: bool
    device: str = "cpu"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelSpec:
    key: str
    label: str
    task: str
    loader: Callable[[], LoadedModel]
    # returns (finetuned_weights_present, human description of expected path)
    probe: Callable[[], tuple[bool, str]]


@dataclass
class _State:
    loaded: LoadedModel | None = None
    error: str | None = None
    load_ms: float = 0.0
    calls: int = 0
    total_ms: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


class ModelManager:
    def __init__(self) -> None:
        self._specs: dict[str, ModelSpec] = {}
        self._state: dict[str, _State] = {}

    # -- registration -------------------------------------------------------
    def register(self, spec: ModelSpec) -> None:
        self._specs[spec.key] = spec
        self._state.setdefault(spec.key, _State())

    def has(self, key: str) -> bool:
        return key in self._specs

    # -- loading ------------------------------------------------------------
    def get(self, key: str) -> LoadedModel:
        spec = self._specs[key]
        st = self._state[key]
        if st.loaded is not None:
            return st.loaded
        with st.lock:
            if st.loaded is not None:
                return st.loaded
            t0 = time.perf_counter()
            try:
                log.info("loading model", extra={"model": key})
                st.loaded = spec.loader()
                st.error = None
            except Exception as exc:  # surface a clear message, never crash the app
                st.error = f"{type(exc).__name__}: {exc}"
                log.error("model load failed", extra={"model": key, "error": st.error})
                raise
            finally:
                st.load_ms = (time.perf_counter() - t0) * 1000
            log.info(
                "model loaded",
                extra={"model": key, "ms": round(st.load_ms), "finetuned": st.loaded.finetuned},
            )
            return st.loaded

    def record(self, key: str, latency_ms: float) -> None:
        st = self._state.get(key)
        if st is None:  # tool used without registration (e.g. in unit tests)
            return
        st.calls += 1
        st.total_ms += latency_ms

    def unload(self, key: str) -> None:
        st = self._state[key]
        with st.lock:
            st.loaded = None

    def warm_up(self, keys: list[str] | None = None) -> dict[str, str]:
        """Load models eagerly; returns key -> 'ok' or the error message."""
        out: dict[str, str] = {}
        for key in keys or list(self._specs):
            try:
                self.get(key)
                out[key] = "ok"
            except Exception as exc:
                out[key] = f"{type(exc).__name__}: {exc}"
        return out

    # -- status -------------------------------------------------------------
    def status(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key, spec in self._specs.items():
            st = self._state[key]
            present, where = spec.probe()
            loaded = st.loaded
            finetuned = loaded.finetuned if loaded else present
            rows.append(
                {
                    "key": key,
                    "label": spec.label,
                    "task": spec.task,
                    "loaded": loaded is not None,
                    "device": loaded.device if loaded else torch_device(),
                    "profile": resolved_profile(),
                    "weights": "fine-tuned" if finetuned else "pretrained",
                    "finetuned": finetuned,
                    "finetuned_path": where,
                    "model_name": loaded.name if loaded else None,
                    "model_version": loaded.version if loaded else None,
                    "load_ms": round(st.load_ms, 1) if loaded else None,
                    "calls": st.calls,
                    "avg_latency_ms": round(st.total_ms / st.calls, 1) if st.calls else None,
                    "error": st.error,
                }
            )
        return rows


_manager: ModelManager | None = None


def get_model_manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager


def reset_model_manager() -> None:
    global _manager
    _manager = None
