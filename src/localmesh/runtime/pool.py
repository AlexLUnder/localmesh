"""Memory-budget-enforcing ModelPoolManager with LRU hot-swapping."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Optional

import httpx
from pydantic import BaseModel, Field

from localmesh.hardware.profiler import HardwareProfile
from localmesh.registry.catalog import ModelSpec
from localmesh.runtime.backend import GenerationResult, InferenceBackend, TokenCallback


class SwapEvent(BaseModel):
    """Record of a model load/eviction event for telemetry and benchmarking."""

    loaded_model_id: str
    evicted_model_ids: list[str] = Field(default_factory=list)
    load_time_ms: float = Field(ge=0.0)
    memory_used_after_gb: float = Field(ge=0.0)


class PoolStats(BaseModel):
    """Aggregate memory and swap statistics for a pool session."""

    loaded_model_ids: list[str]
    used_memory_gb: float
    peak_memory_gb: float
    memory_budget_gb: float
    swap_count: int
    total_swap_time_ms: float
    events: list[SwapEvent]


class _PoolEntry:
    def __init__(self, model: ModelSpec, memory_gb: float) -> None:
        self.model = model
        self.memory_gb = memory_gb


class ModelPoolManager:
    """Keeps specialist models within the device's safe RAM/VRAM budget via LRU hot-swapping."""

    def __init__(
        self,
        backend: InferenceBackend,
        profile: HardwareProfile,
        *,
        max_concurrent_models: Optional[int] = None,
    ) -> None:
        self.backend = backend
        self.profile = profile
        self.memory_budget_gb = profile.safe_memory_budget_gb
        self.max_concurrent_models = max_concurrent_models or profile.recommended_max_concurrent_models

        self._loaded: OrderedDict[str, _PoolEntry] = OrderedDict()
        self._used_memory_gb: float = 0.0
        self._peak_memory_gb: float = 0.0
        self._swap_events: list[SwapEvent] = []

    def _evict_stale(self, model_id: str) -> None:
        """Drop a stale/crashed model entry from pool accounting and unload backend state."""
        stale = self._loaded.pop(model_id, None)
        if stale is not None:
            self._used_memory_gb = round(max(0.0, self._used_memory_gb - stale.memory_gb), 3)
        self.backend.unload(model_id)

    def acquire(self, model: ModelSpec) -> tuple[bool, float]:
        """Ensure `model` is loaded, evicting older models if needed.

        Returns:
            (was_loaded_now, load_time_ms)
        """
        if model.id in self._loaded:
            if self.backend.is_loaded(model.id):
                self._loaded.move_to_end(model.id)
                return False, 0.0
            self._evict_stale(model.id)

        needed_gb = model.estimated_memory_gb(self.profile.use_gpu)
        evicted: list[str] = []

        while self._loaded and (
            len(self._loaded) >= self.max_concurrent_models
            or (self._used_memory_gb + needed_gb) > self.memory_budget_gb
        ):
            oldest_id, oldest_entry = self._loaded.popitem(last=False)
            self.backend.unload(oldest_id)
            self._used_memory_gb = round(max(0.0, self._used_memory_gb - oldest_entry.memory_gb), 3)
            evicted.append(oldest_id)

        load_ms = self.backend.load(model, self.profile)
        self._loaded[model.id] = _PoolEntry(model=model, memory_gb=needed_gb)
        self._used_memory_gb = round(self._used_memory_gb + needed_gb, 3)
        self._peak_memory_gb = max(self._peak_memory_gb, self._used_memory_gb)

        self._swap_events.append(
            SwapEvent(
                loaded_model_id=model.id,
                evicted_model_ids=evicted,
                load_time_ms=load_ms,
                memory_used_after_gb=self._used_memory_gb,
            )
        )
        return True, load_ms

    def generate(
        self,
        model: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        on_token: Optional[TokenCallback] = None,
        cancel_event: Optional[threading.Event] = None,
        images: Optional[list[str]] = None,
    ) -> tuple[GenerationResult, float]:
        """Acquire the model (hot-swapping if necessary) and run inference."""
        _, load_ms = self.acquire(model)
        kwargs: dict = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "on_token": on_token,
            "cancel_event": cancel_event,
        }
        if images:
            kwargs["images"] = images
        try:
            result = self.backend.generate(
                model,
                system_prompt,
                user_prompt,
                **kwargs,
            )
        except (httpx.ConnectError, httpx.RemoteProtocolError, ConnectionRefusedError):
            if cancel_event is not None and cancel_event.is_set():
                raise
            self._evict_stale(model.id)
            _, retry_load_ms = self.acquire(model)
            load_ms = round(load_ms + retry_load_ms, 2)
            result = self.backend.generate(
                model,
                system_prompt,
                user_prompt,
                **kwargs,
            )
        return result, load_ms

    def stats(self) -> PoolStats:
        return PoolStats(
            loaded_model_ids=list(self._loaded.keys()),
            used_memory_gb=round(self._used_memory_gb, 2),
            peak_memory_gb=round(self._peak_memory_gb, 2),
            memory_budget_gb=self.memory_budget_gb,
            swap_count=len(self._swap_events),
            total_swap_time_ms=round(sum(e.load_time_ms for e in self._swap_events), 2),
            events=list(self._swap_events),
        )

    def unload_all(self) -> None:
        for model_id in list(self._loaded.keys()):
            self.backend.unload(model_id)
        self._loaded.clear()
        self._used_memory_gb = 0.0

    def close(self) -> None:
        self.unload_all()
        self.backend.close()

    def __enter__(self) -> ModelPoolManager:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
