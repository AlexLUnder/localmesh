"""Memory-budget-enforcing ModelPoolManager with LRU hot-swapping."""

from __future__ import annotations

import collections

from collections import OrderedDict
from contextlib import contextmanager
import threading
import time
from typing import Callable, Iterator, Optional, Protocol

import httpx
from pydantic import BaseModel, Field

from localmesh.hardware.profiler import HardwareProfile
from localmesh.registry.catalog import ModelSpec
from localmesh.runtime.backend import GenerationResult, InferenceBackend, TokenCallback


class GpuGate(Protocol):
    """The GPU governor's hook (api._GovernorGate): a generation holds a lease on its service for its whole run."""

    def acquire(self, model: ModelSpec) -> bool: ...  # True when it took a lease for the model's service
    def release(self, model_id: str) -> None: ...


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
    def __init__(self, model: ModelSpec, memory_gb: float, key: str = "") -> None:
        self.model = model
        self.memory_gb = memory_gb
        # Weights identity: entries with the same key share one loaded instance (and its memory).
        self.key = key or model.id


class ModelPoolManager:
    """Keeps specialist models within the device's safe RAM/VRAM budget via LRU hot-swapping.

    Thread-safe: API handlers, MCP calls and mesh peers may generate concurrently. A model that is
    serving a request (``in_use`` > 0) is never evicted; a request that needs its memory waits until it
    is released. ``unload_all`` unloads idle models immediately and busy ones as soon as they finish.
    """

    #: Max seconds a request waits for busy models to free memory before giving up.
    wait_timeout_s: float = 900.0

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
        self._swap_events: "collections.deque[SwapEvent]" = collections.deque(maxlen=200)  # recent loads only
        self._swap_count = 0
        self._swap_ms_total = 0.0
        self._last_stats: Optional[PoolStats] = None
        self._cond = threading.Condition(threading.RLock())
        self._in_use: dict[str, int] = {}
        self._pending_unload: set[str] = set()
        #: called with one dict per generation (success or failure); see storage.metrics.MetricsStore.record
        self.on_generation: Optional[Callable[..., None]] = None
        #: GPU governor gate (serve --gpu-governor), else None
        self.gpu_gate: Optional[GpuGate] = None
        #: the model that really answers for one asked for (the owner's alternate chat model), else None
        self.substitute: Optional[Callable[[ModelSpec, bool], ModelSpec]] = None
        #: a substituted model could not be brought up (e.g. a chat's own model whose server does not start): True
        #: means "asked for again" (substitute picks the fallback), False lets the error through
        self.substitute_failed: Optional[Callable[[ModelSpec, BaseException], bool]] = None
        # per-server request queue: weights key -> requests running / tickets waiting (FIFO)
        self._running: dict[str, int] = {}
        self._waiting: dict[str, list[object]] = {}

    def _report(self, model: ModelSpec, load_ms: float, wait_ms: float, *, result: Optional[GenerationResult] = None, ok: bool = True,
                error: str = "", total_ms: float = 0.0) -> None:
        hook = self.on_generation
        if hook is None:
            return
        try:
            external = bool(getattr(self.backend, "serves_externally", lambda m: False)(model))
            hook(
                model_id=model.id,
                role=model.role.value,
                source="external" if external else "local",
                prompt_tokens=result.prompt_tokens if result else 0,
                completion_tokens=result.completion_tokens if result else 0,
                ttft_ms=result.ttft_ms if result else 0.0,
                total_ms=result.total_time_ms if result else total_ms,
                tokens_per_second=result.tokens_per_second if result else 0.0,
                load_ms=load_ms,
                wait_ms=wait_ms,
                ok=ok,
                error=error,
            )
        except Exception:
            pass  # metrics must never break a generation

    def _key(self, model: ModelSpec) -> str:
        try:
            return str(self.backend.weights_key(model))
        except Exception:
            return model.id

    def _drop_entry(self, model_id: str) -> None:
        """Remove a pool entry and unload it from the backend, keeping shared-weights memory accounting right.

        If another role still uses the same weights, the memory charge moves to that sibling instead of
        being released (the backend keeps the shared server running).
        """
        entry = self._loaded.pop(model_id, None)
        self.backend.unload(model_id)
        self._pending_unload.discard(model_id)
        if entry is None:
            return
        sibling = next((e for e in self._loaded.values() if e.key == entry.key), None)
        if sibling is not None:
            sibling.memory_gb = max(sibling.memory_gb, entry.memory_gb)
        else:
            self._used_memory_gb = round(max(0.0, self._used_memory_gb - entry.memory_gb), 3)

    def _key_in_use(self, key: str) -> bool:
        return any(self._in_use.get(mid, 0) and e.key == key for mid, e in self._loaded.items())

    def _evict_stale(self, model_id: str) -> None:
        """Drop a stale/crashed model entry from pool accounting and unload backend state."""
        with self._cond:
            self._drop_entry(model_id)
            self._cond.notify_all()

    def _needs_room(self, needed_gb: float) -> bool:
        distinct_weights = len({e.key for e in self._loaded.values()})
        return bool(self._loaded) and (
            distinct_weights >= self.max_concurrent_models
            or (self._used_memory_gb + needed_gb) > self.memory_budget_gb
        )

    def _evict_one_idle(self) -> Optional[str]:
        for model_id, entry in list(self._loaded.items()):  # oldest first (LRU)
            # Skip idle aliases whose weights a busy sibling is using: unloading them frees nothing.
            if self._in_use.get(model_id, 0) == 0 and not self._key_in_use(entry.key):
                self._drop_entry(model_id)
                return model_id
        return None

    def _acquire_locked(self, model: ModelSpec) -> tuple[bool, float]:
        if model.id in self._loaded:
            if self.backend.is_loaded(model.id):
                self._loaded.move_to_end(model.id)
                self._pending_unload.discard(model.id)
                return False, 0.0
            if self._in_use.get(model.id, 0) == 0:
                self._evict_stale(model.id)
            else:
                # Another request is using a server that just died: drop the entry, we reload below.
                self._drop_entry(model.id)

        key = self._key(model)
        if any(e.key == key for e in self._loaded.values()):
            # Same weights already resident for another role: share them (no eviction, no load time).
            load_ms = self.backend.load(model, self.profile)
            self._loaded[model.id] = _PoolEntry(model=model, memory_gb=0.0, key=key)
            return False, load_ms

        serves_externally = getattr(self.backend, "serves_externally", None)
        if callable(serves_externally) and serves_externally(model):
            # Another service keeps this model in its own VRAM: nothing to evict, nothing to account for.
            load_ms = self.backend.load(model, self.profile)
            self._loaded[model.id] = _PoolEntry(model=model, memory_gb=0.0, key=key)
            return False, load_ms

        needed_gb = model.estimated_memory_gb(self.profile.use_gpu)
        evicted: list[str] = []
        deadline = time.monotonic() + self.wait_timeout_s

        while self._needs_room(needed_gb):
            victim = self._evict_one_idle()
            if victim is not None:
                evicted.append(victim)
                continue
            # Everything loaded is serving another request: wait for a release instead of killing it.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for busy models to free memory for '{model.id}' "
                    f"(in use: {', '.join(k for k, v in self._in_use.items() if v)})."
                )
            self._cond.wait(timeout=min(remaining, 5.0))
            if model.id in self._loaded and self.backend.is_loaded(model.id):
                self._loaded.move_to_end(model.id)
                return False, 0.0

        load_ms = self.backend.load(model, self.profile)
        self._loaded[model.id] = _PoolEntry(model=model, memory_gb=needed_gb, key=key)
        self._used_memory_gb = round(self._used_memory_gb + needed_gb, 3)
        self._peak_memory_gb = max(self._peak_memory_gb, self._used_memory_gb)

        self._swap_count += 1
        self._swap_ms_total += load_ms
        self._swap_events.append(
            SwapEvent(
                loaded_model_id=model.id,
                evicted_model_ids=evicted,
                load_time_ms=load_ms,
                memory_used_after_gb=self._used_memory_gb,
            )
        )
        return True, load_ms

    def acquire(self, model: ModelSpec) -> tuple[bool, float]:
        """Ensure `model` is loaded, evicting idle older models if needed.

        Returns:
            (was_loaded_now, load_time_ms)
        """
        with self._cond:
            return self._acquire_locked(model)

    def _checkout(self, model: ModelSpec) -> float:
        # the GPU governor (serve --gpu-governor) first makes sure the model's service holds the card
        gate = self.gpu_gate
        gated = bool(gate is not None and gate.acquire(model))
        try:
            with self._cond:
                _, load_ms = self._acquire_locked(model)
                self._in_use[model.id] = self._in_use.get(model.id, 0) + 1
                return load_ms
        except BaseException:
            if gated and gate is not None:
                gate.release(model.id)
            raise

    def _release(self, model_id: str) -> None:
        with self._cond:
            left = max(0, self._in_use.get(model_id, 0) - 1)
            if left:
                self._in_use[model_id] = left
            else:
                self._in_use.pop(model_id, None)
                if model_id in self._pending_unload:
                    self._drop_entry(model_id)
            self._cond.notify_all()
        if self.gpu_gate is not None:
            self.gpu_gate.release(model_id)

    @contextmanager
    def slot(
        self,
        model: ModelSpec,
        *,
        cancel_event: Optional[threading.Event] = None,
        on_queue: Optional[Callable[[int], None]] = None,
    ) -> Iterator[bool]:
        """Take one of the server's parallel slots for a request, waiting in FIFO order when all are busy.

        `on_queue(ahead)` is called while waiting, whenever the number of requests ahead changes. Yields
        False when the wait was cancelled (the caller must not generate). Servers with unknown capacity are
        not limited. Call with the model already loaded (inside generate / lease)."""
        try:
            capacity = self.backend.slot_capacity(model)
        except Exception:
            capacity = None
        if not capacity:
            yield True
            return
        key = self._key(model)
        ticket = object()
        got = False
        with self._cond:
            queue = self._waiting.setdefault(key, [])
            queue.append(ticket)
            last_ahead = -1
            try:
                while True:
                    ahead = queue.index(ticket)
                    if ahead == 0 and self._running.get(key, 0) < capacity:
                        got = True
                        break
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    shown = ahead + max(0, self._running.get(key, 0) - capacity + 1)
                    if on_queue is not None and shown != last_ahead:
                        last_ahead = shown
                        try:
                            on_queue(shown)
                        except Exception:
                            pass
                    self._cond.wait(timeout=0.5)
            finally:
                queue.remove(ticket)
                if not queue:
                    self._waiting.pop(key, None)
                if got:
                    self._running[key] = self._running.get(key, 0) + 1
                self._cond.notify_all()
        if got and last_ahead > 0 and on_queue is not None:
            try:
                on_queue(0)  # its turn: the caller clears the "queued" label
            except Exception:
                pass
        try:
            yield got
        finally:
            if got:
                with self._cond:
                    left = self._running.get(key, 0) - 1
                    if left > 0:
                        self._running[key] = left
                    else:
                        self._running.pop(key, None)
                    self._cond.notify_all()

    def queue_depth(self) -> dict[str, dict[str, int]]:
        """Requests running / waiting per server (weights key), for status endpoints."""
        with self._cond:
            keys = set(self._running) | set(self._waiting)
            return {k: {"running": self._running.get(k, 0), "waiting": len(self._waiting.get(k, []))} for k in keys}

    @contextmanager
    def lease(self, model: ModelSpec) -> Iterator[float]:
        """Hold `model` loaded (never evicted) for the duration of the block; yields load time in ms."""
        load_ms = self._checkout(model)
        try:
            yield load_ms
        finally:
            self._release(model.id)

    def reload(self, model: ModelSpec) -> float:
        """Drop a dead server for `model` (caller holds a lease) and load it again."""
        with self._cond:
            self._drop_entry(model.id)
            _, load_ms = self._acquire_locked(model)
            return load_ms

    def effective_model(self, model: ModelSpec, has_images: bool = False) -> ModelSpec:
        """The model that will really answer for `model` (the substitute's choice), to name it before the run."""
        return self.substitute(model, has_images) if self.substitute is not None else model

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
        on_queue: Optional[Callable[[int], None]] = None,
    ) -> tuple[GenerationResult, float]:
        """Acquire the model (hot-swapping if necessary), wait for a free server slot, and run inference."""
        asked = model
        if self.substitute is not None:
            model = self.substitute(model, bool(images))
        t_checkout = time.perf_counter()
        try:
            load_ms = self._checkout(model)
        except Exception as exc:
            if self.substitute is None or model is asked or self.substitute_failed is None \
                    or not self.substitute_failed(model, exc):
                raise
            model = self.substitute(asked, bool(images))
            load_ms = self._checkout(model)
        try:
            slot_cm = self.slot(model, cancel_event=cancel_event, on_queue=on_queue)
            got_slot = slot_cm.__enter__()
        except BaseException:
            self._release(model.id)
            raise
        if not got_slot:  # cancelled while queued
            slot_cm.__exit__(None, None, None)
            self._release(model.id)
            return (
                GenerationResult(content="", model_id=model.id, prompt_tokens=0, completion_tokens=0, ttft_ms=0.0,
                                 total_time_ms=0.0, tokens_per_second=0.0),
                load_ms,
            )
        wait_ms = max(0.0, (time.perf_counter() - t_checkout) * 1000 - load_ms)  # queued behind other work
        t_gen = time.perf_counter()
        kwargs: dict = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "on_token": on_token,
            "cancel_event": cancel_event,
        }
        if images:
            kwargs["images"] = images
        try:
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
                # The server died (sleep/crash): drop it and reload once, still holding our checkout.
                with self._cond:
                    self._drop_entry(model.id)
                    _, retry_load_ms = self._acquire_locked(model)
                load_ms = round(load_ms + retry_load_ms, 2)
                result = self.backend.generate(
                    model,
                    system_prompt,
                    user_prompt,
                    **kwargs,
                )
        except BaseException as exc:
            cancelled = cancel_event is not None and cancel_event.is_set()
            if not cancelled:
                self._report(model, load_ms, wait_ms, ok=False, error=f"{type(exc).__name__}: {exc}",
                             total_ms=(time.perf_counter() - t_gen) * 1000)
            raise
        finally:
            slot_cm.__exit__(None, None, None)
            self._release(model.id)
        self._report(model, load_ms, wait_ms, result=result)
        return result, load_ms

    def stats(self) -> PoolStats:
        """Current pool state. The lock is held during a model load (30-120 s): rather than block /health and
        the diagnostics for that long (peers then think this node is offline), answer with the last snapshot."""
        if not self._cond.acquire(timeout=0.25):
            if self._last_stats is not None:
                return self._last_stats
            self._cond.acquire()
        try:
            return self._stats_locked()
        finally:
            self._cond.release()

    def _stats_locked(self) -> PoolStats:
        snap = PoolStats(
            loaded_model_ids=list(self._loaded.keys()),
            used_memory_gb=round(self._used_memory_gb, 2),
            peak_memory_gb=round(self._peak_memory_gb, 2),
            memory_budget_gb=self.memory_budget_gb,
            swap_count=self._swap_count,
            total_swap_time_ms=round(self._swap_ms_total, 2),
            events=list(self._swap_events),
        )
        self._last_stats = snap
        return snap

    def unload_all(self) -> None:
        """Unload idle models now; models serving a request are unloaded as soon as they are released."""
        with self._cond:
            for model_id in list(self._loaded.keys()):
                if self._in_use.get(model_id, 0):
                    self._pending_unload.add(model_id)
                    continue
                self._drop_entry(model_id)
            if not self._loaded:
                self._used_memory_gb = 0.0
            self._cond.notify_all()

    @property
    def active_requests(self) -> int:
        with self._cond:
            return sum(self._in_use.values())

    def close(self) -> None:
        self.unload_all()
        self.backend.close()

    def __enter__(self) -> ModelPoolManager:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
