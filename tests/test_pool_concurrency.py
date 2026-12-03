"""ModelPoolManager must never evict a model that is serving another request."""

from __future__ import annotations

import threading
import time

from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.pool import ModelPoolManager


class SlowBackend(MockBackend):
    """Mock backend whose generate() blocks until released and records unloads during generation."""

    def __init__(self) -> None:
        super().__init__()
        self.generating: set[str] = set()
        self.unloaded_while_generating: list[str] = []
        self.release = threading.Event()

    def unload(self, model_id: str) -> None:
        if model_id in self.generating:
            self.unloaded_while_generating.append(model_id)
        super().unload(model_id)

    def generate(self, model, system_prompt, user_prompt, **kw):
        self.generating.add(model.id)
        try:
            self.release.wait(timeout=5)
            return super().generate(model, system_prompt, user_prompt, **kw)
        finally:
            self.generating.discard(model.id)


def _two_distinct_models():
    registry = ModelRegistry.load_default()
    profile = HardwareProfiler.detect(override_tier=HardwareTier.TIER_1_CONSUMER)
    lineup = registry.recommend_for_profile(profile)
    by_id = {}
    for role in (SpecialistRole.WRITER, SpecialistRole.CODER, SpecialistRole.REASONER, SpecialistRole.VISION):
        m = lineup.get(role)
        if m is not None:
            by_id.setdefault(m.id, m)
    models = list(by_id.values())
    assert len(models) >= 2
    return profile, models[0], models[1]


def test_busy_model_is_not_evicted_by_a_concurrent_request():
    profile, a, b = _two_distinct_models()
    backend = SlowBackend()
    pool = ModelPoolManager(backend, profile, max_concurrent_models=1)

    results: dict[str, object] = {}
    t1 = threading.Thread(target=lambda: results.setdefault("a", pool.generate(a, "s", "hello")))
    t1.start()
    while a.id not in backend.generating:
        time.sleep(0.01)

    t2 = threading.Thread(target=lambda: results.setdefault("b", pool.generate(b, "s", "hello")))
    t2.start()
    time.sleep(0.2)
    # b must be waiting: a is still loaded and was not killed mid-generation
    assert backend.is_loaded(a.id)
    assert pool.active_requests >= 1

    backend.release.set()
    t1.join(5)
    t2.join(5)
    assert "a" in results and "b" in results
    assert backend.unloaded_while_generating == []
    assert pool.stats().loaded_model_ids == [b.id]


def test_unload_all_defers_busy_models_until_released():
    profile, a, _ = _two_distinct_models()
    backend = SlowBackend()
    pool = ModelPoolManager(backend, profile, max_concurrent_models=2)
    t = threading.Thread(target=lambda: pool.generate(a, "s", "hi"))
    t.start()
    while a.id not in backend.generating:
        time.sleep(0.01)
    pool.unload_all()
    assert backend.is_loaded(a.id)  # not killed mid-stream
    backend.release.set()
    t.join(5)
    assert not backend.is_loaded(a.id)  # unloaded right after release
    assert pool.stats().loaded_model_ids == []


def test_intermediate_pipeline_steps_stream_and_honour_cancel():
    """Non-final steps must use the streaming path (inter-token timeout, immediate Stop)."""
    from localmesh.orchestrator.pipeline import CollaborationPipeline

    calls: list[bool] = []

    class SpyBackend(MockBackend):
        def generate(self, model, system_prompt, user_prompt, **kw):
            calls.append(kw.get("on_token") is not None)
            return super().generate(model, system_prompt, user_prompt, **kw)

    registry = ModelRegistry.load_default()
    profile = HardwareProfiler.detect(override_tier=HardwareTier.TIER_1_CONSUMER)
    with ModelPoolManager(SpyBackend(), profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool)
        pipeline.run(
            "Analizza e poi scrivi un riassunto",
            explicit_roles=[SpecialistRole.REASONER, SpecialistRole.WRITER],
            use_router_model=False,
        )
    assert calls and all(calls), calls
