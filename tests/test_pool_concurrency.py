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


def test_roles_sharing_a_gguf_share_one_loaded_instance():
    """coder -> reasoner on the same GGUF must not evict/reload the weights."""
    registry = ModelRegistry.load_default()
    profile = HardwareProfiler.detect(override_tier=HardwareTier.TIER_1_CONSUMER)
    lineup = registry.recommend_for_profile(profile)
    coder, reasoner = lineup[SpecialistRole.CODER], lineup[SpecialistRole.REASONER]
    if coder.filename != reasoner.filename:
        import pytest

        pytest.skip("tier lineup does not share a GGUF between coder and reasoner")

    backend = MockBackend()
    pool = ModelPoolManager(backend, profile, max_concurrent_models=1)
    pool.generate(coder, "s", "x")
    used_after_coder = pool.stats().used_memory_gb
    pool.generate(reasoner, "s", "y")
    st = pool.stats()
    assert set(st.loaded_model_ids) == {coder.id, reasoner.id}  # count cap is per distinct weights
    assert st.used_memory_gb == used_after_coder  # memory charged once
    assert st.swap_count == 1  # only the first real load

    # Dropping the owner keeps the charge on the surviving sibling; dropping both frees it.
    pool._drop_entry(coder.id)
    assert pool.stats().used_memory_gb == used_after_coder
    pool.unload_all()
    assert pool.stats().used_memory_gb == 0.0


def test_llama_backend_aliases_sibling_roles_to_one_server():
    from localmesh.runtime.backend import LlamaServerBackend, _RunningServer

    registry = ModelRegistry.load_default()
    profile = HardwareProfiler.detect(override_tier=HardwareTier.TIER_1_CONSUMER)
    lineup = registry.recommend_for_profile(profile)
    coder, reasoner = lineup[SpecialistRole.CODER], lineup[SpecialistRole.REASONER]
    if coder.filename != reasoner.filename:
        import pytest

        pytest.skip("no shared GGUF in this tier")

    class _Proc:
        terminated = False

        def poll(self):
            return 1 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.terminated = True

    backend = LlamaServerBackend(server_binary="/nonexistent/llama-server")
    proc = _Proc()
    backend._servers[coder.id] = _RunningServer(process=proc, port=9999, model=coder, ctx_size=8192)
    assert backend.load(reasoner, profile) == 0.0  # aliased, no new process
    assert backend.openai_base_url(reasoner.id) == "http://127.0.0.1:9999/v1"
    backend.unload(coder.id)
    assert not proc.terminated  # reasoner still uses it
    backend.unload(reasoner.id)
    assert proc.terminated


def test_substitute_picks_the_model_that_really_answers():
    """The owner's alternate chat model: the pool generates with the substitute, images keep the asked model."""
    profile, a, b = _two_distinct_models()
    seen: list[str] = []

    class Spy(MockBackend):
        def generate(self, model, system_prompt, user_prompt, **kw):
            seen.append(model.id)
            return super().generate(model, system_prompt, user_prompt, **kw)

    pool = ModelPoolManager(Spy(), profile)
    pool.substitute = lambda model, has_images: model if has_images else b
    result, _ = pool.generate(a, "s", "hello")
    pool.generate(a, "s", "look", images=["data:image/png;base64,AAAA"])
    assert seen == [b.id, a.id] and result.model_id == b.id
