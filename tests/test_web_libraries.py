"""Named JS libraries are allowed (pinned CDN); otherwise web apps stay dependency-free."""

from __future__ import annotations

from localmesh.hardware.profiler import HardwareProfiler
from localmesh.orchestrator.pipeline import CollaborationPipeline, requested_web_libraries
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.pool import ModelPoolManager


def test_requested_web_libraries() -> None:
    three = requested_web_libraries("Sviluppa un gioco moderno e fast paced in Three.js")
    assert len(three) == 1 and "three@0.160.0/build/three.module.js" in three[0] and "importmap" in three[0]
    assert requested_web_libraries("Crea un gioco snake in HTML") == []
    both = requested_web_libraries("a Phaser platformer with Tone.js music")
    assert len(both) == 2


def _coder_prompt(request: str) -> str:
    prof = HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=32.0, ram_available_gb=24.0)
    backend = MockBackend()
    seen: list[str] = []
    real = backend.generate

    def spy(model, system_prompt, user_prompt, **kw):
        if model.role == SpecialistRole.CODER:
            seen.append(user_prompt)
        return real(model, system_prompt, user_prompt, **kw)

    backend.generate = spy  # type: ignore[method-assign]
    CollaborationPipeline(ModelRegistry.load_default(), prof, ModelPoolManager(backend, prof)).run(
        request, explicit_roles=[SpecialistRole.CODER]
    )
    return seen[-1]


def test_coder_prompt_allows_only_the_named_library() -> None:
    p = _coder_prompt("Sviluppa un gioco in three.js")
    assert "zero external CDN dependencies" not in p and "import * as THREE from 'three'" in p
    assert "zero external CDN dependencies" in _coder_prompt("Crea un gioco arcade giocabile in HTML")


def test_web_app_prompt_does_not_force_a_neon_style() -> None:
    import inspect

    from localmesh.orchestrator import pipeline

    src = inspect.getsource(pipeline)
    assert "crisp neon dark visuals" not in src
    assert "Do not default to a neon" in src
