"""A step meant for a mesh peer that runs locally instead must say so (the Mac -> gpu-node 401 case)."""

from __future__ import annotations

import httpx

from localmesh.hardware.profiler import HardwareProfiler
from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer, PeerDecision
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.pool import ModelPoolManager


def _pipeline_with_failing_peer(monkeypatch, status: int | None):
    profile = HardwareProfiler.classify(
        os_name="Darwin", cpu_arch="arm64", cpu_cores_physical=8, cpu_cores_logical=8, ram_total_gb=16.0, ram_available_gb=8.0
    )
    registry = ModelRegistry.load_default()
    peer = MeshPeer(name="alexlunder", url="http://100.96.72.125:8000", engine="localmesh", tier=2)
    mesh = MeshCoordinator(peers=[peer])
    monkeypatch.setattr(mesh, "decide_peer",
                        lambda role, tier, **k: PeerDecision(peer if role == SpecialistRole.CODER else None, "test"))

    def failing(*a, **k):
        if status is None:
            raise httpx.ConnectError("unreachable")
        req = httpx.Request("POST", "http://100.96.72.125:8000/v1/chat/completions")
        raise httpx.HTTPStatusError("denied", request=req, response=httpx.Response(status, request=req))

    monkeypatch.setattr(mesh, "invoke_remote", failing)
    return CollaborationPipeline(registry, profile, ModelPoolManager(MockBackend(), profile), mesh=mesh)


def test_rejected_token_falls_back_locally_with_a_visible_notice(monkeypatch) -> None:
    pipe = _pipeline_with_failing_peer(monkeypatch, 401)
    starts: list[str] = []
    res = pipe.run(
        "Disegna in 3D un gatto",
        explicit_roles=[SpecialistRole.CODER],
        on_step_start=lambda i, t, role, mid: starts.append(mid),
    )
    step = res.steps[0]
    assert not step.model_id.startswith("alexlunder/")  # ran here
    assert step.notice and "alexlunder rejected the request (invalid token)" in step.notice
    assert step.model_id in step.notice and "Pair this device" in step.notice
    assert starts == ["alexlunder/coder", step.model_id]  # the UI relabels the step


def test_unreachable_peer_notice(monkeypatch) -> None:
    res = _pipeline_with_failing_peer(monkeypatch, None).run("Scrivi codice", explicit_roles=[SpecialistRole.CODER])
    assert res.steps[0].notice.startswith("alexlunder did not answer (ConnectError)")
