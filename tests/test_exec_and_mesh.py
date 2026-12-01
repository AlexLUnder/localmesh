"""Tests for CSV Top-N rankings, safe local Python execution, and Multi-Node Tailscale Mesh."""

from __future__ import annotations

import httpx

from localmesh.hardware.profiler import HardwareProfiler
from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer
from localmesh.orchestrator.memory import ConversationMemory
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.code_exec import check_code_safety, execute_python_in_tempdir
from localmesh.runtime.pool import ModelPoolManager


def test_csv_top3_rankings_find_true_maximum_across_all_rows() -> None:
    mem = ConversationMemory()
    csv_data = (
        "Channel,Platform,Installs,ROAS\n"
        "channel-1,Android,500,12.5\n"
        "channel-2,iOS,1200,22.0\n"
        "channel-3,Android,300,15.0\n"
        "channel-4,iOS,150,18.0\n"
        "channel-5,Android,90,10.0\n"
        "channel-top,iOS,400,98.75\n"
    )
    doc = mem.add_document("s1", "campaigns.csv", csv_data)
    assert "Top 3 Rankings" in doc.content
    assert "channel-top / iOS (98.75)" in doc.content
    assert "channel-2 / iOS (1200.00)" in doc.content


def test_safe_python_executor_runs_on_attached_csv_and_blocks_unsafe_code() -> None:
    # Unsafe imports / calls must be rejected before execution
    assert check_code_safety("import subprocess\nsubprocess.run(['dir'])") is not None
    assert check_code_safety("import os\nos.system('whoami')") is not None

    # Safe CSV analysis runs in temp dir and returns exact computed output
    code = (
        "import csv\n"
        "with open('data.csv', encoding='utf-8') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "best = max(rows, key=lambda r: float(r['score']))\n"
        "print(f\"BEST={best['name']}:{best['score']}\")\n"
    )
    res = execute_python_in_tempdir(
        code,
        files={"data.csv": "name,score\nalpha,10\nbeta,99.5\ngamma,42\n"},
    )
    assert res.executed is True
    assert res.returncode == 0
    assert "BEST=beta:99.5" in res.stdout


def test_mesh_coordinator_delegates_to_online_peer_and_falls_back_when_offline() -> None:
    def online_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "tier": "Tier 2", "tier_level": 2, "backend": "LlamaServerBackend"})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Remote result from GPU node"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                    "localmesh_telemetry": {
                        "steps": [{"role": "coder", "tokens_per_second": 210.0}],
                        "total_swap_time_ms": 0.0,
                    },
                },
            )
        return httpx.Response(404)

    peer = MeshPeer(name="gpu-node", url="http://100.64.0.10:8000", tier=2, roles=[SpecialistRole.CODER])
    coord = MeshCoordinator(peers=[peer])

    with httpx.Client(transport=httpx.MockTransport(online_handler)) as client:
        health = coord.probe_peer(peer, client=client)
        assert health.online is True
        assert health.tier_level == 2

        selected = coord.select_remote_peer(SpecialistRole.CODER, local_tier=0, client=client)
        assert selected is not None
        assert selected.name == "gpu-node"

        step = coord.invoke_remote(peer, SpecialistRole.CODER, "Compute average", client=client)
        assert step.model_id == "gpu-node/coder"
        assert "GPU node" in step.output
        assert step.tokens_per_second == 210.0

    # Offline peer: pipeline must fall back seamlessly to local Tier 0 model
    offline_peer = MeshPeer(name="offline-pc", url="http://127.0.0.1:19999", tier=2, roles=[SpecialistRole.CODER])
    offline_mesh = MeshCoordinator(peers=[offline_peer], health_timeout_s=0.1)
    tier0 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    registry = ModelRegistry.load_default()
    with ModelPoolManager(MockBackend(), tier0) as pool:
        pipeline = CollaborationPipeline(registry, tier0, pool, mesh=offline_mesh)
        run_res = pipeline.run("Write Python code", explicit_roles=[SpecialistRole.CODER])
    assert run_res.steps[0].model_id == "qwen2.5-coder-1.5b"
