"""Tests for CSV Top-N rankings, safe local Python execution, and Multi-Node Tailscale Mesh."""

from __future__ import annotations

import httpx

from localmesh.api import AddMeshPeerRequest, PairConfirmRequest, create_app
from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer
from localmesh.mesh.discovery import PairingManager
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
    assert run_res.steps[0].model_id == "qwen3.5-4b-coder"


def test_smart_mesh_prefers_warm_and_idle_peer_over_busy_cold_peer() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "100.64.0.11":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "tier": "Tier 2",
                    "tier_level": 2,
                    "backend": "LlamaServerBackend",
                    "loaded_roles": [],
                    "active_jobs": 2,
                    "gpu_util_pct": 95.0,
                },
            )
        if request.url.host == "100.64.0.12":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "tier": "Tier 2",
                    "tier_level": 2,
                    "backend": "LlamaServerBackend",
                    "loaded_roles": ["coder"],
                    "active_jobs": 0,
                    "gpu_util_pct": 12.0,
                },
            )
        return httpx.Response(404)

    busy_cold = MeshPeer(name="busy-cold", url="http://100.64.0.11:8000", tier=2, roles=[SpecialistRole.CODER])
    warm_idle = MeshPeer(name="warm-idle", url="http://100.64.0.12:8000", tier=2, roles=[SpecialistRole.CODER])
    coord = MeshCoordinator(peers=[busy_cold, warm_idle])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        selected = coord.select_remote_peer(SpecialistRole.CODER, local_tier=0, client=client)
        assert selected is not None
        assert selected.name == "warm-idle"


def test_heterogeneous_openai_peer_ollama_or_pair() -> None:
    seen_auth: list[str] = []
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen2.5-coder:14b"}]})
        if request.url.path == "/v1/chat/completions":
            import json
            body = json.loads(request.content.decode("utf-8"))
            seen_models.append(body["model"])
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "print('from external peer')"}}],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 8},
                },
            )
        return httpx.Response(404)

    ext_peer = MeshPeer(
        name="ollama-node",
        url="http://100.64.0.20:11434",
        engine="openai",
        tier=2,
        roles=[SpecialistRole.CODER],
        model_map={"coder": "qwen2.5-coder:14b"},
        api_key="pair-secret",
    )
    coord = MeshCoordinator(peers=[ext_peer])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        health = coord.probe_peer(ext_peer, client=client)
        assert health.online is True
        assert health.engine == "openai"
        assert "coder" in health.loaded_roles

        selected = coord.select_remote_peer(SpecialistRole.CODER, local_tier=1, client=client)
        assert selected is not None
        assert selected.name == "ollama-node"

        step = coord.invoke_remote(ext_peer, SpecialistRole.CODER, "Write hello world", client=client)
        assert "from external peer" in step.output
        assert seen_models == ["qwen2.5-coder:14b"]
        assert "Bearer pair-secret" in seen_auth


def test_pin_pairing_and_dynamic_mesh_api(tmp_path) -> None:
    mgr = PairingManager(node_name="gpu-host", auth_token="tok-xyz")
    sess = mgr.start_pairing()
    assert len(sess.pin) == 6
    assert mgr.confirm_pin("000000") is None
    ok = mgr.confirm_pin(sess.pin)
    assert ok is not None
    assert ok["paired"] is True
    assert ok["token"] == "tok-xyz"
    # Single-use PIN must not succeed twice
    assert mgr.confirm_pin(sess.pin) is None

    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
        auth_token="mesh-secret",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

    health = routes["/health"]()
    assert "loaded_roles" in health
    assert "active_jobs" in health
    assert health["active_jobs"] == 0

    pair_start = routes["/api/mesh/pair/start"]()
    pair_ok = routes["/api/mesh/pair/confirm"](PairConfirmRequest(pin=pair_start["pin"]))
    assert pair_ok["paired"] is True
    # the joining node gets its own revocable peer token, never the owner's main token
    assert pair_ok["token"].startswith("lmd_") and pair_ok["token"] != "mesh-secret"

    added = routes["/api/mesh/peers"](
        AddMeshPeerRequest(name="test-peer", url="http://127.0.0.1:19998", engine="localmesh", tier=2)
    )
    assert added["status"] == "ok"
    removed = routes["/api/mesh/peers/{peer_name}"]("test-peer")
    assert removed["removed"] is True


def test_parallel_mesh_fanout_spreads_tasks_across_idle_peers() -> None:
    dispatched_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "tier": "Tier 2",
                    "tier_level": 2,
                    "backend": "LlamaServerBackend",
                    "loaded_roles": ["coder"],
                    "active_jobs": 0,
                    "gpu_util_pct": 10.0,
                },
            )
        if request.url.path == "/v1/chat/completions":
            dispatched_hosts.append(str(request.url.host))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"done by {request.url.host}"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        return httpx.Response(404)

    p1 = MeshPeer(name="node-a", url="http://100.64.0.31:8000", tier=2, roles=[SpecialistRole.CODER])
    p2 = MeshPeer(name="node-b", url="http://100.64.0.32:8000", tier=2, roles=[SpecialistRole.CODER])
    coord = MeshCoordinator(peers=[p1, p2])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = coord.invoke_parallel(
            [
                (SpecialistRole.CODER, "Task 1"),
                (SpecialistRole.CODER, "Task 2"),
            ],
            local_tier=0,
            client=client,
        )

    assert len(out) == 2
    assert all(r is not None for r in out)
    # Burst counter should spread the 2 concurrent tasks across both distinct idle peers
    assert set(dispatched_hosts) == {"100.64.0.31", "100.64.0.32"}
