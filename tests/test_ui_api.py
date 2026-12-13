"""Tests for the Consumer Web UI, /api/system, and /api/run/stream SSE endpoint."""

from __future__ import annotations

import json
from pathlib import Path

from starlette.requests import Request

from localmesh.api import ContextConfigRequest, SessionResetRequest, StreamRunRequest, TierSwitchRequest, create_app, is_request_authorized, iter_pipeline_sse
from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.pool import ModelPoolManager


def test_ui_home_serves_html(tmp_path: Path) -> None:
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    resp = routes["/"]()
    assert resp.status_code == 200
    body = resp.body.decode("utf-8")
    assert "LocalMesh" in body
    assert "/assets/styles.css" in body
    assert "/assets/app.js" in body
    assert "/manifest.json" in body
    assert 'data-ux="casual"' in body

    assets_route = routes["/assets/{filename}"]
    for asset_name in ("styles.css", "app.js", "canvas.js", "visuals.js", "icons.js", "ondevice.js", "icon.svg", "icon-192.png", "icon-512.png"):
        asset_resp = assets_route(asset_name)
        assert asset_resp.status_code == 200
        assert len(asset_resp.body) > 100

    manifest_resp = routes["/manifest.json"]()
    assert manifest_resp.status_code == 200
    assert "LocalMesh" in manifest_resp.body.decode("utf-8")

    sw_resp = routes["/sw.js"]()
    assert sw_resp.status_code == 200
    assert "localmesh" in sw_resp.body.decode("utf-8").lower()


def test_system_info_endpoint(tmp_path: Path) -> None:
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    info = routes["/api/system"]()
    assert info["mode"] == "mock"
    assert info["hardware"]["tier"] == 0
    assert len(info["specialists"]) >= 4


def test_sse_stream_run_emits_ordered_events() -> None:
    profile = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    registry = ModelRegistry.load_default()
    with ModelPoolManager(MockBackend(), profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool)
        chunks = list(
            iter_pipeline_sse(
                pipeline,
                StreamRunRequest(
                    prompt="Write a Python script for CSV and explain it",
                    roles=["coder", "writer"],
                    use_router_model=False,
                ),
            )
        )

    raw = "".join(chunks)
    events = []
    for block in raw.strip().split("\n\n"):
        lines = block.splitlines()
        ev = lines[0].replace("event:", "").strip()
        payload = json.loads(lines[1].replace("data:", "", 1).strip())
        events.append((ev, payload))

    event_types = [e[0] for e in events]
    assert event_types[0] == "step_start"
    assert "token" in event_types
    assert event_types[-1] == "done"
    non_token_events = [t for t in event_types if t != "token"]
    assert non_token_events == ["step_start", "step_done", "step_start", "step_done", "done"]
    done_payload = events[-1][1]
    assert done_payload["final_answer"].strip()
    assert "coder_code" in done_payload["artifacts"]
    assert done_payload["swap_count"] == 2


def test_live_tier_switch_and_mesh_endpoint(tmp_path: Path, fixed_hardware) -> None:
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    switched = routes["/api/tier"](TierSwitchRequest(tier=1))
    assert switched["hardware"]["tier"] == 1
    assert any(s["role"] == "writer" for s in switched["specialists"])
    assert switched["context_budget"]["handoff_token_budget"] >= 2000

    ctx_ext = routes["/api/context"](ContextConfigRequest(preset="extended"))
    assert ctx_ext["context_preset"] == "extended"
    assert ctx_ext["context_budget"]["handoff_token_budget"] > switched["context_budget"]["handoff_token_budget"]

    mesh = routes["/api/mesh"]()
    assert mesh["enabled"] is False
    assert mesh["peers"] == []

    cancel_resp = routes["/api/run/cancel"](SessionResetRequest(session_id="non-existent"))
    assert cancel_resp["status"] == "ok"


def test_optional_bearer_token_auth_protects_api(tmp_path: Path) -> None:
    def _make_req(path: str, headers: list[tuple[bytes, bytes]] | None = None, query: bytes = b"") -> Request:
        scope = {
            "type": "http",
            "method": "GET",
            "path": path,
            "query_string": query,
            "headers": headers or [],
        }
        return Request(scope)

    # / and /health stay accessible without token
    assert is_request_authorized(_make_req("/"), "secret-token-123") is True
    assert is_request_authorized(_make_req("/health"), "secret-token-123") is True

    # /api/* and /v1/* require token
    assert is_request_authorized(_make_req("/api/system"), "secret-token-123") is False
    assert is_request_authorized(_make_req("/v1/models"), "secret-token-123") is False
    assert (
        is_request_authorized(
            _make_req("/api/system", headers=[(b"authorization", b"Bearer secret-token-123")]),
            "secret-token-123",
        )
        is True
    )
    assert (
        is_request_authorized(
            _make_req("/api/system", headers=[(b"x-localmesh-token", b"secret-token-123")]),
            "secret-token-123",
        )
        is True
    )
    assert (
        is_request_authorized(
            _make_req("/api/system", query=b"token=secret-token-123"),
            "secret-token-123",
        )
        is False  # no ?token= on API routes: URLs end up in access logs and browser history
    )

    # Ensure app builds cleanly with auth_token middleware attached
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
        auth_token="secret-token-123",
    )
    assert len(app.user_middleware) >= 1


def test_disk_models_list_and_delete(tmp_path: Path) -> None:
    import pytest
    from fastapi import HTTPException

    (tmp_path / "Qwen3.5-4B-Q4_K_M.gguf").write_bytes(b"A" * 1024)
    (tmp_path / "old-legacy-model.gguf").write_bytes(b"B" * 2048)

    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    listing = routes["/api/models/disk"]()
    by_name = {f["filename"]: f for f in listing["files"]}
    assert by_name["Qwen3.5-4B-Q4_K_M.gguf"]["in_catalog"] is True
    assert by_name["old-legacy-model.gguf"]["in_catalog"] is False

    # Delete legacy file cleanly
    del_resp = routes["/api/models/disk/{filename}"]("old-legacy-model.gguf")
    assert del_resp["status"] == "deleted"
    assert not (tmp_path / "old-legacy-model.gguf").exists()

    # Path traversal must be rejected
    with pytest.raises(HTTPException) as exc:
        routes["/api/models/disk/{filename}"]("../secret.gguf")
    assert exc.value.status_code == 400


def test_live_run_status_tracks_stream_progress_and_completion(tmp_path: Path) -> None:
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

    idle = routes["/api/run/status/{session_id}"]("non-existent-sid")
    assert idle["status"] == "idle"

    profile = HardwareProfiler.detect(override_tier=HardwareTier.TIER_0_ULTRALIGHT)
    registry = ModelRegistry.load_default()
    pool = ModelPoolManager(MockBackend(), profile)
    pipeline = CollaborationPipeline(registry=registry, profile=profile, pool=pool)

    import threading

    run_state: dict = {
        "session_id": "live-track-1",
        "status": "running",
        "steps": [],
        "partial_text": "",
        "final_answer": "",
        "error": None,
        "updated_at": 0.0,
    }
    run_state_lock = threading.Lock()
    events = list(
        iter_pipeline_sse(
            pipeline,
            StreamRunRequest(
                prompt="Say hello briefly",
                session_id="live-track-1",
                roles=["writer"],
                use_router_model=False,
            ),
            run_state=run_state,
            run_state_lock=run_state_lock,
        )
    )
    assert events
    assert run_state["status"] == "done"
    assert run_state["session_id"] == "live-track-1"
    assert run_state["final_answer"].strip()
    assert run_state["partial_text"].strip()


def test_discover_tailscale_peers_probes_online_nodes(monkeypatch) -> None:
    import json
    import subprocess
    import httpx
    from localmesh.mesh import discovery

    monkeypatch.setattr(discovery, "_find_tailscale_bin", lambda: "/usr/bin/tailscale")

    fake_ts_json = json.dumps(
        {
            "Peer": {
                "k1": {
                    "HostName": "workstation-gpu",
                    "DNSName": "workstation-gpu.tail.ts.net.",
                    "TailscaleIPs": ["100.64.0.10", "fd7a::1"],
                    "Online": True,
                },
                "k2": {
                    "HostName": "sleeping-pc",
                    "TailscaleIPs": ["100.64.0.11"],
                    "Online": False,
                },
            }
        }
    )

    class _FakeProc:
        returncode = 0
        stdout = fake_ts_json

    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _FakeProc())

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"hardware": {"tier": 2, "tier_label": "Tier 2 Prosumer"}}

    probed_urls: list[str] = []

    def _fake_get(url: str, timeout: float = 1.0):
        probed_urls.append(url)
        return _FakeResp()

    monkeypatch.setattr(httpx, "get", _fake_get)
    peers = discovery.discover_tailscale_peers(timeout_s=0.5)
    assert probed_urls == ["http://100.64.0.10:8000/api/system"]
    assert len(peers) == 1
    assert peers[0].name == "workstation-gpu"
    assert peers[0].url == "http://100.64.0.10:8000"
    assert peers[0].tier == 2
    assert peers[0].source == "tailscale"


def test_security_host_origin_and_default_code_exec_disabled(tmp_path: Path) -> None:
    from localmesh.api import is_host_allowed, is_origin_allowed

    # Anti-DNS rebinding host validation
    assert is_host_allowed("localhost:8000") is True
    assert is_host_allowed("127.0.0.1:8000") is True
    assert is_host_allowed("myhost.tail123.ts.net") is True
    assert is_host_allowed("100.64.0.10:8000") is True
    assert is_host_allowed("evil-attacker.com:8000") is False

    # Anti-CSRF Origin validation
    assert is_origin_allowed(None, "127.0.0.1:8000") is True
    assert is_origin_allowed("http://127.0.0.1:8000", "127.0.0.1:8000") is True
    assert is_origin_allowed("https://myhost.tail123.ts.net", "myhost.tail123.ts.net") is True
    assert is_origin_allowed("https://evil.com", "127.0.0.1:8000") is False
    assert is_origin_allowed("null", "127.0.0.1:8000") is False

    # /api/system reports safe defaults
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    sys_info = routes["/api/system"]()
    assert sys_info["security"]["code_exec_enabled"] is False
    assert sys_info["security"]["origin_protection"] is True


def test_rpc_workers_normalization_and_api_endpoints(tmp_path: Path) -> None:
    from localmesh.api import RpcWorkersRequest
    from localmesh.runtime.backend import LlamaServerBackend

    assert LlamaServerBackend.normalize_rpc_worker("192.168.1.50") == "192.168.1.50:50052"
    assert LlamaServerBackend.normalize_rpc_worker("http://192.168.1.51:50055/") == "192.168.1.51:50055"

    app = create_app(
        mock=False,
        override_tier=HardwareTier.TIER_1_CONSUMER,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
        rpc_workers=["192.168.1.50"],
    )
    get_rpc = next(
        route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/mesh/rpc" and "GET" in getattr(route, "methods", set())
    )
    post_rpc = next(
        route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/mesh/rpc" and "POST" in getattr(route, "methods", set())
    )
    status = get_rpc()
    assert status["workers"] == ["192.168.1.50:50052"]

    updated = post_rpc(RpcWorkersRequest(workers=["192.168.1.51", "192.168.1.52:50053"]))
    assert updated["workers"] == ["192.168.1.51:50052", "192.168.1.52:50053"]


def test_tier3_cluster_and_mesh_hardware_advisor(tmp_path: Path) -> None:
    from localmesh.hardware.profiler import GPUInfo
    from localmesh.mesh.advisor import recommend_mesh_setup
    from localmesh.mesh.coordinator import PeerHealth

    registry = ModelRegistry.load_default()

    # 1. Single-node 24 GB GPU -> Tier 2 single_node
    rtx4090 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=16,
        cpu_cores_logical=24,
        ram_total_gb=32.0,
        ram_available_gb=20.0,
        gpus=[GPUInfo(name="RTX 4090", vendor="nvidia", vram_total_gb=24.0, vram_free_gb=22.0)],
    )
    adv_single = recommend_mesh_setup(rtx4090, [], registry=registry)
    assert adv_single.mode == "single_node"
    assert adv_single.recommended_tier == 2

    # 2. High-latency Tailscale peer (28 ms) -> Smart Mesh (NOT slow RPC)
    ts_peer = PeerHealth(
        name="home-gpu",
        url="http://100.64.0.10:8000",
        online=True,
        latency_ms=28.0,
        tier_level=2,
        vram_free_gb=22.0,
    )
    adv_ts = recommend_mesh_setup(rtx4090, [ts_peer], registry=registry)
    assert adv_ts.mode == "smart_mesh"
    assert adv_ts.combined_memory_gb >= 44.0

    # 3. Fast wired LAN peer (1.2 ms, 24 GB + 24 GB = 48 GB) -> LAN RPC Pool unlocking Tier 3 (70B+)
    lan_peer = PeerHealth(
        name="gpu-node-2",
        url="http://192.168.1.50:8000",
        online=True,
        latency_ms=1.2,
        tier_level=2,
        vram_free_gb=24.0,
    )
    adv_lan = recommend_mesh_setup(rtx4090, [lan_peer], registry=registry)
    assert adv_lan.mode == "lan_rpc_pool"
    assert adv_lan.recommended_tier == 3
    assert adv_lan.suggested_command and "localmesh rpc-worker" in adv_lan.suggested_command
    assert any("72B" in m or "70B" in m for m in adv_lan.recommended_models)

    # 4. 64 GB Apple Silicon Mac -> Tier 3 natively
    mac_studio = HardwareProfiler.classify(
        os_name="Darwin",
        cpu_arch="arm64",
        cpu_cores_physical=16,
        cpu_cores_logical=16,
        ram_total_gb=64.0,
        ram_available_gb=54.0,
        gpus=[],
    )
    assert mac_studio.tier == HardwareTier.TIER_3_CLUSTER

    # 5. /api/mesh/advice endpoint works cleanly
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_2_PROSUMER,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    advice_ep = next(
        route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/mesh/advice"
    )
    payload = advice_ep()
    assert payload["mode"] == "single_node"
    assert payload["recommended_tier"] == 2


def test_app_update_checker_detects_new_commit(tmp_path: Path, monkeypatch) -> None:
    from localmesh import updater

    (tmp_path / ".git").mkdir()

    class _FakeProc:
        def __init__(self, stdout: str, rc: int = 0) -> None:
            self.stdout = stdout
            self.stderr = ""
            self.returncode = rc

    def _fake_git(repo_dir, args, timeout_s=8.0):
        if args[:2] == ["rev-parse", "HEAD"]:
            return _FakeProc("1111111aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n")
        if args[:2] == ["ls-remote", "origin"]:
            return _FakeProc("2222222bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\tHEAD\n")
        return _FakeProc("", rc=1)

    monkeypatch.setattr(updater, "_run_git", _fake_git)
    st = updater.check_app_update(repo_dir=tmp_path, channel="main")
    assert st.can_self_update is True
    assert st.installed_commit == "1111111"
    assert st.latest_commit == "2222222"
    assert st.update_available is True


def test_mesh_peer_persistence_and_preferred_node_selection(tmp_path: Path, monkeypatch) -> None:
    from localmesh.api import AddMeshPeerRequest, MeshPreferenceRequest
    from localmesh.mesh.coordinator import MeshCoordinator, PeerHealth
    from localmesh.registry.catalog import SpecialistRole

    db_file = tmp_path / "sessions.db"
    app1 = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_1_CONSUMER,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=db_file,
    )
    add_peer = next(
        r.endpoint for r in app1.routes if getattr(r, "path", None) == "/api/mesh/peers" and "POST" in getattr(r, "methods", set())
    )
    set_pref = next(
        r.endpoint for r in app1.routes if getattr(r, "path", None) == "/api/mesh/preference" and "POST" in getattr(r, "methods", set())
    )
    add_peer(AddMeshPeerRequest(name="workstation-gpu", url="http://100.64.0.10:8000", engine="localmesh", tier=2))
    set_pref(MeshPreferenceRequest(preferred_node="workstation-gpu"))

    # Simulate server restart: new create_app pointing at the same db_path restores peer + preference
    app2 = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_1_CONSUMER,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=db_file,
    )
    get_mesh = next(
        r.endpoint for r in app2.routes if getattr(r, "path", None) == "/api/mesh" and "GET" in getattr(r, "methods", set())
    )
    mesh_data = get_mesh()
    assert mesh_data["preferred_node"] == "workstation-gpu"
    assert any(p["name"] == "workstation-gpu" for p in mesh_data["peers"])

    # Verify select_remote_peer respects 'local' vs forced peer name
    coord = MeshCoordinator()
    coord.load_state(tmp_path / "mesh_state.json")
    monkeypatch.setattr(
        coord,
        "probe_peer",
        lambda peer, client=None: PeerHealth(name=peer.name, url=peer.base_url, online=True, latency_ms=12.0, tier_level=2),
    )
    chosen = coord.select_remote_peer(SpecialistRole.CODER, local_tier=2)
    assert chosen is not None and chosen.name == "workstation-gpu"

    coord.set_preferred_node("local")
    assert coord.select_remote_peer(SpecialistRole.CODER, local_tier=0) is None


def test_blender_script_safety_guard() -> None:
    from localmesh.runtime.blender_exec import check_blender_script_safety

    assert check_blender_script_safety("import bpy\nbpy.data.objects.remove(obj)\nbpy.ops.mesh.primitive_monkey_add()") is None
    assert check_blender_script_safety("import subprocess\nsubprocess.run(['whoami'])") is not None
    assert check_blender_script_safety("import os\nos.system('calc')") is not None
    assert check_blender_script_safety("import os\nos.remove('secret.txt')") is not None


def test_blender_guard_rejects_non_blender_scripts_with_actionable_message():
    from localmesh.runtime.blender_exec import check_blender_script_safety

    hybrid = "import bpy\nimport matplotlib.pyplot as plt\nplt.plot([1, 2])"
    msg = check_blender_script_safety(hybrid)
    assert msg and "matplotlib" in msg and "Regenerate" in msg
    assert "not a Blender script" in (check_blender_script_safety("import math\nprint(1)") or "")
    assert check_blender_script_safety("import bpy, math, mathutils\nbpy.ops.mesh.primitive_cube_add()") is None


def test_context_meter_figures_in_runs_and_on_restore(tmp_path: Path) -> None:
    from localmesh.orchestrator.memory import ConversationMemory

    mem = ConversationMemory(max_history_chars=1000)
    assert mem.compaction_info("nope") == {"compacted_turns": 0, "compacted_summary": "", "context_pct": 0,
                                           "used_chars": 0, "max_chars": 1000}
    mem.record_turn("s1", "a" * 100, "b" * 50)
    info = mem.compaction_info("s1")
    # what the model gets: the turn in full with its labels
    assert info["max_chars"] == 1000 and 150 < info["used_chars"] < 200 and info["context_pct"] == info["used_chars"] // 10

    from fastapi.testclient import TestClient

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    with client.stream("POST", "/api/run/stream", json={"prompt": "Spiega la fotosintesi", "session_id": "ctx-1"}) as r:
        body = "".join(r.iter_text())
    done = json.loads(body.split("event: done", 1)[1].split("data:", 1)[1].split("\n", 1)[0])
    assert done["compaction"]["used_chars"] > 0 and done["compaction"]["max_chars"] > 0
    restored = client.get("/api/sessions/ctx-1").json()
    assert restored["compaction"]["used_chars"] > 0 and restored["compaction"]["max_chars"] > 0


def test_a_small_node_adopts_the_memory_of_the_stronger_peer_that_answers(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer, PeerHealth

    peer = MeshPeer(name="gpu-node", url="http://100.96.72.125:8000", engine="localmesh", tier=3)
    mesh = MeshCoordinator(peers=[peer])
    big = {"max_history_chars": 61440, "max_doc_chars": 46080, "max_turns": 24, "handoff_token_budget": 8192,
           "max_output_tokens": 32768}
    monkeypatch.setattr(mesh, "cached_health", lambda p, **k: PeerHealth(name=p.name, url=p.url, online=True, tier_level=3,
                                                                       context=big))
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", mesh=mesh))
    local = client.get("/health").json()["context"]
    assert local["max_history_chars"] < 61440  # /health reports this node's own budget (peers probe each other)
    eff = client.get("/api/system").json()["context_budget"]
    assert eff["max_history_chars"] == 61440 and eff["max_doc_chars"] == 46080 and eff["max_turns"] == 24
    assert eff["max_output_tokens"] == local["max_output_tokens"]  # the reply length stays per step
    with client.stream("POST", "/api/run/stream", json={"prompt": "ciao", "session_id": "big-1"}) as r:
        body = "".join(r.iter_text())
    done = json.loads(body.split("event: done", 1)[1].split("data:", 1)[1].split("\n", 1)[0])
    assert done["compaction"]["max_chars"] == 61440  # the context meter shows the peer-sized memory

    mesh.set_preferred_node("local")  # pinned to this node: its own budget again
    assert client.get("/api/system").json()["context_budget"]["max_history_chars"] == local["max_history_chars"]
