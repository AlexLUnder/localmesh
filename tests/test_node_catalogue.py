"""Node capability catalogue (#148) and route preview (#150).

Peers are fake HTTP servers on 127.0.0.1 (one per state); no real machine is contacted.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from localmesh.api import create_app
from localmesh.hardware.profiler import HardwareTier
from localmesh.mesh.catalogue import FUNCTION_STATES, FUNCTIONS, PEER_STATES, PROTOCOL_VERSION, PeerCatalogue
from localmesh.mesh.coordinator import ForcedPeerUnavailable, MeshCoordinator, MeshPeer, PeerHealth
from localmesh.orchestrator.handoff import HandoffPacket, StepResult
from localmesh.registry.catalog import SpecialistRole


# -- a fake peer -------------------------------------------------------------------------------------------
class FakePeer:
    """routes: path -> (status, json body). Unknown paths answer 404. Records the Authorization headers."""

    def __init__(self, routes: dict[str, tuple[int, Any]]) -> None:
        self.routes = routes
        self.auth_seen: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                outer.auth_seen.append(self.headers.get("Authorization", ""))
                status, body = outer.routes.get(self.path, (404, {"detail": "Not Found"}))
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _closed_port_url() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _caps(status: str = "ready", protocol: int = PROTOCOL_VERSION) -> dict:
    return {
        "protocol": protocol, "app_version": "9.9.9", "node_name": "home-pc", "status": status,
        "functions": {
            "chat": {"state": "busy" if status == "busy" else "ready" if status == "ready" else "missing",
                     "models": [{"id": "big-coder", "name": "Big Coder 30B", "roles": ["coder", "reasoner"],
                                 "context": 65536, "vision": False}]},
            "images": {"state": "ready", "max_size": "1280x1280", "model": "FLUX"},
            "video": {"state": "off"},
        },
        "limits": {"video_max_seconds": 5},
    }


@pytest.fixture()
def peers():
    made: list[FakePeer] = []

    def make(routes: dict[str, tuple[int, Any]]) -> FakePeer:
        p = FakePeer(routes)
        made.append(p)
        return p

    yield make
    for p in made:
        p.close()


def _catalogue(*peer_objs: MeshPeer) -> tuple[MeshCoordinator, PeerCatalogue]:
    coord = MeshCoordinator(peers=list(peer_objs), health_timeout_s=1.0)
    cat = PeerCatalogue(coord, timeout_s=1.0)
    coord.peer_states = cat.state_of
    return coord, cat


# -- capabilities ------------------------------------------------------------------------------------------
def _app(tmp_path: Path, **kw):
    return create_app(mock=True, override_tier=HardwareTier.TIER_1_CONSUMER, models_dir=tmp_path, bin_dir=tmp_path,
                      db_path=tmp_path / "lm.db", **kw)


def test_capabilities_shape(tmp_path: Path) -> None:
    c = TestClient(_app(tmp_path))
    data = c.get("/api/node/capabilities").json()
    assert data["protocol"] == PROTOCOL_VERSION
    assert isinstance(data["app_version"], str) and data["app_version"]
    assert "node_name" in data
    assert data["status"] in ("ready", "busy", "not_ready")
    assert set(data["functions"]) == set(FUNCTIONS)
    for name, fn in data["functions"].items():
        assert fn["state"] in FUNCTION_STATES, name
    chat = data["functions"]["chat"]
    assert chat["models"], "a mock node has chat models"
    for m in chat["models"]:
        assert {"id", "name", "roles", "context", "vision"} <= set(m)
        assert m["roles"] and isinstance(m["context"], int)
    assert chat["state"] == "ready" and data["status"] == "ready"
    limits = data["limits"]
    for key in ("image_max_px", "video_max_seconds", "music_max_seconds", "max_output_tokens"):
        assert isinstance(limits[key], int)
    assert "formats" in data


def test_capabilities_never_contain_secrets(tmp_path: Path) -> None:
    secret_peer = "peer-secret-abc123"
    mesh = MeshCoordinator(peers=[MeshPeer(name="home-pc", url=_closed_port_url(), api_key=secret_peer)])
    app = _app(tmp_path, auth_token="owner-secret-xyz789", mesh=mesh, devices_path=tmp_path / "devices.json",
               image_worker="http://127.0.0.1:9", image_worker_token="image-secret-555",
               speech_url="http://127.0.0.1:9", speech_api_key="speech-secret-777")
    c = TestClient(app)
    assert c.get("/api/node/capabilities").status_code == 401  # like every peer-scope route: a token is needed
    owner = {"Authorization": "Bearer owner-secret-xyz789"}
    caps = c.get("/api/node/capabilities", headers=owner)
    assert caps.status_code == 200
    cat = c.get("/api/mesh/catalogue", headers=owner)
    assert cat.status_code == 200
    for text in (caps.text, cat.text):
        for secret in ("owner-secret-xyz789", secret_peer, "image-secret-555", "speech-secret-777", "127.0.0.1:9",
                       str(tmp_path)):
            assert secret not in text
        assert "api_key" not in text.lower() and "bearer" not in text.lower() and '"url"' not in text
    # the images worker is configured but does not answer: said, without its address
    assert caps.json()["functions"]["images"]["state"] == "configured"

    # a paired node's peer-scope token may read it, and nothing an owner-only route gives
    _device, peer_token = app.state.ctx.device_tokens.add("peer laptop", scope="peer")
    peer_hdr = {"Authorization": f"Bearer {peer_token}"}
    assert c.get("/api/node/capabilities", headers=peer_hdr).status_code == 200
    assert c.get("/api/mesh/catalogue", headers=peer_hdr).status_code == 403


# -- peer states -------------------------------------------------------------------------------------------
def test_every_peer_state(peers) -> None:
    ready = peers({"/api/node/capabilities": (200, _caps("ready"))})
    busy = peers({"/api/node/capabilities": (200, _caps("busy"))})
    reachable = peers({"/api/node/capabilities": (200, _caps("not_ready"))})
    unauthorized = peers({"/api/node/capabilities": (401, {"detail": "Invalid or missing token."})})
    forbidden = peers({"/api/node/capabilities": (403, {"detail": "scope"}), "/api/system": (403, {"detail": "scope"})})
    incompatible = peers({"/api/node/capabilities": (200, _caps("ready", protocol=PROTOCOL_VERSION + 1))})
    coord, cat = _catalogue(
        MeshPeer(name="ready-pc", url=ready.url, api_key="k1"),
        MeshPeer(name="busy-pc", url=busy.url),
        MeshPeer(name="idle-pc", url=reachable.url),
        MeshPeer(name="locked-pc", url=unauthorized.url, api_key="wrong"),
        MeshPeer(name="forbidden-pc", url=forbidden.url),
        MeshPeer(name="new-pc", url=incompatible.url),
        MeshPeer(name="gone-pc", url=_closed_port_url()),
    )
    before = {e["name"]: e["state"] for e in cat.snapshot(refresh=False)}
    assert set(before.values()) == {"configured"}  # known, never reached yet

    states = {e["name"]: e for e in cat.refresh_now()}
    assert states["ready-pc"]["state"] == "ready"
    assert states["busy-pc"]["state"] == "busy"
    assert states["idle-pc"]["state"] == "reachable"
    assert states["locked-pc"]["state"] == "unauthorized"
    assert states["forbidden-pc"]["state"] == "reachable"  # 403 everywhere is a scope, not a refused token
    assert states["new-pc"]["state"] == "incompatible"
    assert states["gone-pc"]["state"] == "offline"
    assert all(e["state"] in PEER_STATES for e in states.values())

    r = states["ready-pc"]
    assert r["protocol"] == PROTOCOL_VERSION and r["app_version"] == "9.9.9" and r["node_name"] == "home-pc"
    assert r["functions"]["chat"]["models"][0]["roles"] == ["coder", "reasoner"]
    assert r["functions"]["images"]["max_size"] == "1280x1280"
    assert ready.auth_seen and ready.auth_seen[0] == "Bearer k1"  # fetched with the peer's token
    assert "k1" not in json.dumps(states)  # ...which never shows up in the catalogue


def test_old_peer_without_the_endpoint_shows_limited_info(peers) -> None:
    # an older LocalMesh: no /api/node/capabilities (404), its public /health still answers
    old = peers({"/health": (200, {"status": "ok", "loaded_models": ["small-writer"],
                                   "media": {"images": True, "video": False}})})
    # an older LocalMesh whose peer scope does not list the new path (403) but allows /api/system
    old_scoped = peers({"/api/node/capabilities": (403, {"detail": "scope"}), "/api/system": (200, {"mode": "real"})})
    _coord, cat = _catalogue(MeshPeer(name="old-pc", url=old.url), MeshPeer(name="old-laptop", url=old_scoped.url))
    states = {e["name"]: e for e in cat.refresh_now()}
    assert states["old-pc"]["state"] == "limited"
    assert states["old-pc"]["protocol"] is None
    assert states["old-pc"]["functions"]["chat"]["models"][0]["id"] == "small-writer"
    assert states["old-pc"]["functions"]["images"]["state"] == "configured"
    assert states["old-laptop"]["state"] == "limited"


def test_openai_peer_states(peers) -> None:
    ok = peers({"/v1/models": (200, {"data": [{"id": "qwen3:8b"}]})})
    denied = peers({"/v1/models": (401, {"error": "bad key"})})
    _coord, cat = _catalogue(MeshPeer(name="ollama-box", url=ok.url, engine="openai", model_map={"coder": "qwen3:8b"}),
                             MeshPeer(name="denied-box", url=denied.url, engine="openai"))
    states = {e["name"]: e for e in cat.refresh_now()}
    assert states["ollama-box"]["state"] == "ready"
    assert states["ollama-box"]["functions"]["chat"]["models"][0]["roles"] == ["coder"]
    assert states["denied-box"]["state"] == "unauthorized"


def test_catalogue_is_fetched_in_the_background_and_cached(peers) -> None:
    calls: list[float] = []
    p = peers({"/api/node/capabilities": (200, _caps("ready"))})
    orig = p.routes

    class Counting(dict):
        def get(self, key, default=None):
            calls.append(time.time())
            return orig.get(key, default)

    p.routes = Counting()
    _coord, cat = _catalogue(MeshPeer(name="home-pc", url=p.url))
    t0 = time.perf_counter()
    first = cat.snapshot()  # returns at once with what is known, and starts a fetch
    assert time.perf_counter() - t0 < 0.2
    assert first[0]["state"] == "configured"
    for _ in range(100):
        if cat.snapshot(refresh=False)[0]["state"] == "ready":
            break
        time.sleep(0.02)
    assert cat.snapshot(refresh=False)[0]["state"] == "ready"
    n = len(calls)
    for _ in range(5):
        cat.snapshot()
        cat.state_of("home-pc")
    time.sleep(0.1)
    assert len(calls) == n  # within the TTL nothing is fetched again


def test_scheduler_skips_and_refuses_unauthorized_peers(peers) -> None:
    locked = peers({"/api/node/capabilities": (401, {}), "/health": (200, {"status": "ok", "tier_level": 3})})
    coord, cat = _catalogue(MeshPeer(name="locked-pc", url=locked.url, tier=3))
    cat.refresh_now()
    # /health is public, so the peer looks online, but it refuses this node's token: never picked in Auto...
    assert coord.select_remote_peer(SpecialistRole.CODER, 0) is None
    # ...and refused, with the reason, when forced
    coord.set_preferred_node("locked-pc")
    with pytest.raises(ForcedPeerUnavailable, match="refuses this node's access token"):
        coord.select_remote_peer(SpecialistRole.CODER, 0)


# -- route preview = the scheduler's decision ---------------------------------------------------------------
def _health(name: str, url: str, online: bool) -> PeerHealth:
    return PeerHealth(name=name, url=url, online=online, tier_level=3 if online else None, vram_free_gb=20.0,
                      checked_at=time.time(), error=None if online else "refused")


def _matrix_app(tmp_path: Path, monkeypatch):
    peers_ = [
        MeshPeer(name="gpu-box", url="http://gpu-box.invalid:8000", tier=3),
        MeshPeer(name="down-box", url="http://down-box.invalid:8000", tier=3),
        MeshPeer(name="locked-box", url="http://locked-box.invalid:8000", tier=3),
        MeshPeer(name="writer-box", url="http://writer-box.invalid:8000", tier=3, roles=[SpecialistRole.WRITER]),
    ]
    online = {"gpu-box": True, "down-box": False, "locked-box": True, "writer-box": True}
    monkeypatch.setattr(MeshCoordinator, "probe_peer",
                        lambda self, peer, client=None: _health(peer.name, peer.base_url, online[peer.name]))

    def fake_invoke(self, peer, role, prompt, **kw):
        out = f"answer from {peer.name}"
        return StepResult(role=role, model_id=f"{peer.name}/{role.value}", output=out,
                          compressed_summary=HandoffPacket.compress_text(out), ttft_ms=1, generation_time_ms=1,
                          swap_time_ms=0, tokens_per_second=1, prompt_tokens=1, completion_tokens=1)

    monkeypatch.setattr(MeshCoordinator, "invoke_remote", fake_invoke)
    mesh = MeshCoordinator(peers=peers_)
    app = _app(tmp_path, mesh=mesh)
    ctx = app.state.ctx
    # the catalogue as the background fetch would have left it (no network in this test)
    ctx.peer_catalogue._entries = {}
    states = {"gpu-box": "ready", "down-box": "offline", "locked-box": "unauthorized", "writer-box": "ready"}
    monkeypatch.setattr(ctx.peer_catalogue, "state_of", lambda name: states.get(name))
    mesh.peer_states = ctx.peer_catalogue.state_of
    return app, mesh


_PROMPTS = ["Write a python script that sums a list", "Analizza questi dati e scrivi un riassunto", "ciao"]
_PREFS = ["auto", "local", "gpu-box", "down-box", "locked-box", "writer-box", "ghost-box"]


def test_preview_equals_the_scheduler_on_a_matrix(tmp_path: Path, monkeypatch) -> None:
    app, mesh = _matrix_app(tmp_path, monkeypatch)
    pipeline = app.state.ctx.state["pipeline"]
    checked = 0
    for pref in _PREFS:
        mesh.set_preferred_node(pref)
        for prompt in _PROMPTS:
            for images in (False, True):
                for roles in (None, [SpecialistRole.WRITER], [SpecialistRole.REASONER, SpecialistRole.CODER]):
                    preview = pipeline.preview_route(prompt, has_images=images, explicit_roles=roles)
                    kwargs: dict[str, Any] = dict(attached_images=["data:image/png;base64,AAAA"] if images else None,
                                                  use_router_model=False, explicit_roles=roles, max_tokens=64)
                    if preview.refusal:
                        with pytest.raises(ForcedPeerUnavailable) as exc:
                            pipeline.run(prompt, **kwargs)
                        assert str(exc.value) == preview.refusal, (pref, prompt, images, roles)
                    else:
                        res = pipeline.run(prompt, **kwargs)
                        ran = [(s.role, s.model_id) for s in res.steps]
                        predicted = [(st.role, f"{st.peer.name}/{st.role.value}" if st.peer else st.local_model.id)
                                     for st in preview.steps]
                        assert ran == predicted, (pref, prompt, images, roles)
                    checked += 1
    assert checked == len(_PREFS) * len(_PROMPTS) * 2 * 3


def test_preview_api_reports_node_model_and_why(tmp_path: Path, monkeypatch) -> None:
    app, mesh = _matrix_app(tmp_path, monkeypatch)
    c = TestClient(app)
    mesh.set_preferred_node("gpu-box")
    r = c.post("/api/route/preview", json={"prompt": "Write a python script", "roles": ["coder"]}).json()
    assert r["where"] == "peer" and r["node"] == "gpu-box" and r["reason"] == "forced_peer" and not r["refused"]
    assert r["mesh"] is True and r["message"]
    # images are answered here, and the preview says so instead of naming the forced node
    r = c.post("/api/route/preview", json={"prompt": "what is this", "attachments": "images"}).json()
    assert r["where"] == "local" and r["reason"] == "vision_local"
    # a what-if target, without changing the saved one
    r = c.post("/api/route/preview", json={"prompt": "hi", "node": "local"}).json()
    assert r["where"] == "local" and r["reason"] == "local_only" and mesh.preferred_node == "gpu-box"
    # a Create mode runs on this node; on-device runs in the browser
    assert c.post("/api/route/preview", json={"mode": "image"}).json()["reason"] == "media_local"
    assert c.post("/api/route/preview", json={"mode": "on_device"}).json()["where"] == "device"


@pytest.mark.parametrize("pref, needle", [("down-box", "which is offline"),
                                          ("locked-box", "refuses this node's access token"),
                                          ("ghost-box", "no longer configured")])
def test_forced_unusable_node_preview_and_send_give_the_same_refusal(tmp_path: Path, monkeypatch, pref, needle) -> None:
    app, mesh = _matrix_app(tmp_path, monkeypatch)
    mesh.set_preferred_node(pref)
    c = TestClient(app)
    preview = c.post("/api/route/preview", json={"prompt": "Write a python script", "session_id": "s1"}).json()
    assert preview["refused"] is True and preview["where"] == "refused"
    assert needle in preview["refusal"] and preview["message"] == preview["refusal"]
    assert "Nothing was sent" in preview["refusal"]  # never a claimed local fallback
    sent = c.post("/api/run/stream", json={"prompt": "Write a python script", "session_id": "s1"})
    assert sent.status_code == 503
    assert sent.json()["detail"] == preview["refusal"]
    # nothing ran and the chat is free for the next send
    assert c.get("/api/run/status/s1").json()["status"] == "idle"


def test_forced_offline_real_socket(tmp_path: Path) -> None:
    """End to end with a real closed port (no monkeypatching): preview and send refuse with one message."""
    mesh = MeshCoordinator(peers=[MeshPeer(name="home-pc", url=_closed_port_url(), tier=3)], preferred_node="home-pc",
                           health_timeout_s=0.5)
    c = TestClient(_app(tmp_path, mesh=mesh))
    preview = c.post("/api/route/preview", json={"prompt": "hello"}).json()
    assert preview["refused"] and "home-pc" in preview["refusal"]
    sent = c.post("/api/run/stream", json={"prompt": "hello", "session_id": "s2"})
    assert sent.status_code == 503 and sent.json()["detail"] == preview["refusal"]


def test_preview_without_mesh_is_local(tmp_path: Path) -> None:
    c = TestClient(_app(tmp_path))
    r = c.post("/api/route/preview", json={"prompt": "Write a python script"}).json()
    assert r["mesh"] is False and r["where"] == "local" and r["model"]
    assert all(st["where"] == "local" for st in r["steps"])


# -- review findings ----------------------------------------------------------------------------------------
def test_api_scope_token_peer_is_limited_and_still_used(peers) -> None:
    """A peer reached with an `api`-scope token (README: `--scope api` for other machines) answers 403 to the
    catalogue and /api/system, 200 to the model APIs: it keeps working, with limited info."""
    p = peers({"/api/node/capabilities": (403, {}), "/api/system": (403, {}),
               "/health": (200, {"status": "ok", "tier_level": 3}), "/v1/models": (200, {"data": [{"id": "big"}]})})
    coord, cat = _catalogue(MeshPeer(name="home-pc", url=p.url, tier=3, api_key="api-scope"))
    entry = cat.refresh_now()[0]
    assert entry["state"] == "limited"
    assert entry["functions"]["chat"]["models"][0]["id"] == "big"
    assert coord.select_remote_peer(SpecialistRole.CODER, 0).name == "home-pc"  # Auto still sends there
    coord.set_preferred_node("home-pc")
    assert coord.select_remote_peer(SpecialistRole.CODER, 0).name == "home-pc"  # and pinned too


def test_only_401_is_unauthorized_after_a_403(peers) -> None:
    p = peers({"/api/node/capabilities": (403, {}), "/api/system": (401, {}), "/v1/models": (401, {})})
    _coord, cat = _catalogue(MeshPeer(name="home-pc", url=p.url))
    assert cat.refresh_now()[0]["state"] == "unauthorized"


def test_voice_turn_pinned_to_an_unusable_peer_says_why(tmp_path: Path) -> None:
    mesh = MeshCoordinator(peers=[MeshPeer(name="home-pc", url=_closed_port_url(), tier=3)], preferred_node="home-pc",
                           health_timeout_s=0.5)
    c = TestClient(_app(tmp_path, mesh=mesh))
    r = c.post("/api/voice/turn", json={"text": "hello there", "lang": "en"})
    events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    errors = [e for e in events if e.get("type") == "error"]
    assert errors and "home-pc" in errors[0]["detail"] and "Nothing was sent" in errors[0]["detail"]


def test_one_malformed_peer_does_not_freeze_the_others(peers, monkeypatch) -> None:
    good = peers({"/api/node/capabilities": (200, _caps())})
    bad_caps = _caps()
    bad_caps["functions"]["chat"]["models"] = 5
    bad_caps["functions"]["chat"]["roles"] = "x"
    bad_caps["limits"] = {"k" * 500: 1, **{f"k{i}": i for i in range(100)}, "flag": True}
    bad = peers({"/api/node/capabilities": (200, bad_caps)})
    worse = peers({"/api/node/capabilities": (200, ["not", "a", "dict"])})
    _coord, cat = _catalogue(MeshPeer(name="good", url=good.url), MeshPeer(name="bad", url=bad.url),
                             MeshPeer(name="worse", url=worse.url))
    states = {e["name"]: e for e in cat.refresh_now()}
    assert states["good"]["state"] == "ready"
    assert states["bad"]["state"] == "ready" and states["bad"]["functions"]["chat"]["models"] == []
    limits = states["bad"]["limits"]
    assert len(limits) <= 24 and all(len(k) <= 40 for k in limits) and "flag" not in limits
    assert states["worse"]["state"] == "reachable"
    # whatever breaks while reading one peer marks that peer reachable, and the others still update
    import localmesh.mesh.catalogue as catmod

    def boom(_raw):
        raise TypeError("unexpected shape")

    monkeypatch.setattr(catmod, "_clean_functions", boom)
    cat.forget()
    states = {e["name"]: e for e in cat.refresh_now()}
    assert states["good"]["state"] == "reachable" and "unreadable" in states["good"]["error"]


def _drip_server(body_size: int, step_s: float) -> str:
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    port = srv.getsockname()[1]

    def serve() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return

            def handle(conn=conn) -> None:
                try:
                    conn.recv(4096)
                    conn.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {body_size}"
                                 "\r\n\r\n".encode())
                    sent = 0
                    while sent < body_size:
                        piece = b" " * min(65536, body_size - sent) if step_s == 0 else b" "
                        conn.sendall(piece)
                        sent += len(piece)
                        if step_s:
                            time.sleep(step_s)
                except OSError:
                    pass
                finally:
                    conn.close()

            threading.Thread(target=handle, daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    return f"http://127.0.0.1:{port}"


def test_slow_drip_peer_cannot_hold_refreshes() -> None:
    drip = _drip_server(100000, 0.2)
    _coord, cat = _catalogue(MeshPeer(name="drip", url=drip))
    cat.timeout_s = 0.5
    t0 = time.time()
    cat.refresh_in_background()
    for _ in range(60):
        if not cat._refreshing:
            break
        time.sleep(0.1)
    assert not cat._refreshing and time.time() - t0 < 3.0  # within twice the timeout, not 100000 drips
    entry = cat.snapshot(refresh=False)[0]
    assert entry["state"] == "reachable" and "slow" in entry["error"]


def test_oversized_peer_answer_is_cut() -> None:
    big = _drip_server(2 * 1024 * 1024, 0)
    _coord, cat = _catalogue(MeshPeer(name="big", url=big))
    entry = cat.refresh_now()[0]
    assert entry["state"] == "reachable" and "KB" in entry["error"]


def test_refreshing_flag_resets_even_when_the_refresh_fails(monkeypatch) -> None:
    _coord, cat = _catalogue(MeshPeer(name="home-pc", url=_closed_port_url()))
    monkeypatch.setattr(cat, "refresh_now", lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    cat.refresh_in_background()
    for _ in range(50):
        if not cat._refreshing:
            break
        time.sleep(0.02)
    assert not cat._refreshing


def test_removed_and_repaired_peers_are_not_kept(peers) -> None:
    locked = peers({"/api/node/capabilities": (401, {})})
    coord, cat = _catalogue(MeshPeer(name="home-pc", url=locked.url, api_key="old"),
                            MeshPeer(name="laptop", url=locked.url + "/x"))
    cat.refresh_now()
    assert cat.state_of("home-pc") == "unauthorized"
    # re-paired: a new token; the old "unauthorized" no longer applies, before any fetch
    coord.add_peer(MeshPeer(name="home-pc", url=locked.url, api_key="new"))
    snap = {e["name"]: e["state"] for e in cat.snapshot(refresh=False)}
    assert snap["home-pc"] == "configured" and cat.state_of("home-pc") is None
    coord.remove_peer("laptop")
    cat.refresh_now()
    assert "laptop" not in cat._entries


def test_create_mode_preview_names_a_remote_image_worker(tmp_path: Path) -> None:
    c = TestClient(_app(tmp_path, image_worker="http://gpu-box.invalid:8100"))
    r = c.post("/api/route/preview", json={"mode": "image"}).json()
    assert r["where"] == "worker" and r["node"] == "gpu-box.invalid" and r["reason"] == "media_worker"
    c2 = TestClient(_app(tmp_path / "b", image_worker="http://127.0.0.1:9"))
    r2 = c2.post("/api/route/preview", json={"mode": "image"}).json()
    assert r2["where"] == "local" and r2["reason"] == "media_local"

