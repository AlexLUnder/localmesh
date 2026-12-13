"""Media jobs forwarded to an allowed GPU node (#151, D8).

Two LocalMesh apps in one process: the entry node ("home-pc") and the GPU node ("gpu-node", a second app with fake
GPU workers). The entry node's HTTP to the peer goes through a transport that hands each request to the peer app
(TestClient), so the real routes, auth and job log of both nodes run; no GPU, no network.
"""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.mesh import forward as fwd_mod
from localmesh.mesh.catalogue import PeerCatalogue
from localmesh.mesh.coordinator import MeshPeer
from localmesh.mesh.forward import MediaForwarder, safe_name
from localmesh.runtime.gpu_governor import GpuGovernor

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
MP3 = b"ID3\x04fake-mp3-bytes"
MP4 = b"\x00\x00\x00\x18ftypmp42fake-video"

ENTRY_TOKEN = "entry-main-token-0123456789"
PEER_MAIN_TOKEN = "gpu-node-main-token-0123456789"
OTHER_PEER_TOKEN = "laptop-token-0123456789"


# -- fake GPU workers (the GPU node's) ---------------------------------------------------------------------
class FakeTenant:
    def __init__(self, name: str, loaded: bool = False) -> None:
        self.name, self.loaded = name, loaded

    def is_loaded(self) -> bool:
        return self.loaded

    def busy(self) -> bool:
        return False

    def release(self) -> None:
        self.loaded = False

    def prepare(self) -> None:
        self.loaded = True


class FakeMusic(FakeTenant):
    model = "acestep-fake"

    def __init__(self) -> None:
        super().__init__("music")
        self.bodies: list[dict] = []
        self.gate: Optional[threading.Event] = None
        self.rendering = threading.Event()

    def generate_song(self, body):
        self.bodies.append(body)
        self.rendering.set()
        if self.gate is not None:
            self.gate.wait(10)
        return MP3, "audio/mpeg"

    def cancel(self):
        if self.gate is not None:
            self.gate.set()


class FakeVideo(FakeTenant):
    def __init__(self) -> None:
        super().__init__("video")
        self.bodies: list[dict] = []

    def generate(self, body):
        self.bodies.append(body)
        return MP4

    def progress(self) -> float:
        return 0.5

    def cancel(self):
        return None


class FakeImages:
    url = "http://127.0.0.1:1"
    last_error = ""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        return {"png": PNG, "elapsed_s": 0.1, "waited_s": 0.0}

    def health(self):
        return {"ok": True}


def _plan(prompt: str) -> dict:
    return {"title": "Sea song", "caption": "calm piano", "lyrics": "[Instrumental]", "language": "en",
            "duration": 30, "bpm": 90}


# -- the two nodes -----------------------------------------------------------------------------------------
class Wire:
    """Routes the entry node's HTTP by host: gpu-node -> the peer app, laptop -> no answer. Records every request
    the entry node sends (headers and body), and can make a host unreachable or a path fail."""

    def __init__(self) -> None:
        self.apps: dict[str, Any] = {}
        self.down: set[str] = set()
        self.sent: list[httpx.Request] = []
        self.fail_paths: dict[str, int] = {}  # path prefix -> HTTP status answered instead (once each)
        self.lose_answer: set[str] = set()  # path prefixes: the peer gets the request, its answer is lost (once)
        self.hold: dict[str, threading.Event] = {}  # path prefix -> the request waits for the event (a slow peer)
        self.rewrite: Optional[Callable[[httpx.Request, bytes], bytes]] = None  # changes a peer's answer body

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.sent.append(req)
        host = req.url.host
        if host in self.down or host not in self.apps:
            raise httpx.ConnectError("connection refused", request=req)
        for prefix, status in list(self.fail_paths.items()):
            if req.url.path.startswith(prefix):
                self.fail_paths.pop(prefix)
                return httpx.Response(status, json={"detail": "boom"})
        for prefix, ev in list(self.hold.items()):
            if req.url.path.startswith(prefix) and req.method == "POST":
                ev.wait(10)
        tc = TestClient(self.apps[host], base_url=f"http://{host}", raise_server_exceptions=False)
        r = tc.request(req.method, str(req.url), headers={k: v for k, v in req.headers.items() if k != "host"},
                       content=req.content)
        for prefix in list(self.lose_answer):
            if req.url.path.startswith(prefix):
                self.lose_answer.discard(prefix)
                raise httpx.ReadTimeout("the answer was lost", request=req)
        headers = {k: v for k, v in r.headers.items() if k.lower() not in ("content-encoding", "content-length",
                                                                          "transfer-encoding")}
        body = self.rewrite(req, r.content) if self.rewrite is not None else r.content
        return httpx.Response(r.status_code, headers=headers, content=body)

    def client(self, base_url: str = "", timeout: Any = 5.0) -> httpx.Client:
        return httpx.Client(base_url=base_url, transport=httpx.MockTransport(self.handler), timeout=timeout)


@pytest.fixture()
def wire(monkeypatch):
    w = Wire()
    monkeypatch.setattr(MediaForwarder, "default_client_factory",
                        staticmethod(lambda peer, timeout: w.client(peer.base_url, timeout)))
    monkeypatch.setattr(PeerCatalogue, "http_factory", staticmethod(lambda timeout_s: w.client(timeout=timeout_s)))
    monkeypatch.setattr(MediaForwarder, "poll_s", 0.03)
    monkeypatch.setattr(MediaForwarder, "offline_recheck_s", 0.0)
    return w


def _gpu_node(tmp: Path, *, video: bool = True, images: bool = True, music: Optional[FakeMusic] = None):
    """The GPU node: its own home, token, fake workers."""
    tenants: dict[str, Any] = {"llm": FakeTenant("llm", loaded=True), "music": music or FakeMusic()}
    if video:
        tenants["video"] = FakeVideo()
    if images:
        tenants["flux"] = FakeTenant("flux")
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    d = tmp / "gpu-node"
    d.mkdir(parents=True, exist_ok=True)
    app = create_app(mock=True, db_path=d / "db.sqlite", governor=gov, auth_token=PEER_MAIN_TOKEN,
                     devices_path=d / "devices.json")
    app.state.ctx.music_writer = _plan
    if images:
        app.state.ctx.images = FakeImages()
    _dev, token = app.state.ctx.device_tokens.add("home-pc", "peer")  # what pairing gives the entry node
    return app, token


def _home_pc(tmp: Path, peer_token: str, *, name: str = "home-pc"):
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    app = create_app(mock=True, db_path=d / "db.sqlite", auth_token=ENTRY_TOKEN, devices_path=d / "devices.json")
    coord = app.state.ctx.mesh_coord
    if not any(p.name == "gpu-node" for p in coord.peers):
        coord.add_peer(MeshPeer(name="gpu-node", url="http://gpu-node:8000", api_key=peer_token))
        coord.add_peer(MeshPeer(name="laptop", url="http://laptop:8000", api_key=OTHER_PEER_TOKEN))
        coord.save_state(app.state.ctx.mesh_state_path)
    return app


def _owner(app) -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {ENTRY_TOKEN}"})


def _allow(client: TestClient, kind: str, mode: str = "on", peer: str = "gpu-node") -> dict:
    r = client.put("/api/mesh/forward", json={"peer": peer, "kind": kind, "mode": mode})
    assert r.status_code == 200, r.text
    return r.json()


def _until(cond: Callable[[], Any], timeout: float = 8.0) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = cond()
        if v:
            return v
        time.sleep(0.02)
    return cond()


def _activity(client: TestClient, job_id: str) -> dict:
    return next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == job_id)


@pytest.fixture()
def nodes(tmp_path, wire):
    peer, token = _gpu_node(tmp_path)
    wire.apps["gpu-node"] = peer
    entry = _home_pc(tmp_path, token)
    return entry, peer, token


# -- allowed vs not allowed ----------------------------------------------------------------------------------
def test_nothing_is_forwarded_until_the_owner_allows_it(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    # off by default: the entry node has no music worker, so the song is refused here and the peer sees nothing
    r = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-1"})
    assert r.status_code == 404
    assert not peer.state.ctx.music_jobs and not [q for q in wire.sent if q.url.path == "/api/music"]
    assert c.post("/api/route/preview", json={"mode": "music"}).json()["where"] == "local"
    # only the owner changes it: a device token of the entry node cannot
    _dev, dev_token = entry.state.ctx.device_tokens.add("phone", "full")
    phone = TestClient(entry, headers={"Authorization": f"Bearer {dev_token}"})
    assert phone.put("/api/mesh/forward", json={"peer": "gpu-node", "kind": "music", "mode": "on"}).status_code == 403
    assert phone.get("/api/mesh/forward").json()["can_edit"] is False
    # only LocalMesh peers that exist, only known kinds and modes
    assert c.put("/api/mesh/forward", json={"peer": "nobody", "kind": "music", "mode": "on"}).status_code == 404
    assert c.put("/api/mesh/forward", json={"peer": "gpu-node", "kind": "chat", "mode": "on"}).status_code == 400
    state = _allow(c, "music")
    assert state["rules"] == {"music": {"peer": "gpu-node", "mode": "on"}} and state["can_edit"] is True
    prev = c.post("/api/route/preview", json={"mode": "music"}).json()
    assert prev["where"] == "peer" and prev["node"] == "gpu-node" and prev["reason"] == "media_forward"
    # images stay here: only the allowed kind goes
    assert c.post("/api/route/preview", json={"mode": "image"}).json()["where"] in ("local", "worker")
    r = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-1"})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["forwarded"]["peer"] == "gpu-node" and job["node"] == "gpu-node"
    assert _until(lambda: c.get(f"/api/music/{job['id']}").json()["status"] == "completed")
    assert len(peer.state.ctx.music_jobs) == 1
    # the rule is in the mesh config and survives a restart of the entry node; a removed peer loses it
    saved = (entry.state.ctx.mesh_state_path).read_text()
    assert '"media_forward"' in saved and '"gpu-node"' in saved
    assert c.delete("/api/mesh/peers/gpu-node").status_code == 200
    assert c.get("/api/mesh/forward").json()["rules"] == {}


# -- refusals equal the preview ----------------------------------------------------------------------------------
def test_an_offline_peer_is_refused_with_the_preview_words(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    wire.down.add("gpu-node")
    r = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-off"})
    assert r.status_code == 503
    prev = c.post("/api/route/preview", json={"mode": "music"}).json()
    assert prev["refused"] is True and prev["reason"] == "forward_offline"
    assert r.json()["detail"] == prev["refusal"] == prev["message"]
    assert "gpu-node" in prev["refusal"] and "offline" in prev["refusal"] and "Nothing was sent" in prev["refusal"]
    # nothing recorded: no job, no chat turn, no local fallback
    assert not entry.state.ctx.job_log._exec("SELECT id FROM jobs")
    assert entry.state.ctx.store.get_session("chat-off") is None
    assert not peer.state.ctx.music_jobs


def test_unauthorized_and_missing_capability_are_refused_like_the_preview(tmp_path, wire) -> None:
    peer, _token = _gpu_node(tmp_path, video=False)
    wire.apps["gpu-node"] = peer
    entry = _home_pc(tmp_path, "a-wrong-token")
    c = _owner(entry)
    _allow(c, "music")
    r = c.post("/api/music", json={"prompt": "x"})
    prev = c.post("/api/route/preview", json={"mode": "music"}).json()
    assert r.status_code == 503 and prev["reason"] == "forward_unauthorized"
    assert r.json()["detail"] == prev["refusal"]
    # the right token, but the GPU node has no video worker
    good = _home_pc(tmp_path, _token, name="home-pc-2")
    g = _owner(good)
    _allow(g, "video")
    r = g.post("/v1/videos", json={"prompt": "waves", "session_id": "chat-v"})
    prev = g.post("/api/route/preview", json={"mode": "video"}).json()
    assert r.status_code == 503 and prev["reason"] == "forward_unable"
    assert r.json()["error"]["message"] == prev["refusal"] and "cannot make it" in prev["refusal"]


def test_prefer_falls_back_here_and_says_so(tmp_path, wire) -> None:
    peer, token = _gpu_node(tmp_path)
    wire.apps["gpu-node"] = peer
    d = tmp_path / "home-pc"
    d.mkdir()
    gov = GpuGovernor({"llm": FakeTenant("llm", loaded=True), "music": FakeMusic()}, "llm", min_default_s=0,
                      quiet_s=0, log=lambda m: None, background=False)
    entry = create_app(mock=True, db_path=d / "db.sqlite", governor=gov, auth_token=ENTRY_TOKEN,
                       devices_path=d / "devices.json")
    entry.state.ctx.music_writer = _plan
    entry.state.ctx.mesh_coord.add_peer(MeshPeer(name="gpu-node", url="http://gpu-node:8000", api_key=token))
    c = _owner(entry)
    _allow(c, "music", mode="prefer")
    wire.down.add("gpu-node")
    r = c.post("/api/music", json={"prompt": "a song"})
    assert r.status_code == 200
    assert r.json()["localmesh_route_notice"] == "gpu-node is offline: made on this node instead."
    assert "forwarded" not in r.json()  # made here
    prev = c.post("/api/route/preview", json={"mode": "music"}).json()
    assert prev["where"] == "local" and prev["fallback"] is True and prev["message"] == r.json()["localmesh_route_notice"]


# -- idempotent forward ------------------------------------------------------------------------------------------
def test_a_retried_or_resent_forward_never_renders_twice(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    music = peer.state.ctx.gov.tenants["music"]
    music.gate = threading.Event()
    hdr = {"Idempotency-Key": "tap-1"}
    a = c.post("/api/music", json={"prompt": "piano", "session_id": "chat-i"}, headers=hdr).json()
    b = c.post("/api/music", json={"prompt": "piano", "session_id": "chat-i"}, headers=hdr).json()
    assert a["id"] == b["id"] and b["idempotent_replay"] is True
    fw: MediaForwarder = entry.state.ctx.forwarder
    job = fw.get(a["id"])
    first_remote = job.remote_id
    keys = {q.headers.get("idempotency-key") for q in wire.sent if q.url.path == "/api/music"}
    assert keys == {f"forward:{a['id']}"}  # derived from the entry job id
    fw._submit(job)  # a reconnect sends the same request again: the peer answers with the same job
    assert job.remote_id == first_remote
    music.gate.set()
    assert _until(lambda: c.get(f"/api/music/{a['id']}").json()["status"] == "completed")
    assert len(music.bodies) == 1 and len(peer.state.ctx.music_jobs) == 1


# -- Stop --------------------------------------------------------------------------------------------------------
def test_stop_is_forwarded_and_mirrored(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    started, release = threading.Event(), threading.Event()

    def slow_writer(prompt):
        started.set()
        release.wait(10)
        return _plan(prompt)

    peer.state.ctx.music_writer = slow_writer
    jid = c.post("/api/music", json={"prompt": "piano", "session_id": "chat-s"}).json()["id"]
    assert started.wait(5)
    rid = entry.state.ctx.forwarder.get(jid).remote_id
    r = c.post(f"/api/jobs/music/{jid}/cancel").json()
    assert r["status"] == "stop_requested" and r["stop"]["state"] == "stop_requested"
    # the GPU node got the Stop; nobody says "stopped" before its job ended
    assert peer.state.ctx.music_jobs[rid]["stop"]["state"] == "stop_requested"
    assert _activity(c, jid)["status"] == "stop_requested"
    release.set()
    assert _until(lambda: _activity(c, jid)["status"] == "stopped")
    row = entry.state.ctx.job_log.get(jid)
    assert row["state"] == "cancelled" and row["stop_state"] == "stopped"
    msgs = entry.state.ctx.store.get_session("chat-s")["messages"]
    assert msgs[-1]["telemetry"]["status"] == "cancelled"
    assert c.post(f"/api/jobs/music/{jid}/cancel").status_code == 409


def test_a_stop_the_peer_refuses_is_stop_failed_here(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    music = peer.state.ctx.gov.tenants["music"]
    music.gate = threading.Event()
    music.cancel = lambda: "The music worker refused the stop (HTTP 500)."  # type: ignore[method-assign]
    jid = c.post("/api/music", json={"prompt": "piano"}).json()["id"]
    assert music.rendering.wait(5)
    _until(lambda: entry.state.ctx.forwarder.get(jid).status == "running")
    r = c.post(f"/api/jobs/music/{jid}/cancel").json()
    assert r["stop"]["state"] == "stop_failed" and "refused the stop" in r["stop"]["reason"]
    assert r["stop"]["reason"].startswith("gpu-node:")
    music.gate.set()


# -- the result on the entry node -------------------------------------------------------------------------------
def test_the_result_is_copied_into_the_entry_library_and_linked_to_the_chat(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    jid = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-r"}).json()["id"]
    snap = _until(lambda: (lambda s: s if s["status"] == "completed" else None)(c.get(f"/api/music/{jid}").json()))
    assert snap and snap["library_id"] == jid and snap["title"] == "Sea song" and snap["file"] == "song.mp3"
    # one id: the job, the library item, the file, Activity and the chat
    meta = c.get(f"/api/library/{jid}").json()
    assert meta["kind"] == "music" and meta["session_id"] == "chat-r" and meta["files"] == ["song.mp3"]
    assert meta["extra"]["forwarded"]["peer"] == "gpu-node" and meta["extra"]["forwarded"]["job_id"] == jid
    assert c.get(f"/api/music/{jid}/content").content == MP3
    act = _activity(c, jid)
    assert act["status"] == "completed" and act["node"] == "gpu-node" and act["library_id"] == jid
    assert act["forwarded"]["copy"] == "copied" and act["forwarded"]["remote_id"]
    phases = [p["phase"] for p in act["phases"]]
    assert phases[0] == "forward" and "transfer" in phases and phases[-1] == "save"
    msgs = entry.state.ctx.store.get_session("chat-r")["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"] == "a sea song" and msgs[1]["telemetry"]["library_ids"] == [jid]
    row = entry.state.ctx.job_log.get(jid)
    assert row["state"] == "completed" and row["forward"]["peer"] == "gpu-node"
    # the peer kept no chat: the chat id was never sent
    assert peer.state.ctx.store.get_session("chat-r") is None


def test_videos_and_images_come_back_too(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "video")
    _allow(c, "images")
    vid = c.post("/v1/videos", json={"prompt": "waves", "seconds": "3", "session_id": "chat-v"}).json()
    assert vid["object"] == "video" and vid["forwarded"]["peer"] == "gpu-node"
    assert _until(lambda: c.get(f"/v1/videos/{vid['id']}").json()["status"] == "completed")
    assert c.get(f"/v1/videos/{vid['id']}/content").content == MP4
    assert peer.state.ctx.gov.tenants["video"].bodies[0]["num_frames"] == 24 * 3 + 1
    # an image: the same synchronous answer as a local one, from the copy in this node's library
    r = c.post("/v1/images/generations", json={"prompt": "a fox", "size": "512x512", "session_id": "chat-img"})
    assert r.status_code == 200, r.text
    data = r.json()
    assert base64.b64decode(data["data"][0]["b64_json"]) == PNG and data["localmesh_node"] == "gpu-node"
    lib_id = data["data"][0]["localmesh_library_id"]
    assert entry.state.ctx.library.get(lib_id)["kind"] == "image"
    assert peer.state.ctx.images.prompts == ["a fox"]


def test_parts_come_back_with_their_files(nodes, wire, monkeypatch) -> None:
    from localmesh.runtime import cad as cad_mod

    entry, peer, _token = nodes

    def fake_run(self, chat):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "part.scad").write_text("cube(10);")
        (self.out_dir / "part.stl").write_bytes(b"solid part\nendsolid part\n")
        self.files = ["part.scad", "part.stl"]
        self.report = {"size_mm": [10, 10, 10]}
        self.summary = "a cube"
        self.status = "done"

    monkeypatch.setattr(cad_mod, "find_openscad", lambda bin_dir=None: "/usr/bin/openscad")
    monkeypatch.setattr(cad_mod, "cad_status", lambda bin_dir=None: {"available": True, "node": True, "hint": ""})
    monkeypatch.setattr(cad_mod.CadJob, "run", fake_run)
    c = _owner(entry)
    _allow(c, "parts")
    job = c.post("/api/cad/jobs", json={"prompt": "a cube", "session_id": "chat-p"}).json()
    assert job["forwarded"]["peer"] == "gpu-node"
    done = _until(lambda: (lambda s: s if s["status"] == "done" else None)(c.get(f"/api/cad/jobs/{job['id']}").json()))
    assert done and sorted(done["files"]) == ["part.scad", "part.stl"] and done["code"] == "cube(10);"
    assert done["report"] == {"size_mm": [10, 10, 10]} and done["summary"] == "a cube"
    assert c.get(f"/api/cad/jobs/{job['id']}/files/part.stl").content.startswith(b"solid part")
    assert entry.state.ctx.library.get(f"part_{job['id']}")["session_id"] == "chat-p"


def test_a_failed_download_is_not_copied_until_retry_copy(nodes, wire, monkeypatch) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    wire.fail_paths["/api/library/"] = 500  # the file download fails once
    jid = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-d"}).json()["id"]
    snap = _until(lambda: (lambda s: s if s["status"] == "not_copied" else None)(c.get(f"/api/music/{jid}").json()))
    assert snap, c.get(f"/api/music/{jid}").json()
    assert "Done on gpu-node, not copied here" in snap["error"]["message"]
    act = _activity(c, jid)
    assert act["status"] == "not_copied" and act["forwarded"]["copy"] == "failed" and act["library_id"] is None
    assert entry.state.ctx.library.get(jid) is None  # never a fake success
    assert c.get(f"/api/music/{jid}/content").status_code == 404
    msgs = entry.state.ctx.store.get_session("chat-d")["messages"]
    assert msgs[-1]["telemetry"]["status"] == "not_copied" and "not copied" in msgs[-1]["content"]
    # size cap: a file larger than allowed is refused the same way
    monkeypatch.setitem(fwd_mod.MAX_FILE_BYTES, "music", 4)
    assert c.post(f"/api/jobs/music/{jid}/copy").json()["copy"] == "copying"
    assert _until(lambda: _activity(c, jid)["status"] == "not_copied" and "larger than" in
                  (_activity(c, jid)["forwarded"]["copy_error"] or ""))
    monkeypatch.setitem(fwd_mod.MAX_FILE_BYTES, "music", 200 * 1024**2)
    r = c.post(f"/api/jobs/music/{jid}/copy")
    assert r.status_code == 200
    assert _until(lambda: _activity(c, jid)["status"] == "completed")
    assert c.get(f"/api/music/{jid}/content").content == MP3
    msgs = entry.state.ctx.store.get_session("chat-d")["messages"]
    assert msgs[-1]["telemetry"]["status"] == "completed" and msgs[-1]["telemetry"]["library_ids"] == [jid]
    assert len(peer.state.ctx.music_jobs) == 1  # copied again, never rendered again
    assert c.post(f"/api/jobs/music/{jid}/copy").status_code == 409  # nothing left to copy


# -- restart ----------------------------------------------------------------------------------------------------
def test_an_entry_restart_resumes_polling_instead_of_interrupting(tmp_path, wire) -> None:
    peer, token = _gpu_node(tmp_path)
    wire.apps["gpu-node"] = peer
    entry = _home_pc(tmp_path, token)
    c = _owner(entry)
    _allow(c, "music")
    music = peer.state.ctx.gov.tenants["music"]
    music.gate = threading.Event()
    jid = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-x"}).json()["id"]
    assert music.rendering.wait(5)
    # the entry node stops (its polling ends, its instance lock goes) while the GPU node keeps composing
    entry.state.ctx.forwarder.close()
    entry.state.ctx.job_log.close()
    entry2 = _home_pc(tmp_path, token)
    rec = entry2.state.ctx.job_log.last_reconcile
    assert rec["forwarded"] == [jid] and jid not in rec["interrupted"]
    c2 = _owner(entry2)
    assert _activity(c2, jid)["status"] in ("running", "queued")
    music.gate.set()
    assert _until(lambda: c2.get(f"/api/music/{jid}").json()["status"] == "completed")
    assert c2.get(f"/api/music/{jid}/content").content == MP3
    assert len(music.bodies) == 1 and len(peer.state.ctx.music_jobs) == 1
    msgs = entry2.state.ctx.store.get_session("chat-x")["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["telemetry"]["library_ids"] == [jid]


def test_a_job_the_peer_no_longer_knows_is_interrupted_after_a_restart(tmp_path, wire) -> None:
    peer, token = _gpu_node(tmp_path)
    wire.apps["gpu-node"] = peer
    entry = _home_pc(tmp_path, token)
    c = _owner(entry)
    _allow(c, "music")
    music = peer.state.ctx.gov.tenants["music"]
    music.gate = threading.Event()
    jid = c.post("/api/music", json={"prompt": "a sea song"}).json()["id"]
    assert music.rendering.wait(5)
    entry.state.ctx.forwarder.close()
    entry.state.ctx.job_log.close()
    # the GPU node restarted too: a fresh node that never saw the job
    peer2, token2 = _gpu_node(tmp_path / "fresh")
    wire.apps["gpu-node"] = peer2
    gpu = next(p for p in entry.state.ctx.mesh_coord.peers if p.name == "gpu-node")
    gpu.api_key = token2  # paired again with the fresh node
    entry.state.ctx.mesh_coord.save_state(entry.state.ctx.mesh_state_path)
    entry2 = _home_pc(tmp_path, token2)
    c2 = _owner(entry2)
    assert _until(lambda: _activity(c2, jid)["status"] == "interrupted")
    assert "no longer knows this job" in _activity(c2, jid)["error"]
    music.gate.set()


# -- mixed versions ------------------------------------------------------------------------------------------------
def test_an_older_peer_is_limited_but_works_through_its_media_routes(tmp_path, wire) -> None:
    peer, token = _gpu_node(tmp_path)
    # an older LocalMesh: no capability catalogue, no job status route
    peer.router.routes = [r for r in peer.router.routes
                          if getattr(r, "path", "") not in ("/api/node/capabilities", "/api/jobs/{kind}/{job_id}")]
    wire.apps["gpu-node"] = peer
    entry = _home_pc(tmp_path, token)
    c = _owner(entry)
    _allow(c, "video")
    vid = c.post("/v1/videos", json={"prompt": "waves", "session_id": "chat-old"}).json()
    assert vid["forwarded"]["limited"] is True, vid
    prev = c.post("/api/route/preview", json={"mode": "video"}).json()
    assert prev["where"] == "peer" and prev["reason"] == "media_forward_limited" and prev["limited"] is True
    assert "older LocalMesh" in prev["message"]
    assert _until(lambda: c.get(f"/v1/videos/{vid['id']}").json()["status"] == "completed")
    assert c.get(f"/v1/videos/{vid['id']}/content").content == MP4
    assert _activity(c, vid["id"])["forwarded"]["limited"] is True
    # its own routes only: never the job status route it does not have
    assert not [q for q in wire.sent if q.url.path.startswith("/api/jobs/video/")]
    # an older node's image: the answer itself carries it; it cannot be stopped there
    _allow(c, "images")
    r = c.post("/v1/images/generations", json={"prompt": "a fox", "size": "512x512"})
    assert r.status_code == 200, r.text
    assert base64.b64decode(r.json()["data"][0]["b64_json"]) == PNG
    assert not [q for q in wire.sent if q.headers.get("x-localmesh-async")]


def test_an_older_peer_without_the_media_route_is_refused(tmp_path, wire) -> None:
    peer, token = _gpu_node(tmp_path)
    peer.router.routes = [r for r in peer.router.routes
                          if getattr(r, "path", "") not in ("/api/node/capabilities", "/api/jobs/{kind}/{job_id}",
                                                            "/api/music", "/api/music/{music_id}")]
    wire.apps["gpu-node"] = peer
    entry = _home_pc(tmp_path, token)
    c = _owner(entry)
    _allow(c, "music")
    r = c.post("/api/music", json={"prompt": "x"})
    prev = c.post("/api/route/preview", json={"mode": "music"}).json()
    assert r.status_code == 503 and prev["reason"] == "forward_unable"
    assert r.json()["detail"] == prev["refusal"]


# -- security -------------------------------------------------------------------------------------------------------
def test_no_token_but_the_peers_own_ever_reaches_it(nodes, wire) -> None:
    entry, peer, token = nodes
    c = _owner(entry)
    _allow(c, "music")
    _allow(c, "images")
    jid = c.post("/api/music", json={"prompt": "a sea song", "session_id": "secret-chat-id"}).json()["id"]
    assert _until(lambda: c.get(f"/api/music/{jid}").json()["status"] == "completed")
    c.post("/v1/images/generations", json={"prompt": "a fox", "size": "512x512", "session_id": "secret-chat-id"})
    to_peer = [q for q in wire.sent if q.url.host == "gpu-node"]
    assert to_peer
    for q in to_peer:
        blob = (str(q.headers) + q.content.decode("utf-8", "replace") + str(q.url)).lower()
        assert ENTRY_TOKEN.lower() not in blob and OTHER_PEER_TOKEN.lower() not in blob
        assert "secret-chat-id" not in blob  # the chat stays on the entry node
        assert q.headers.get("authorization") == f"Bearer {token}"
    # the peer-scope token reaches only what forwarding needs on the GPU node
    p = TestClient(peer, headers={"Authorization": f"Bearer {token}"})
    assert p.get("/api/jobs/music/nothing").status_code == 404  # allowed (and unknown)
    assert p.get("/api/sessions").status_code == 403
    assert p.delete("/api/library/music_abcdef").status_code == 403
    assert p.put("/api/mesh/forward", json={"peer": "x", "kind": "music", "mode": "on"}).status_code == 403


def test_file_names_from_a_peer_are_sanitized() -> None:
    assert safe_name("../../etc/evil.png", "image") == "evil.png"
    assert safe_name("..\\..\\windows\\clip.mp4", "video") == "clip.mp4"
    assert safe_name(".hidden.mp3", "music") == "hidden.mp3"
    assert safe_name("a b?.stl", "part") == "a_b_.stl"
    assert safe_name("song.exe", "music") is None  # not a kind's file
    assert safe_name("....", "image") is None and safe_name("", "image") is None and safe_name(None, "image") is None
    long = safe_name("x" * 200 + ".png", "image")
    assert long is not None and len(long) == 64 and long.endswith(".png")


def test_unsafe_names_and_ids_never_become_paths(nodes, wire, monkeypatch, tmp_path) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    fw: MediaForwarder = entry.state.ctx.forwarder
    real = fw._remote_status

    def crafted(job):
        snap = real(job)
        if snap["state"] == "completed":
            snap["files"] = [{"library_id": "../../outside", "name": "song.mp3"},
                             {"library_id": "music_abcdef12", "name": "../../../evil.mp3"},
                             {"library_id": "music_abcdef12", "name": "/etc/passwd"}]
        return snap

    monkeypatch.setattr(fw, "_remote_status", crafted)
    jid = c.post("/api/music", json={"prompt": "x"}).json()["id"]
    assert _until(lambda: _activity(c, jid)["status"] == "not_copied")
    fetched = [q.url.path for q in wire.sent if "/files/" in q.url.path]
    assert fetched == ["/api/library/music_abcdef12/files/evil.mp3"]  # the traversal id was skipped, the name cleaned
    root = entry.state.ctx.library.root
    assert not list(root.parent.glob("evil*")) and not list(root.glob("evil*"))
    assert not [p for p in root.iterdir() if p.name.startswith(".forward-")]  # the temporary folder is gone


# -- review fixes ------------------------------------------------------------------------------------------------
def test_a_restart_during_retry_copy_is_not_copied_with_retry(tmp_path, wire) -> None:
    peer, token = _gpu_node(tmp_path)
    wire.apps["gpu-node"] = peer
    entry = _home_pc(tmp_path, token)
    c = _owner(entry)
    _allow(c, "music")
    wire.fail_paths["/api/library/"] = 500
    jid = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-rc"}).json()["id"]
    assert _until(lambda: _activity(c, jid)["status"] == "not_copied")
    # Retry copy was pressed and the copy had started (persisted "copying") when the entry node stopped
    job = entry.state.ctx.forwarder.get(jid)
    job.copy = "copying"
    job.persist()
    time.sleep(0.2)
    entry.state.ctx.forwarder.close()
    entry.state.ctx.job_log.close()
    entry2 = _home_pc(tmp_path, token)
    c2 = _owner(entry2)
    act = _activity(c2, jid)
    assert act["status"] == "not_copied" and act["forwarded"]["copy"] == "failed"
    assert "stopped while copying" in act["forwarded"]["copy_error"]
    r = c2.post(f"/api/jobs/music/{jid}/copy")
    assert r.status_code == 200, r.text
    assert _until(lambda: _activity(c2, jid)["status"] == "completed")
    assert c2.get(f"/api/music/{jid}/content").content == MP3
    assert len(peer.state.ctx.music_jobs) == 1


def test_a_job_the_peer_forgets_while_the_entry_runs_can_be_retried(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    music = peer.state.ctx.gov.tenants["music"]
    music.gate = threading.Event()
    jid = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-fg"}).json()["id"]
    assert music.rendering.wait(5)
    rid = entry.state.ctx.forwarder.get(jid).remote_id
    wire.fail_paths[f"/api/jobs/music/{rid}"] = 404  # the GPU node answers it no longer knows the job
    assert _until(lambda: _activity(c, jid)["status"] == "interrupted")
    act = _activity(c, jid)
    assert act["retryable"] is True and act["retried_by"] is None and "use Retry" in act["error"]
    music.gate.set()
    r = c.post(f"/api/jobs/music/{jid}/retry")
    assert r.status_code == 200, r.text
    new_id = r.json()["id"]
    assert new_id != jid and r.json()["job"]["forwarded"]["peer"] == "gpu-node"
    assert _until(lambda: c.get(f"/api/music/{new_id}").json()["status"] == "completed")
    act = _activity(c, jid)
    assert act["retryable"] is False and act["retried_by"] == new_id


def test_a_slow_peer_submit_does_not_hold_other_submits(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    gate = threading.Event()
    wire.hold["/api/music"] = gate  # the GPU node takes its time to answer the submit
    out: dict[str, Any] = {}

    def first() -> None:
        out["a"] = c.post("/api/music", json={"prompt": "piano"}, headers={"Idempotency-Key": "slow-1"}).json()

    def same_key() -> None:
        out["b"] = c.post("/api/music", json={"prompt": "piano"}, headers={"Idempotency-Key": "slow-1"}).json()

    t1 = threading.Thread(target=first)
    t1.start()
    assert _until(lambda: [q for q in wire.sent if q.url.path == "/api/music"], 5)
    t2 = threading.Thread(target=same_key)
    t2.start()
    # another keyed submit (a video, made here: refused at once without a video worker) is not held behind it
    t0 = time.monotonic()
    r = c.post("/v1/videos", json={"prompt": "waves"}, headers={"Idempotency-Key": "other-1"})
    assert time.monotonic() - t0 < 3.0 and r.status_code in (404, 503), r.text
    assert t1.is_alive() and t2.is_alive()  # the same key waits for the first submit to settle
    gate.set()
    t1.join(10)
    t2.join(10)
    assert out["a"]["id"] == out["b"]["id"] and out["b"]["idempotent_replay"] is True
    assert len([q for q in wire.sent if q.url.path == "/api/music"]) == 1
    assert _until(lambda: c.get(f"/api/music/{out['a']['id']}").json()["status"] == "completed")


def test_a_peer_token_sees_only_the_jobs_it_started(nodes, wire) -> None:
    entry, peer, token = nodes
    c = _owner(entry)
    _allow(c, "music")
    jid = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-own"}).json()["id"]
    assert _until(lambda: c.get(f"/api/music/{jid}").json()["status"] == "completed")
    rid = entry.state.ctx.forwarder.get(jid).remote_id
    # the GPU node's owner makes a song of their own there
    owner = TestClient(peer, headers={"Authorization": f"Bearer {PEER_MAIN_TOKEN}"})
    music = peer.state.ctx.gov.tenants["music"]
    music.gate = threading.Event()
    mine = owner.post("/api/music", json={"prompt": "the owner's song", "session_id": "owner-chat"}).json()["id"]
    assert music.rendering.wait(5)
    p = TestClient(peer, headers={"Authorization": f"Bearer {token}", "X-LocalMesh-Hop": "1"})
    assert p.get(f"/api/jobs/music/{mine}").status_code == 404  # not its job: not found
    assert p.post(f"/api/jobs/music/{mine}/cancel").status_code == 404  # nor its Stop
    assert peer.state.ctx.music_jobs[mine].get("stop") is None
    assert p.get(f"/api/music/{mine}").status_code == 403
    assert p.get(f"/api/music/{mine}/content").status_code == 403
    music.gate.set()
    assert _until(lambda: owner.get(f"/api/music/{mine}").json()["status"] == "completed")
    assert p.get(f"/api/library/{mine}").status_code == 404
    assert p.get(f"/api/library/{mine}/files/song.mp3").status_code == 404
    assert owner.get(f"/api/library/{mine}/files/song.mp3").content == MP3
    assert p.get("/api/library/usage").status_code == 403
    # the model API routes (open to every token) hide the owner's videos from it too
    vid = owner.post("/v1/videos", json={"prompt": "the owner's clip"}).json()["id"]
    assert _until(lambda: owner.get(f"/v1/videos/{vid}").json()["status"] == "completed")
    assert p.get(f"/v1/videos/{vid}").status_code == 404 and p.get(f"/v1/videos/{vid}/content").status_code == 404
    assert vid not in [v["id"] for v in p.get("/v1/videos").json()["data"]]
    assert owner.get(f"/v1/videos/{vid}/content").content == MP4
    assert p.get("/api/library").status_code == 403
    # its own job and its file: allowed
    st = p.get(f"/api/jobs/music/{rid}")
    assert st.status_code == 200 and st.json()["state"] == "completed"
    lib = st.json()["files"][0]
    assert p.get(f"/api/library/{lib['library_id']}/files/{lib['name']}").content == MP3
    # a chat id sent by another node is ignored: it never lands in one of this node's chats
    own = p.post("/api/music", json={"prompt": "hello", "session_id": "owner-chat"}).json()
    assert _until(lambda: p.get(f"/api/jobs/music/{own['id']}").json()["state"] == "completed")
    assert peer.state.ctx.music_jobs[own["id"]].get("session_id") is None
    msgs = peer.state.ctx.store.get_session("owner-chat")["messages"]
    assert all("hello" != m.get("content") for m in msgs)


def test_a_lost_submit_answer_is_sent_again_with_the_same_key(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    wire.lose_answer.add("/api/music")  # the GPU node took it, its answer never arrived
    r = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-lost"})
    assert r.status_code == 200, r.text  # recorded here, never "nothing was sent"
    jid = r.json()["id"]
    assert _until(lambda: c.get(f"/api/music/{jid}").json()["status"] == "completed")
    sent = [q for q in wire.sent if q.url.path == "/api/music"]
    assert len(sent) == 2 and {q.headers["idempotency-key"] for q in sent} == {f"forward:{jid}"}
    assert len(peer.state.ctx.music_jobs) == 1 and len(peer.state.ctx.gov.tenants["music"].bodies) == 1


def test_stopped_images_keep_the_ones_already_made(nodes, wire) -> None:
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "images")
    imgs = peer.state.ctx.images
    gate, second = threading.Event(), threading.Event()
    real = imgs.generate

    def slow(prompt, **kw):
        if imgs.prompts:
            second.set()
            gate.wait(10)
        return real(prompt, **kw)

    imgs.generate = slow
    out: dict[str, Any] = {}
    t = threading.Thread(target=lambda: out.setdefault("r", c.post(
        "/v1/images/generations", json={"prompt": "a fox", "n": 3, "size": "512x512"})))
    t.start()
    assert second.wait(5)
    fw: MediaForwarder = entry.state.ctx.forwarder
    # the peer may start rendering before the entry has recorded the forwarded job: wait for the record
    assert _until(lambda: bool(fw.jobs))
    jid = next(iter(fw.jobs))
    assert c.post(f"/api/jobs/image/{jid}/cancel").status_code == 200
    gate.set()
    t.join(15)
    assert _until(lambda: _activity(c, jid)["status"] == "stopped")
    job = fw.get(jid)
    assert job.copy == "copied" and job.library_ids
    assert entry.state.ctx.library.get(job.library_ids[0])["kind"] == "image"
    assert len(peer.state.ctx.images.prompts) < 3


def test_unfinished_copy_folders_are_removed_at_start(nodes) -> None:
    entry, _peer, _token = nodes
    fw: MediaForwarder = entry.state.ctx.forwarder
    root = entry.state.ctx.library.root
    root.mkdir(parents=True, exist_ok=True)
    old, fresh = root / ".forward-old123", root / ".forward-new456"
    for d in (old, fresh):
        d.mkdir()
        (d / "song.mp3").write_bytes(MP3)
    import os

    os.utime(old, (time.time() - 7200, time.time() - 7200))
    assert fw.sweep_temp() == [".forward-old123"]
    assert not old.exists() and fresh.exists()


def test_unique_ids_for_peer_names_that_differ_only_in_dropped_characters() -> None:
    import re

    js = (Path(__file__).resolve().parents[1] / "src" / "localmesh" / "ui" / "settings-panels.js").read_text(encoding="utf-8")
    assert re.search(r"fwd-\$\{kind\}-\$\{peerName\.replace\([^)]*\)\}-\$\{nameHash\(peerName\)\}", js)


def test_a_v4_jobs_db_without_origin_gets_the_column(tmp_path: Path) -> None:
    """A jobs.db opened by a pre-release build of #151 is at user_version 4 with "forward" but no "origin"."""
    import sqlite3

    from localmesh.storage.jobs import JobLog

    path = tmp_path / "jobs.db"
    JobLog(path).close()
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE jobs DROP COLUMN origin")
    conn.execute("PRAGMA user_version = 4")
    conn.commit()
    conn.close()
    JobLog(path).close()
    conn = sqlite3.connect(path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}
    conn.close()
    assert {"forward", "origin"} <= cols


def test_forwarded_media_made_in_a_project_chat_appears_in_the_project(nodes, wire) -> None:
    """#152 step 4: a result made on another node is kept here under the chat it was asked from, so it shows in that
    chat's project (derived, no extra write) and moves with the chat."""
    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    pid = c.post("/api/projects", json={"name": "Canzoni"}).json()["project"]["project_id"]
    other = c.post("/api/projects", json={"name": "Altro"}).json()["project"]["project_id"]
    jid = c.post("/api/music", json={"prompt": "a sea song", "session_id": "chat-p", "project_id": pid}).json()["id"]
    assert _until(lambda: c.get(f"/api/music/{jid}").json()["status"] == "completed")
    items = c.get(f"/api/projects/{pid}/items", params={"kind": "media"}).json()["items"]
    assert [(i["ref"], i["derived"]) for i in items] == [(jid, True)]
    assert items[0]["item"]["extra"]["forwarded"]["peer"] == "gpu-node"
    c.patch("/api/sessions/chat-p", json={"project_id": other})
    assert c.get(f"/api/projects/{pid}/items", params={"kind": "media"}).json()["items"] == []
    assert [i["ref"] for i in c.get(f"/api/projects/{other}/items", params={"kind": "media"}).json()["items"]] == [jid]
    # the peer has no project and no chat: nothing about them was sent
    assert peer.state.ctx.store.get_session("chat-p") is None


def test_a_peer_estimate_with_infinity_nan_or_absurd_bounds_is_dropped() -> None:
    from localmesh.mesh.forward import _estimate

    ok = {"low_s": 60, "high_s": 120, "samples": 5, "covers": "queue"}
    assert _estimate(ok) == ok
    for bad in ({"low_s": float("inf"), "high_s": float("inf")}, {"low_s": 0, "high_s": float("inf")},
                {"low_s": float("nan"), "high_s": 60}, {"low_s": -3, "high_s": 60}, {"low_s": 10, "high_s": 5},
                {"low_s": 1e300, "high_s": 1e308}, {"low_s": 60, "high_s": 10 ** 400}, {"low_s": True, "high_s": 60},
                {"low_s": "x", "high_s": 60}, {"high_s": 60}, None, [], "60"):
        assert _estimate(bad) is None, bad
    assert _estimate({"low_s": 60, "high_s": 120, "samples": -3})["samples"] == 0  # clamped, never negative
    assert _estimate({"low_s": 60, "high_s": 120, "samples": float("inf")})["samples"] == 0
    assert _estimate({"low_s": 60, "high_s": 120, "samples": float("nan")})["samples"] == 0


def test_a_peer_sending_infinity_does_not_fail_the_forwarded_job(nodes, wire) -> None:
    """Python's json reads Infinity and NaN: a peer's estimate or progress made of them used to raise in the poll,
    and the outer handler marked the job failed here while the peer kept rendering it."""
    import re

    entry, peer, _token = nodes
    c = _owner(entry)
    _allow(c, "music")
    started, release = threading.Event(), threading.Event()

    def slow_writer(prompt):
        started.set()
        release.wait(10)
        return _plan(prompt)

    peer.state.ctx.music_writer = slow_writer
    bad = [b'{"low_s": Infinity, "high_s": Infinity, "samples": 5}', b'{"low_s": NaN, "high_s": 60}',
           b'{"low_s": -3, "high_s": 60, "samples": -3}', b'{"low_s": 1e308, "high_s": 1e309}']
    polled: list[int] = []

    def rewrite(req: httpx.Request, body: bytes) -> bytes:
        if req.method != "GET" or not req.url.path.startswith("/api/jobs/music/"):
            return body
        polled.append(1)
        body = re.sub(rb'"progress":\s*(null|[0-9.]+)', b'"progress": NaN', body)
        return re.sub(rb'"estimate":\s*(null|\{[^}]*\})', b'"estimate": ' + bad[len(polled) % len(bad)], body)

    wire.rewrite = rewrite
    jid = c.post("/api/music", json={"prompt": "piano", "session_id": "chat-inf"}).json()["id"]
    assert started.wait(5)
    assert _until(lambda: len(polled) >= 8)  # every bad shape went through the poll more than once
    job = entry.state.ctx.forwarder.get(jid)
    assert job.status in ("queued", "running") and job.estimate is None
    assert _activity(c, jid)["estimate"] is None
    release.set()
    assert _until(lambda: _activity(c, jid)["status"] == "completed")
