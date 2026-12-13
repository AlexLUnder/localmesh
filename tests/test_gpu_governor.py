"""The GPU governor: one queue, the chat model first, nothing interrupted, batches kept together."""

from __future__ import annotations

import threading
import time

import pytest

from localmesh.runtime.gpu_governor import GpuBusy, GpuGovernor, OllamaJanitor


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class FakeTenant:
    def __init__(self, name: str, log: list, loaded: bool = False) -> None:
        self.name = name
        self.log = log
        self.loaded = loaded
        self.self_busy = False

    def is_loaded(self) -> bool:
        return self.loaded

    def busy(self) -> bool:
        return self.self_busy

    def release(self) -> None:
        self.log.append(f"release {self.name}")
        self.loaded = False

    def prepare(self) -> None:
        self.log.append(f"prepare {self.name}")
        self.loaded = True


def make(**kw):
    log: list[str] = []
    clock = Clock()
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "flux": FakeTenant("flux", log), "video": FakeTenant("video", log)}
    gov = GpuGovernor(tenants, "llm", clock=clock, log=lambda m: None, background=False, **kw)
    return gov, tenants, log, clock


def test_starts_with_the_chat_model_and_switches_for_an_image() -> None:
    gov, t, log, clock = make()
    assert gov.holder == "llm"
    with gov.lease("llm"):
        pass
    clock.t += 200  # chats are quiet and the minimum share is over
    with gov.lease("flux"):
        assert gov.holder == "flux" and log == ["release llm", "prepare flux"]
    with gov.lease("llm"):  # the chat model takes the card back as soon as the image worker is idle
        assert gov.holder == "llm"
    assert log[-2:] == ["release flux", "prepare llm"] and gov.history[-1]["to"] == "llm"


def test_a_working_holder_is_never_interrupted() -> None:
    gov, t, log, clock = make()
    clock.t += 200
    got = threading.Event()
    gov.acquire("llm")  # a chat in progress

    def image():
        with gov.lease("flux", timeout_s=None):
            got.set()

    th = threading.Thread(target=image, daemon=True)
    th.start()
    time.sleep(1.5)
    assert not got.is_set() and gov.holder == "llm" and log == []  # waits for the chat
    gov.release("llm")
    assert got.wait(5) and log == ["release llm", "prepare flux"]
    th.join(5)
    # the service working by itself (e.g. a client that bypasses LocalMesh) also blocks a switch
    t["flux"].self_busy = True
    with pytest.raises(GpuBusy):
        gov.acquire("llm", timeout_s=0)
    t["flux"].self_busy = False


def test_recent_chats_keep_the_card_for_the_minimum_share() -> None:
    gov, t, log, clock = make(min_default_s=120, quiet_s=45)
    with gov.lease("llm"):
        pass  # a chat just now, right after the start (turn_started = now)
    with pytest.raises(GpuBusy):
        gov.acquire("flux", timeout_s=0)
    clock.t += 50  # chats quiet for longer than quiet_s: images may go
    with gov.lease("flux"):
        assert gov.holder == "flux"


def test_a_batch_finishes_before_the_chat_model_returns_but_not_forever() -> None:
    gov, t, log, clock = make(max_turn_s=300)
    clock.t += 200
    gov.acquire("flux")
    gov.release("flux")
    gov.waiting["flux"] += 1  # another image of the batch is queued
    with pytest.raises(GpuBusy):
        gov.acquire("llm", timeout_s=0)  # the batch goes first
    clock.t += 301  # the turn is over: the chat model's turn even with images queued
    with gov.lease("llm"):
        assert gov.holder == "llm"
    gov.waiting["flux"] -= 1


def test_idle_turn_goes_back_to_the_chat_model_and_nobody_is_recovered() -> None:
    gov, t, log, clock = make(idle_release_s=60)
    clock.t += 200
    with gov.lease("video"):
        pass
    gov.tick()
    assert gov.holder == "video"  # not idle long enough
    clock.t += 61
    gov.tick()
    assert gov.holder == "llm" and log[-2:] == ["release video", "prepare llm"]
    gov.holder = None  # e.g. after a failed switch
    gov.tick()
    assert gov.holder == "llm"


def test_images_in_bursts_keep_the_card_longer_but_a_chat_still_takes_it() -> None:
    gov, t, log, clock = make(idle_release_s=60, max_idle_release_s=240, burst_window_s=600)
    clock.t += 200

    def image_then_idle(idle: float) -> None:
        with gov.lease("flux"):
            pass
        clock.t += idle
        gov.tick()

    image_then_idle(61)
    assert gov.holder == "llm"  # first turn: the usual idle wait
    assert gov.status()["idle_release_s"] is None
    clock.t += 50  # another image soon after (chats quiet): it came back within the burst window
    image_then_idle(61)
    assert gov.holder == "flux" and gov.idle_release_for("flux") == 120
    clock.t += 60
    gov.tick()
    assert gov.holder == "llm"
    clock.t += 50
    image_then_idle(200)
    assert gov.holder == "flux" and gov.idle_release_for("flux") == 240  # capped
    with gov.lease("llm"):  # a chat does not wait for the longer hold
        assert gov.holder == "llm"
    clock.t += 601  # a quiet stretch: the next image turn starts from the usual wait again
    image_then_idle(61)
    assert gov.holder == "llm" and gov.streak["flux"] == 0


def test_a_failed_switch_leaves_a_consistent_state() -> None:
    gov, t, log, clock = make()
    clock.t += 200

    def boom():
        raise RuntimeError("flux worker unreachable")

    t["flux"].prepare = boom
    with pytest.raises(RuntimeError):
        gov.acquire("flux", timeout_s=5)
    assert gov.switching is None and gov.holder is None and gov.history[-1]["ok"] is False
    assert gov.waiting["flux"] == 0


def test_ollama_janitor_unloads_idle_models_and_all_on_handover(monkeypatch) -> None:
    import localmesh.runtime.gpu_governor as g

    state = {"models": [{"name": "qwen4:35b-a3b", "size_vram": 16e9, "expires_at": "A"},
                        {"name": "nomic-embed", "size_vram": 0, "expires_at": "Z"}]}
    unloaded: list[str] = []

    class R:
        def __init__(self, data):
            self.status_code, self._d = 200, data

        def json(self):
            return self._d

    monkeypatch.setattr(g.httpx, "get", lambda url, timeout: R({"models": state["models"]}))
    monkeypatch.setattr(g.httpx, "post", lambda url, json, timeout: unloaded.append(json["model"]) or R({}))
    clock = Clock()
    j = OllamaJanitor(["http://o:11434"], idle_s=120, clock=clock, log=lambda m: None)
    j.free(everything=False)
    clock.t += 100
    state["models"][0]["expires_at"] = "B"  # used again: the idle clock restarts
    j.free(everything=False)
    clock.t += 100
    j.free(everything=False)
    assert unloaded == []
    clock.t += 30
    j.free(everything=False)
    assert unloaded == ["qwen4:35b-a3b"]  # idle 130 s; the CPU-only model is left alone
    j.free(everything=True)
    assert unloaded == ["qwen4:35b-a3b", "qwen4:35b-a3b"]


# -- through the API: images and the worker-compatible /flux endpoints wait for LocalMesh's turn ----------

def test_api_images_and_flux_endpoints_follow_the_governor(tmp_path) -> None:
    import base64
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    png = base64.b64encode(b"\x89PNG fake").decode()
    renders: list[dict] = []

    class Worker(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(200, {"ok": True, "busy": False, "warm": True})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            if self.path == "/generate":
                renders.append(body)
                self._send(200, {"ok": True, "elapsed_sec": 1.0, "image_base64": png})
            else:
                self._send(200, {"ok": True, "unloaded": True})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Worker)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    log: list[str] = []
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "flux": FakeTenant("flux", log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", image_worker=url, governor=gov))
    try:
        r = client.post("/v1/images/generations", json={"prompt": "a fox", "size": "512x512"})
        assert r.status_code == 200 and log == ["release llm", "prepare flux"] and gov.holder == "flux"
        # the worker-compatible endpoint renders at once during a flux turn
        r = client.post("/flux/generate", json={"prompt": "a cat", "width": 512, "height": 512})
        assert r.status_code == 200 and r.json()["image_base64"] == png and renders[-1]["prompt"] == "a cat"
        assert client.get("/flux/health").json()["turn"] == "flux"
        # back to the chat model: /flux/generate answers 503 + Retry-After and prepares the turn
        with gov.lease("llm"):
            pass
        assert gov.holder == "llm"
        r = client.post("/flux/generate", json={"prompt": "a dog"})
        assert r.status_code == 503 and r.headers["retry-after"] == "20" and r.headers["x-turn-wait"] == "preparing"
        for _ in range(50):
            if gov.holder == "flux":
                break
            time.sleep(0.05)
        assert gov.holder == "flux"
        assert client.post("/flux/generate", json={"prompt": "a dog"}).status_code == 200
        st = client.get("/api/gpu").json()
        assert st["governor"] and st["holder"] == "flux" and [h["to"] for h in st["history"]] == ["flux", "llm", "flux"]
    finally:
        srv.shutdown()


def test_video_jobs_run_in_a_video_turn(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    log: list[str] = []

    class FakeVideo(FakeTenant):
        def __init__(self):
            super().__init__("video", log)
            self.bodies: list[dict] = []

        def generate(self, body):
            assert self.loaded  # only inside its turn
            self.bodies.append(body)
            return b"\x00\x00\x00\x18ftypmp42fake"

        def progress(self):
            return 0.5

    video = FakeVideo()
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "video": video}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov))
    assert client.get("/health").json()["media"]["video"] is True
    r = client.post("/v1/videos", json={"prompt": "waves on a beach", "seconds": "3", "size": "720x1280", "quality": "fast"})
    assert r.status_code == 200 and r.json()["status"] in {"queued", "in_progress"} and r.json()["size"] == "704x1280"
    vid = r.json()["id"]
    for _ in range(100):
        snap = client.get(f"/v1/videos/{vid}").json()
        if snap["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)
    assert snap["status"] == "completed", snap
    assert video.bodies[0]["num_frames"] == 73 and video.bodies[0]["steps"] == 20 and video.bodies[0]["width"] == 704
    assert log == ["release llm", "prepare video"]
    content = client.get(f"/v1/videos/{vid}/content")
    assert content.status_code == 200 and content.headers["content-type"] == "video/mp4" and b"ftyp" in content.content
    assert client.post("/v1/videos", json={"prompt": "x", "seconds": "lots"}).status_code == 400
    r = client.post("/v1/videos", json={"prompt": "x", "seconds": "8"})  # 720p beyond 5 s does not fit in 24 GB
    assert r.status_code == 400 and "1 to 5 seconds" in r.json()["error"]["message"]
    # the clip is in the library, listed in the jobs overview, and still there after a restart
    jobs = client.get("/api/jobs").json()["jobs"]
    assert any(j["id"] == vid and j["kind"] == "video" and j["status"] == "completed" for j in jobs)
    item = client.get(f"/api/library/{vid}").json()
    assert item["kind"] == "video" and item["prompt"] == "waves on a beach"
    restarted = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov))
    assert restarted.get(f"/v1/videos/{vid}").json()["status"] == "completed"
    assert b"ftyp" in restarted.get(f"/v1/videos/{vid}/content").content
    # what the clip must not show reaches the worker as its own list, on top of the usual quality negatives
    r = client.post("/v1/videos", json={"prompt": "a smile", "seconds": "1", "negative_prompt": "teeth, open mouth"})
    for _ in range(100):
        if client.get(f"/v1/videos/{r.json()['id']}").json()["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)
    assert video.bodies[-1]["negative_prompt"].startswith("teeth, open mouth, blurry")
    assert "negative_prompt" not in video.bodies[0]  # not asked: the worker's default list
    assert restarted.get(f"/api/library/{vid}/files/video.mp4").headers["content-type"] == "video/mp4"
    plain = TestClient(create_app(mock=True, db_path=tmp_path / "db2.sqlite"))
    assert plain.post("/v1/videos", json={"prompt": "x"}).status_code == 404


def test_a_foreign_gpu_lock_freezes_every_switch(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, t, log, clock = make(lock_path=str(lock))
    clock.t += 200
    lock.write_text("dr-eggbot test-strata-qwen4 parte11")  # another app's test owns the card
    t["llm"].loaded = False  # it stopped the chat model for its test
    gov.holder = None
    assert gov.foreign_lock().startswith("dr-eggbot")
    with pytest.raises(GpuBusy):
        gov.acquire("flux", timeout_s=0)
    gov.tick()
    assert log == [] and gov.holder is None  # nothing restarted under the other program
    lock.write_text("living-table-123-abc")  # the governed image worker's own lock is not foreign
    assert gov.foreign_lock() is None
    lock.unlink()
    gov.tick()
    assert gov.holder == "llm" and log == ["prepare llm"]


def test_windows_commands_lose_their_grouping_quotes() -> None:
    from localmesh.runtime.gpu_governor import split_command

    cmd = r'C:\Windows\System32\schtasks.exe /run /tn "\LivingTable\LT turn stop"'
    assert split_command(cmd, windows=True) == [r"C:\Windows\System32\schtasks.exe", "/run", "/tn", r"\LivingTable\LT turn stop"]
    assert split_command("systemctl --user stop 'my llm'", windows=False) == ["systemctl", "--user", "stop", "my llm"]


def test_video_worker_reads_the_request_body(tmp_path) -> None:
    """omen 2026-12-05: /generate answered 422 'query.req missing' (the model class was not resolvable)."""
    import socket
    import subprocess
    import sys

    import httpx

    import localmesh.runtime.video_worker as vw

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, vw.__file__, "--model", str(tmp_path / "no-model"), "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                h = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).json()
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        assert h["ok"] and not h["loaded"]
        r = httpx.post(f"http://127.0.0.1:{port}/generate", json={"prompt": "waves"}, timeout=5)
        assert r.status_code == 503  # the body was parsed; the model is just not there (no torch/model here)
        assert httpx.post(f"http://127.0.0.1:{port}/generate", json={}, timeout=5).status_code == 422
    finally:
        proc.kill()


def test_video_worker_removes_a_stale_lock_of_its_own_dead_process(tmp_path) -> None:
    import localmesh.runtime.video_worker as vw

    lock = tmp_path / "gpu.lock"
    lock.write_text("localmesh-video-999999999-abc-1796473002")
    vw.take_lock(str(lock))
    assert lock.read_text().startswith(f"localmesh-video-{__import__('os').getpid()}-")
    vw.release_lock()
    assert not lock.exists()
    lock.write_text("dr-eggbot test")  # someone else's lock is never removed
    vw._remove_stale_own_lock(str(lock))
    assert lock.read_text() == "dr-eggbot test"


def test_process_llm_tenant_starts_and_stops_its_server(tmp_path) -> None:
    """The alternate chat model (e.g. an abliterated variant): LocalMesh starts it with the owner's command when it
    gets the card and stops it when the card goes back."""
    import socket
    import sys as _sys

    from localmesh.runtime.gpu_governor import ProcessLlmTenant

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    script = tmp_path / "fake_llama.py"
    script.write_text(
        "import http.server, json, sys\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        body = b'[]' if self.path == '/slots' else b'{\"status\": \"ok\"}'\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body)))\n"
        "        self.end_headers(); self.wfile.write(body)\n"
        "print('listening', flush=True)\n"
        f"http.server.HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n", encoding="utf-8")
    log = tmp_path / "alt.log"
    t = ProcessLlmTenant("alt", f"http://127.0.0.1:{port}", f'"{_sys.executable}" "{script}"',
                         log_path=str(log), start_timeout_s=90)
    assert not t.is_loaded()
    try:
        t.prepare()
    except RuntimeError:
        print("child log:", log.read_text(errors="replace") if log.exists() else "(none)")
        raise
    assert t.is_loaded() and not t.busy()
    t.release()
    assert not t.is_loaded() and t.proc is None


def test_explicit_only_models_are_never_picked_for_a_role(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app
    from localmesh.registry.catalog import ModelRegistry, SpecialistRole

    reg = ModelRegistry.load_default()
    assert reg.get("qwen4-abliterated").explicit_only
    assert all(not m.explicit_only for m in reg.by_role(SpecialistRole.CODER))
    ids = [m["id"] for m in TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite")).get("/v1/models").json()["data"]]
    assert "qwen4-abliterated" not in ids  # listed only where LOCALMESH_GPU_ALT configures it


def test_variant_switch_needs_an_alternate_model(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    log: list[str] = []
    gov = GpuGovernor({"llm": FakeTenant("llm", log, loaded=True)}, "llm", log=lambda m: None, background=False)
    c = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov))
    assert c.get("/api/gpu").json()["variant"] == {"available": False, "default": "main", "alt_model": None}
    assert c.post("/api/gpu/variant", json={"default": "alt"}).status_code == 400
    assert c.post("/api/gpu/variant", json={"default": "nope"}).status_code == 400
    assert c.post("/api/gpu/variant", json={"default": "main"}).json()["default"] == "main"
    assert c.get("/api/system").json()["variant"]["available"] is False  # the web app hides the setting


def test_the_alternate_model_answers_the_web_chat_too_but_not_images(tmp_path) -> None:
    """The setting in the web app: every generation for the main chat model (the multi-step chat included, through
    the pool) goes to the alternate one; a request with images stays on the main model (no vision there)."""
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    log: list[str] = []
    gov = GpuGovernor({"llm": FakeTenant("llm", log, loaded=True)}, "llm", log=lambda m: None, background=False)
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov)
    c, ctx = TestClient(app), app.state.ctx
    main = ctx.registry.get("qwen4-35b-a3b-writer")
    alt = ctx.registry.get("qwen4-abliterated")
    from localmesh.runtime.external import parse_external_specs

    ctx.external_map.update(parse_external_specs(["qwen4-35b-a3b=http://127.0.0.1:9", "qwen4-abliterated=http://127.0.0.1:8"],
                                                 ctx.registry))
    ctx.alt_filenames.add(alt.filename)
    assert c.get("/api/system").json()["variant"] == {"available": True, "default": "main", "alt_model": "qwen4-abliterated"}
    pool = ctx.state["pool"]
    assert pool.substitute(main, False) is main  # not switched yet
    assert c.post("/api/gpu/variant", json={"default": "alt"}).json()["default"] == "alt"
    assert pool.substitute(main, False) is alt and pool.substitute(main, True) is main
    other = next(m for m in ctx.registry.models if m.filename not in ctx.external_map)
    assert pool.substitute(other, False) is other  # a local model is not the chat model: untouched
    c.post("/api/gpu/variant", json={"default": "main"})
    assert pool.substitute(main, False) is main


def test_ollama_models_are_forwarded_through_the_governor(tmp_path, monkeypatch) -> None:
    """An app picks an Ollama model through LocalMesh's Ollama API: the request takes the card like any job and
    reaches Ollama unchanged; tags, ps, pull and delete are passed through."""
    import json as _json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    seen: list[tuple[str, str, dict]] = []

    class FakeOllama(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else _json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            seen.append(("GET", self.path, {}))
            self._send({"models": [{"name": "qwen3.8:27b"}, {"name": "inkling-mobile:latest"}]} if self.path == "/api/tags" else {"models": []})

        def _body(self):
            return _json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")

        def do_POST(self):
            body = self._body()
            seen.append(("POST", self.path, body))
            if self.path == "/api/chat" and body.get("stream", True):
                lines = [{"message": {"role": "assistant", "content": "ciao"}, "done": False}, {"done": True}]
                self._send("".join(_json.dumps(x) + "\n" for x in lines).encode(), "application/x-ndjson")
            else:
                self._send({"message": {"role": "assistant", "content": "ciao"}, "done": True})

        def do_DELETE(self):
            seen.append(("DELETE", self.path, self._body()))
            self._send({})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("LOCALMESH_OLLAMA_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    log: list[str] = []
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "ollama": FakeTenant("ollama", log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    c = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov))
    names = [m["name"] for m in c.get("/api/tags").json()["models"]]
    assert "qwen3.8:27b" in names and "inkling-mobile:latest" in names
    r = c.post("/api/chat", json={"model": "qwen3.8:27b", "stream": False, "messages": [{"role": "user", "content": "ciao"}]})
    assert r.json()["message"]["content"] == "ciao" and gov.holder == "ollama" and log == ["release llm", "prepare ollama"]
    assert seen[-1][1] == "/api/chat" and seen[-1][2]["model"] == "qwen3.8:27b"  # unchanged
    lines = [_json.loads(x) for x in c.post("/api/chat", json={"model": "qwen3.8:27b", "messages": []}).text.splitlines() if x.strip()]
    assert lines[-1]["done"] is True and gov.active["ollama"] == 0  # lease released after the stream
    c.post("/api/generate", json={"model": "qwen3.8:27b", "keep_alive": 0})  # "unload": no GPU lease needed
    assert c.request("DELETE", "/api/delete", json={"model": "old:1b"}).status_code == 200 and seen[-1][0] == "DELETE"
    assert c.get("/api/ps").status_code == 200
    assert c.get("/health").json()["variant"] == {"available": False, "default": "main", "alt_model": None}
    srv.shutdown()


def test_clips_asked_together_take_turns_on_the_worker(monkeypatch) -> None:
    """Two clips in one video turn reached the one-clip worker at once: the second failed with HTTP 409."""
    import httpx

    from localmesh.runtime.gpu_governor import VideoTenant

    vt = VideoTenant.__new__(VideoTenant)
    vt._render_turn = threading.Lock()
    vt.url = "http://127.0.0.1:1"
    vt.proc = None
    inside = {"now": 0, "max": 0}

    def post(url, json=None, timeout=None):
        inside["now"] += 1
        inside["max"] = max(inside["max"], inside["now"])
        time.sleep(0.05)
        inside["now"] -= 1
        return httpx.Response(200, content=b"clip")

    monkeypatch.setattr(httpx, "post", post)
    threads = [threading.Thread(target=vt.generate, args=({"prompt": str(i)},)) for i in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert inside["max"] == 1


def test_a_video_worker_that_exited_is_started_again_before_the_next_clip(monkeypatch) -> None:
    import httpx

    from localmesh.runtime.gpu_governor import VideoTenant

    vt = VideoTenant.__new__(VideoTenant)
    vt._render_turn = threading.Lock()
    vt.url = "http://127.0.0.1:1"

    class Dead:
        def poll(self):
            return 3  # exited after an out-of-memory render

    vt.proc = Dead()
    started = []
    vt.prepare = lambda: started.append(True) or setattr(vt, "proc", None)
    monkeypatch.setattr(httpx, "post", lambda url, json=None, timeout=None: httpx.Response(200, content=b"clip"))
    assert vt.generate({"prompt": "x"}) == b"clip" and started == [True]


def test_the_first_frame_is_cropped_not_stretched() -> None:
    from PIL import Image

    from localmesh.runtime.video_worker import _fit

    portrait = Image.new("RGB", (887, 1112), "white")
    for x in range(400, 487):  # a vertical bar in the middle, 87 px wide
        for y in range(0, 1112, 50):
            portrait.putpixel((x, y), (0, 0, 0))
    out = _fit(portrait, 704, 1280)
    assert out.size == (704, 1280)
    # cover scale 1280/1112 = 1.151: the bar keeps its proportions (about 100 px wide), it is not squeezed
    row = [out.getpixel((x, 0))[0] < 128 for x in range(704)]
    assert 95 <= sum(row) <= 105


def test_video_sizes_keep_the_asked_shape_at_720p() -> None:
    from localmesh.routes_media import video_size

    assert video_size(720, 1280) == (704, 1280) and video_size(1280, 720) == (1280, 704)  # native sizes unchanged
    w, h = video_size(887, 1112)  # Claudia's 4:5 reference photo
    assert w % 32 == 0 and h % 32 == 0 and abs(w / h - 887 / 1112) < 0.03 and w * h <= 704 * 1280


def test_one_stop_for_images_videos_and_answers(tmp_path) -> None:
    """Activity's Stop works for every kind: a video waiting for its turn is cancelled, not rendered."""
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    log: list[str] = []

    class SlowVideo(FakeTenant):
        def __init__(self):
            super().__init__("video", log)
            self.rendered = 0

        def generate(self, body):
            self.rendered += 1
            return b"\\x00\\x00\\x00\\x18ftypmp42fake"

        def progress(self):
            return 0.0

        def cancel(self):
            pass

    video = SlowVideo()
    holder = FakeTenant("llm", log, loaded=True)
    holder.self_busy = True  # the chat model is working: the video waits for its turn
    gov = GpuGovernor({"llm": holder, "video": video}, "llm", min_default_s=0, quiet_s=0, log=lambda m: None,
                      background=False)
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov))
    vid = client.post("/v1/videos", json={"prompt": "waves", "seconds": "1"}).json()["id"]
    time.sleep(0.2)
    jobs = client.get("/api/jobs").json()["jobs"]
    assert any(j["id"] == vid and j["status"] in {"queued", "running"} for j in jobs)
    assert client.post(f"/api/jobs/video/{vid}/cancel").json()["status"] == "stop_requested"
    for _ in range(100):
        if client.get(f"/v1/videos/{vid}").json()["status"] == "cancelled":
            break
        time.sleep(0.05)
    assert client.get(f"/v1/videos/{vid}").json()["status"] == "cancelled" and video.rendered == 0
    assert client.post("/api/jobs/video/nope/cancel").status_code == 404
    assert client.post("/api/jobs/chat/nope/cancel").status_code == 404
    assert client.post("/api/jobs/bogus/x/cancel").status_code == 400


def test_two_alternate_models_share_the_chat_slot(tmp_path) -> None:
    """Each alternate model has its own tenant: asking for one swaps the chat model (or the other alternate) out."""
    from fastapi.testclient import TestClient

    from localmesh.api import create_app
    from localmesh.runtime.external import parse_external_specs

    log: list[str] = []
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "llm-alt": FakeTenant("llm-alt", log),
               "llm-alt-2": FakeTenant("llm-alt-2", log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov)
    c, ctx = TestClient(app), app.state.ctx
    abl, cyber = ctx.registry.get("qwen4-abliterated"), ctx.registry.get("qwen4-cyber")
    assert cyber.explicit_only and cyber.filename != abl.filename
    ctx.external_map.update(parse_external_specs(["qwen4-35b-a3b=http://127.0.0.1:9", "qwen4-abliterated=http://127.0.0.1:8",
                                                  "qwen4-cyber=http://127.0.0.1:7"], ctx.registry))
    for fname, tname in ((abl.filename, "llm-alt"), (cyber.filename, "llm-alt-2")):
        ctx.alt_filenames.add(fname)
        ctx.alt_tenant_of[fname] = tname
    gate = ctx._GovernorGate()
    main = ctx.registry.get("qwen4-35b-a3b-writer")
    assert [gate._tenant(m) for m in (main, abl, cyber)] == ["llm", "llm-alt", "llm-alt-2"]
    # the variant setting is about the first alternate model only
    assert c.get("/api/system").json()["variant"]["alt_model"] == "qwen4-abliterated"
    assert c.post("/api/gpu/variant", json={"default": "alt"}).json()["alt_model"] == "qwen4-abliterated"
    pool = ctx.state["pool"]
    assert pool.substitute(main, False) is abl and pool.substitute(cyber, False) is cyber
    c.post("/api/gpu/variant", json={"default": "main"})
    # the governor hands the card from one to the other, never two at once
    with gov.lease("llm-alt"):
        assert gov.holder == "llm-alt"
    with gov.lease("llm-alt-2"):
        assert gov.holder == "llm-alt-2" and log[-2:] == ["release llm-alt", "prepare llm-alt-2"]
    with gov.lease("llm"):
        assert gov.holder == "llm" and log[-2:] == ["release llm-alt-2", "prepare llm"]
