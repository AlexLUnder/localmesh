"""Media made from a chat is part of that chat (issue #131).

A first request in a brand-new chat used to make a library item pointing at a chat that never existed. Now the job
creates the chat with the request in it and adds the result when it ends; a chat deleted meanwhile stays deleted;
the library and Activity say when an item's chat is gone.
"""

from __future__ import annotations

import base64
import json
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.runtime.gpu_governor import GpuGovernor

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


class FakeTenant:  # the tests do not import each other (CI does not import tests as a package)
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
    model = "acestep-v15-xl-turbo"

    def __init__(self) -> None:
        super().__init__("music")

    def generate_song(self, body):
        return b"ID3\x04fake-mp3", "audio/mpeg"

    def cancel(self):
        pass


class FakeVideo(FakeTenant):
    def __init__(self, fail: bool = False) -> None:
        super().__init__("video")
        self.fail = fail
        self.gate = threading.Event()
        self.gate.set()

    def generate(self, body):
        self.gate.wait(5)
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        return b"\x00\x00\x00\x18ftypmp42fake"

    def progress(self):
        return 0.5


def _gov(**tenants):
    return GpuGovernor({"llm": FakeTenant("llm", loaded=True), **tenants}, "llm", min_default_s=0, quiet_s=0,
                       log=lambda m: None, background=False)


def _wait(fn, done, tries=200):
    for _ in range(tries):
        out = fn()
        if done(out):
            return out
        time.sleep(0.02)
    return out


def _session(client, sid):
    return client.get(f"/api/sessions/{sid}")


def _wait_messages(client, sid, n):
    return _wait(lambda: _session(client, sid), lambda r: r.status_code == 200 and len(r.json()["messages"]) >= n)


# -- music -------------------------------------------------------------------------------------
def _music_app(tmp_path, writer):
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=_gov(music=FakeMusic()))
    app.state.ctx.music_writer = writer
    return TestClient(app)


def test_a_first_song_in_a_new_chat_creates_the_chat_with_request_and_result(tmp_path) -> None:
    client = _music_app(tmp_path, lambda p: {"title": "Estate", "caption": "pop", "lyrics": "[Instrumental]"})
    assert _session(client, "new-chat").status_code == 404
    r = client.post("/api/music", json={"prompt": "una canzone sull'estate", "session_id": "new-chat"})
    mid = r.json()["id"]
    assert _session(client, "new-chat").status_code == 200  # exists as soon as the job starts
    snap = _wait(lambda: client.get(f"/api/music/{mid}").json(), lambda s: s["status"] == "completed")
    assert snap["status"] == "completed"
    data = _wait_messages(client, "new-chat", 2).json()
    assert data["title"] == "una canzone sull'estate"
    user, result = data["messages"]
    assert user["role"] == "user" and user["content"] == "una canzone sull'estate"
    assert result["role"] == "assistant" and result["content"] == "🎵 Estate"
    assert result["telemetry"]["library_ids"] == [mid] and result["telemetry"]["media"] == "music"
    assert any(s["session_id"] == "new-chat" for s in client.get("/api/sessions").json()["sessions"])
    item = client.get(f"/api/library/{mid}").json()
    assert item["session_id"] == "new-chat" and item["session_exists"] is True


def test_a_song_into_an_existing_chat_adds_to_it_and_keeps_its_title(tmp_path) -> None:
    client = _music_app(tmp_path, lambda p: {"title": "Mare", "caption": "pop", "lyrics": "[Instrumental]"})
    store = client.app.state.ctx.store
    store.upsert_session("old", title="Chat about the sea")
    store.append_message("old", "user", "hi")
    store.append_message("old", "assistant", "hello")
    mid = client.post("/api/music", json={"prompt": "a song about the sea", "session_id": "old"}).json()["id"]
    _wait(lambda: client.get(f"/api/music/{mid}").json(), lambda s: s["status"] == "completed")
    data = _wait_messages(client, "old", 4).json()
    assert data["title"] == "Chat about the sea"
    assert [m["content"] for m in data["messages"]] == ["hi", "hello", "a song about the sea", "🎵 Mare"]


def test_a_chat_deleted_while_its_song_is_made_is_not_brought_back(tmp_path) -> None:
    gate = threading.Event()

    def writer(prompt):
        gate.wait(5)
        return {"title": "Late", "caption": "pop", "lyrics": "[Instrumental]"}

    client = _music_app(tmp_path, writer)
    mid = client.post("/api/music", json={"prompt": "a song", "session_id": "gone"}).json()["id"]
    assert _session(client, "gone").status_code == 200
    assert client.delete("/api/sessions/gone").status_code == 200
    gate.set()
    snap = _wait(lambda: client.get(f"/api/music/{mid}").json(), lambda s: s["status"] == "completed")
    assert snap["status"] == "completed"
    time.sleep(0.1)
    assert _session(client, "gone").status_code == 404
    # the library and Activity say the chat is gone ("Open chat" tells the user instead of opening nothing)
    assert client.get(f"/api/library/{mid}").json()["session_exists"] is False
    assert client.get("/api/library").json()["items"][0]["session_exists"] is False
    job = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == mid)
    assert job["session_exists"] is False


def test_a_song_composed_as_an_instrumental_by_fallback_says_so_in_its_chat(tmp_path) -> None:
    def writer(prompt):
        raise ValueError("no JSON")

    client = _music_app(tmp_path, writer)
    mid = client.post("/api/music", json={"prompt": "una canzone cantata sul mare", "session_id": "s-n"}).json()["id"]
    _wait(lambda: client.get(f"/api/music/{mid}").json(), lambda s: s["status"] == "completed")
    result = _wait_messages(client, "s-n", 2).json()["messages"][1]
    assert result["telemetry"]["notice"] and "instrumental" in result["content"]


def test_a_song_that_fails_says_so_in_its_chat(tmp_path) -> None:
    class Broken(FakeMusic):
        def generate_song(self, body):
            raise RuntimeError("the music worker crashed")

    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=_gov(music=Broken()))
    app.state.ctx.music_writer = lambda p: {"title": "X", "caption": "pop", "lyrics": "[Instrumental]"}
    client = TestClient(app)
    mid = client.post("/api/music", json={"prompt": "a song", "session_id": "s-fail"}).json()["id"]
    _wait(lambda: client.get(f"/api/music/{mid}").json(), lambda s: s["status"] == "failed")
    msgs = _wait_messages(client, "s-fail", 2).json()["messages"]
    assert msgs[1]["telemetry"]["status"] == "failed" and "crashed" in msgs[1]["telemetry"]["error"]
    assert msgs[1]["content"].startswith("Music not created:")


def test_without_a_session_id_no_chat_is_made(tmp_path) -> None:
    client = _music_app(tmp_path, lambda p: {"title": "T", "caption": "pop", "lyrics": "[Instrumental]"})
    mid = client.post("/api/music", json={"prompt": "a song"}).json()["id"]
    _wait(lambda: client.get(f"/api/music/{mid}").json(), lambda s: s["status"] == "completed")
    assert client.get("/api/sessions").json()["sessions"] == []
    assert "session_exists" not in client.get(f"/api/library/{mid}").json()


# -- video -------------------------------------------------------------------------------------
def test_a_first_video_in_a_new_chat_creates_the_chat_and_a_deleted_one_stays_deleted(tmp_path) -> None:
    video = FakeVideo()
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=_gov(video=video)))
    vid = client.post("/v1/videos", json={"prompt": "waves on a beach", "seconds": "1", "session_id": "v-new"}).json()["id"]
    _wait(lambda: client.get(f"/v1/videos/{vid}").json(), lambda s: s["status"] == "completed")
    data = _wait_messages(client, "v-new", 2).json()
    assert data["title"] == "waves on a beach"
    assert [m["content"] for m in data["messages"]] == ["waves on a beach", "🎬 waves on a beach"]
    assert data["messages"][1]["telemetry"]["library_ids"] == [vid]
    assert client.get(f"/api/library/{vid}").json()["session_exists"] is True

    video.gate.clear()  # the next clip waits: its chat is deleted meanwhile
    vid2 = client.post("/v1/videos", json={"prompt": "a cat", "seconds": "1", "session_id": "v-gone"}).json()["id"]
    assert _session(client, "v-gone").status_code == 200
    client.delete("/api/sessions/v-gone")
    video.gate.set()
    _wait(lambda: client.get(f"/v1/videos/{vid2}").json(), lambda s: s["status"] == "completed")
    time.sleep(0.1)
    assert _session(client, "v-gone").status_code == 404
    assert client.get(f"/api/library/{vid2}").json()["session_exists"] is False


def test_a_failed_video_is_recorded_in_its_new_chat(tmp_path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=_gov(video=FakeVideo(fail=True))))
    vid = client.post("/v1/videos", json={"prompt": "a storm", "seconds": "1", "session_id": "v-fail"}).json()["id"]
    _wait(lambda: client.get(f"/v1/videos/{vid}").json(), lambda s: s["status"] == "failed")
    msgs = _wait_messages(client, "v-fail", 2).json()["messages"]
    assert msgs[0]["content"] == "a storm"
    assert msgs[1]["telemetry"] == {"media": "video", "status": "failed", "error": "CUDA out of memory"}


# -- images ------------------------------------------------------------------------------------
class _Flux(BaseHTTPRequestHandler):
    fail = False

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, json.dumps({"ok": True, "busy": False, "turn": "idle"}).encode())

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if type(self).fail:
            self._send(500, b'{"detail":"the worker crashed"}')
        else:
            self._send(200, json.dumps({"ok": True, "elapsed_sec": 1, "image_base64": base64.b64encode(PNG).decode()}).encode())


@pytest.fixture()
def flux():
    _Flux.fail = False
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Flux)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_a_first_image_in_a_new_chat_creates_the_chat_with_request_and_result(flux, tmp_path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", image_worker=flux))
    r = client.post("/v1/images/generations", json={"prompt": "a red boat", "size": "512x512", "session_id": "i-new"})
    assert r.status_code == 200, r.text
    lib_id = r.json()["data"][0]["localmesh_library_id"]
    data = _session(client, "i-new").json()
    assert data["title"] == "a red boat"
    assert [m["content"] for m in data["messages"]] == ["a red boat", "🖼️ a red boat"]
    assert data["messages"][1]["telemetry"]["library_ids"] == [lib_id]
    assert client.get(f"/api/library/{lib_id}").json()["session_exists"] is True
    client.delete("/api/sessions/i-new")
    assert client.get(f"/api/library/{lib_id}").json()["session_exists"] is False
    assert _session(client, "i-new").status_code == 404  # asking about it does not bring it back


def test_a_failed_image_is_recorded_in_its_new_chat(flux, tmp_path) -> None:
    _Flux.fail = True
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", image_worker=flux))
    r = client.post("/v1/images/generations", json={"prompt": "a fox", "size": "512x512", "session_id": "i-fail"})
    assert r.status_code >= 400
    msgs = _session(client, "i-fail").json()["messages"]
    assert msgs[0]["content"] == "a fox" and msgs[1]["telemetry"]["status"] == "failed"



def test_an_unexpected_image_error_still_answers_the_chat_and_ends_the_job(flux, tmp_path) -> None:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", image_worker=flux)
    ctx = app.state.ctx

    def boom(*a, **k):
        raise RuntimeError("unexpected")

    ctx.images.generate = boom
    client = TestClient(app, raise_server_exceptions=False)
    r = client.post("/v1/images/generations", json={"prompt": "a cat", "size": "512x512", "session_id": "i-boom"})
    assert r.status_code == 500
    msgs = _session(client, "i-boom").json()["messages"]
    assert msgs[1]["telemetry"]["status"] == "failed" and "unexpected" in msgs[1]["content"]
    assert all(j["status"] != "running" for j in ctx.image_jobs.values())

# -- printable parts ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def engine() -> Path:
    from localmesh.runtime import cad

    if not shutil.which("node"):
        pytest.skip("node is not installed")
    for candidate in (cad.openscad_dir(), Path.home() / ".cache" / "localmesh-test" / f"openscad-{cad.OPENSCAD_VERSION}"):
        if (candidate / "openscad.js").is_file():
            return candidate.parent
    cache = Path.home() / ".cache" / "localmesh-test"
    try:
        cad.install_openscad(cache)
    except Exception as exc:  # offline
        pytest.skip(f"cannot download OpenSCAD: {exc}")
    return cache


def scripted(*answers):
    it = iter(answers)

    def chat(messages, tools):
        return {"choices": [{"message": {"role": "assistant", "content": next(it)}}]}

    return chat


def _cad_done(client, job_id):
    return _wait(lambda: client.get(f"/api/cad/jobs/{job_id}").json(),
                 lambda s: s["status"] not in {"pending", "running"}, tries=500)


def test_a_first_part_in_a_new_chat_creates_the_chat_with_request_and_result(engine: Path, tmp_path: Path) -> None:
    chat = scripted("```openscad\ncube(10);\n```\nA 10 mm cube.", "OK")
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", agent_chat=chat, bin_dir=engine))
    r = client.post("/api/cad/jobs", json={"prompt": "A 10 mm cube", "session_id": "p-new"})
    assert r.status_code == 200, r.text
    assert _cad_done(client, r.json()["id"])["status"] == "done"
    data = _wait_messages(client, "p-new", 2).json()
    assert data["title"] == "A 10 mm cube"
    assert [m["content"] for m in data["messages"]] == ["A 10 mm cube", "🧩 A 10 mm cube"]
    lib_id = f"part_{r.json()['id']}"
    assert data["messages"][1]["telemetry"]["library_ids"] == [lib_id]
    assert client.get(f"/api/library/{lib_id}").json()["session_exists"] is True


def test_a_part_whose_chat_was_deleted_does_not_bring_it_back(engine: Path, tmp_path: Path) -> None:
    gate = threading.Event()
    answers = iter(["```openscad\ncube(8);\n```\nA cube.", "OK"])

    def chat(messages, tools):
        gate.wait(5)
        return {"choices": [{"message": {"role": "assistant", "content": next(answers)}}]}

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", agent_chat=chat, bin_dir=engine))
    r = client.post("/api/cad/jobs", json={"prompt": "A small cube", "session_id": "p-gone"})
    assert _session(client, "p-gone").status_code == 200
    client.delete("/api/sessions/p-gone")
    gate.set()
    assert _cad_done(client, r.json()["id"])["status"] == "done"
    lib_id = f"part_{r.json()['id']}"
    item = _wait(lambda: client.get(f"/api/library/{lib_id}"), lambda x: x.status_code == 200)
    time.sleep(0.1)
    assert _session(client, "p-gone").status_code == 404
    assert item.json()["session_exists"] is False
