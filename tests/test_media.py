"""Images (FLUX worker) and speech (Speaches) brokered behind LocalMesh's OpenAI endpoints."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.runtime.media import FLUX_MAX_PIXELS, ImageWorker, MediaError, fit_size, parse_multipart

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


class _Fake(BaseHTTPRequestHandler):
    """A FLUX worker and a Speaches server in one."""

    calls: list[tuple[str, dict]] = []
    busy_first = 0

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json", headers: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, json.dumps({"ok": True, "busy": False, "turn": "idle"}).encode())
        elif self.path == "/v1/models":
            self._send(200, json.dumps({"data": [
                {"id": "Systran/faster-whisper-small", "task": "automatic-speech-recognition"},
                {"id": "speaches-ai/Kokoro-82M-v1.0-ONNX-int8", "task": "text-to-speech"},
            ]}).encode())
        else:
            self._send(404, b"{}")

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/generate":
            body = json.loads(raw)
            type(self).calls.append(("generate", body))
            if type(self).busy_first > 0:
                type(self).busy_first -= 1
                self._send(503, b'{"detail":"LLM server turn in progress, retry later"}', headers={"Retry-After": "1"})
                return
            self._send(200, json.dumps({"ok": True, "elapsed_sec": 1.5, "image_base64": base64.b64encode(PNG).decode()}).encode())
        elif self.path == "/v1/audio/speech":
            type(self).calls.append(("speech", json.loads(raw)))
            self._send(200, b"ID3fake-mp3", "audio/mpeg")
        elif self.path == "/v1/audio/transcriptions":
            fields, files = parse_multipart(raw, self.headers["Content-Type"])
            type(self).calls.append(("transcribe", {**fields, "bytes": len(files[0][3])}))
            self._send(200, b'{"text":"ciao mondo"}')
        else:
            self._send(404, b"{}")


@pytest.fixture()
def fake():
    _Fake.calls = []
    _Fake.busy_first = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_fit_size_respects_the_worker_limits() -> None:
    for size in ("1024x1024", "1536x1024", "1024x1536", "1792x1024", "auto", "256x4096"):
        w, h = fit_size(size)
        assert w % 16 == 0 and h % 16 == 0 and 256 <= min(w, h) and max(w, h) <= 1280 and w * h <= FLUX_MAX_PIXELS
    assert fit_size("1280x768") == (1280, 768)
    assert fit_size("512x512") == (512, 512)
    with pytest.raises(MediaError):
        fit_size("big")


def test_worker_waits_through_a_gpu_turn(fake: str) -> None:
    _Fake.busy_first = 2
    waits = []
    worker = ImageWorker(fake + "/health", sleep=lambda s: None)
    out = worker.generate("a red fox", width=512, height=512, on_wait=lambda d, r: waits.append(r))
    assert out["png"] == PNG and len(waits) == 2
    body = _Fake.calls[-1][1]
    assert body["lora_name"] is None and body["width"] == 512  # null: no LoRA (absent would mean the game's)
    _Fake.busy_first = 99
    with pytest.raises(MediaError) as exc:
        ImageWorker(fake, sleep=lambda s: None, max_wait_s=0.5).generate("x", width=512, height=512)
    assert exc.value.status == 503 and exc.value.retry_after_s == 1


def test_api_images_and_speech(fake: str, tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", image_worker=fake,
                                   speech_url=fake + "/v1", speech_voice="if_sara"))
    assert client.get("/health").json()["media"] == {"images": True, "speech": True, "video": False, "music": False}
    status = client.get("/api/media").json()
    assert status["images"]["reachable"] and status["speech"]["speech"].startswith("speaches-ai/Kokoro")

    r = client.post("/v1/images/generations", json={"prompt": "a lighthouse", "size": "1536x1024", "quality": "low"})
    assert r.status_code == 200, r.text
    assert base64.b64decode(r.json()["data"][0]["b64_json"]) == PNG and r.json()["size"] == "1200x800"
    assert _Fake.calls[-1][1]["steps"] == 10
    # kept in the library with its chat, so the page can show it again after a reload
    r = client.post("/v1/images/generations", json={"prompt": "a red boat", "session_id": "chat-1"})
    lib_id = r.json()["data"][0]["localmesh_library_id"]
    items = client.get("/api/library", params={"session_id": "chat-1"}).json()["items"]
    assert [i["id"] for i in items] == [lib_id] and items[0]["kind"] == "image" and items[0]["prompt"] == "a red boat"
    assert client.get(f"/api/library/{lib_id}/files/image.png").content == PNG
    assert client.get(f"/api/library/{lib_id}/files/..%2Fmeta.json").status_code == 404
    assert any(j["kind"] == "image" and j["status"] == "completed" for j in client.get("/api/jobs").json()["jobs"])
    assert client.delete(f"/api/library/{lib_id}").status_code == 200
    assert client.get(f"/api/library/{lib_id}").status_code == 404

    r = client.post("/v1/audio/speech", json={"input": "Ciao", "voice": "alloy", "model": "tts-1"})
    assert r.status_code == 200 and r.content == b"ID3fake-mp3" and r.headers["content-type"] == "audio/mpeg"
    sent = _Fake.calls[-1][1]
    assert sent["voice"] == "if_sara" and sent["model"] == "speaches-ai/Kokoro-82M-v1.0-ONNX-int8"

    r = client.post("/v1/audio/transcriptions", files={"file": ("a.webm", b"\x1a\x45audio", "audio/webm")},
                    data={"model": "whisper-1", "language": "it"})
    assert r.status_code == 200 and r.json()["text"] == "ciao mondo"
    assert _Fake.calls[-1][1] == {"model": "Systran/faster-whisper-small", "language": "it", "bytes": 7}
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert "Systran/faster-whisper-small" in ids  # another LocalMesh can use this one as its speech server


def test_api_without_services_says_how_to_enable(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    r = client.post("/v1/images/generations", json={"prompt": "x"})
    assert r.status_code == 404 and "--image-worker" in r.json()["error"]["message"]
    assert client.post("/v1/audio/speech", json={"input": "x"}).status_code == 404
    assert client.get("/health").json()["media"] == {"images": False, "speech": False, "video": False, "music": False}


def test_speech_models_are_probed_even_right_after_boot(fake: str, monkeypatch) -> None:
    """time.monotonic() is near 0 on a just-booted machine: the first status must still ask Speaches."""
    from localmesh.runtime import media as media_mod

    monkeypatch.setattr(media_mod.time, "monotonic", lambda: 5.0)
    s = media_mod.SpeechService(fake + "/v1")
    assert s.status()["speech"] == "speaches-ai/Kokoro-82M-v1.0-ONNX-int8"
