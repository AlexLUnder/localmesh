"""serve --chat-priority: a chat that waits for the GPU frees a neighbour that holds it warm but idle."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localmesh.hardware.profiler import GPUInfo, HardwareProfiler
from localmesh.runtime import backend as backend_mod
from localmesh.runtime.gpu_status import GpuNeighbor, claim_gpu_for_chat


class _Box(BaseHTTPRequestHandler):
    """One fake machine: the LLM server (/health, /props, /v1/...) and the image worker (/flux/health, /flux/unload)."""

    llm_up = False
    flux = {"turn": "flux", "warm": True, "busy": False}
    unloads = 0
    unload_status = 200

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"} if _Box.llm_up else {"error": "down"}, 200 if _Box.llm_up else 502)
        elif self.path == "/props":
            self._json({"default_generation_settings": {"n_ctx": 65536}, "modalities": {"vision": False}})
        elif self.path == "/flux/health":
            self._json({"ok": True, **_Box.flux})
        else:
            self._json({}, 404)

    def do_POST(self):
        if self.path == "/flux/unload":
            _Box.unloads += 1
            if _Box.unload_status == 200:
                _Box.flux = {"turn": "restoring", "warm": False, "busy": False}
                _Box.llm_up = True  # the worker starts the LLM server again after an unload
                self._json({"ok": True, "unloaded": True})
            else:
                self._json({"detail": "generation in progress"}, _Box.unload_status)
            return
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._json({"choices": [{"message": {"role": "assistant", "content": "ciao"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1}})


@pytest.fixture()
def box():
    _Box.llm_up, _Box.unloads, _Box.unload_status = False, 0, 200
    _Box.flux = {"turn": "flux", "warm": True, "busy": False}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Box)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _client(tmp_path: Path, monkeypatch, url: str, *, chat_priority: bool):
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod
    from localmesh.runtime import external as external_mod

    def gpu(cls=None, override_tier=None):
        return HardwareProfiler.classify(
            os_name="Windows", cpu_arch="AMD64", cpu_cores_physical=16, cpu_cores_logical=32, ram_total_gb=32.0,
            ram_available_gb=12.0,
            gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=1.5)])

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(gpu))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    monkeypatch.setattr(external_mod, "_HEALTH_TTL_S", 0.0)
    marker = tmp_path / "turno-flux.txt"
    marker.write_text("flux")
    app = api_mod.create_app(mock=False, db_path=tmp_path / "a.sqlite", models_dir=tmp_path / "models",
                             bin_dir=tmp_path / "bin", external_servers=[f"qwen4-35b-a3b={url}"],
                             external_pause_file=marker, gpu_neighbors=[f"flux={url}/flux/health"],
                             chat_priority=chat_priority)
    return TestClient(app)


def test_unload_url_sits_next_to_the_health_url() -> None:
    assert GpuNeighbor("flux", "http://h:11436/health").unload_url() == "http://h:11436/unload"
    assert GpuNeighbor("flux", "http://h:1/api/health").unload_url() == "http://h:1/api/unload"


def test_a_rendering_neighbour_is_never_asked_to_unload(box) -> None:
    _Box.flux = {"turn": "flux", "warm": True, "busy": True}
    assert claim_gpu_for_chat([GpuNeighbor("flux", f"{box}/flux/health")]) is None
    assert _Box.unloads == 0


def test_a_refusal_is_not_a_claim(box) -> None:
    _Box.unload_status = 409
    assert claim_gpu_for_chat([GpuNeighbor("flux", f"{box}/flux/health")]) is None
    assert _Box.unloads == 1


def test_chat_waits_for_the_freed_gpu_and_is_answered(tmp_path: Path, monkeypatch, box) -> None:
    client = _client(tmp_path, monkeypatch, box, chat_priority=True)
    r = client.post("/v1/chat/completions", json={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "ciao"}]})
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "ciao"
    assert _Box.unloads == 1


def test_without_the_flag_the_neighbour_is_left_alone(tmp_path: Path, monkeypatch, box) -> None:
    client = _client(tmp_path, monkeypatch, box, chat_priority=False)
    r = client.post("/v1/chat/completions", json={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "ciao"}]})
    assert r.status_code == 503 and r.json()["error"]["type"] == "gpu_turn"
    assert r.json()["error"]["holder"] == "flux"
    assert _Box.unloads == 0
