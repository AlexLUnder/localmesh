"""/v1 for apps that talk to the user's external Qwen4 through LocalMesh (the phone app's bridge, 2026-12-05):
reasoning on/off, no injected role prompt, images to Qwen4 itself, a recognisable error during a GPU turn."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localmesh.api import client_thinking
from localmesh.hardware.profiler import GPUInfo, HardwareProfiler
from localmesh.registry.catalog import ModelRegistry
from localmesh.runtime import backend as backend_mod
from localmesh.runtime.external import external_for, local_reservation_gb, parse_external_specs

QWEN4 = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"


class _Fake(BaseHTTPRequestHandler):
    requests: list[dict] = []
    vision = True

    def log_message(self, *a):
        pass

    def _json(self, obj: dict, code: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"})
        elif self.path == "/props":
            self._json({"default_generation_settings": {"n_ctx": 65536}, "modalities": {"vision": _Fake.vision}})
        else:
            self._json({}, 404)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.requests.append(payload)
        self._json({"choices": [{"message": {"role": "assistant", "content": "rosso"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1}})


@pytest.fixture()
def fake_server():
    _Fake.requests = []
    _Fake.vision = True
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _busy_4090(cls=None, override_tier=None):
    return HardwareProfiler.classify(
        os_name="Windows", cpu_arch="AMD64", cpu_cores_physical=16, cpu_cores_logical=32, ram_total_gb=32.0,
        ram_available_gb=12.0,
        gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=1.5)],
    )


def _client(tmp_path: Path, monkeypatch, url: str, **kw):
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(_busy_4090))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    app = api_mod.create_app(mock=False, db_path=tmp_path / "a.sqlite", models_dir=tmp_path / "models",
                             bin_dir=tmp_path / "bin", external_servers=[f"qwen4-35b-a3b={url}"], **kw)
    return TestClient(app)


def test_client_thinking_reads_every_common_switch() -> None:
    assert client_thinking(None) is None
    assert client_thinking({"reasoning_effort": "off"}) is False
    assert client_thinking({"reasoning_effort": "none"}) is False
    assert client_thinking({"reasoning_effort": "high"}) is True
    assert client_thinking({"think": False}) is False
    assert client_thinking({"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "off"}) is True


def test_reasoning_is_off_by_default_and_follows_the_client(tmp_path: Path, monkeypatch, fake_server) -> None:
    client = _client(tmp_path, monkeypatch, fake_server)
    base = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Di solo: ok"}]}
    for extra, want in (({}, False), ({"reasoning_effort": "off"}, False), ({"reasoning_effort": "high"}, True),
                        ({"chat_template_kwargs": {"enable_thinking": True}}, True)):
        r = client.post("/v1/chat/completions", json={**base, **extra})
        assert r.status_code == 200, r.text
        sent = _Fake.requests[-1]
        assert sent["chat_template_kwargs"]["enable_thinking"] is want, extra
    assert _Fake.requests[2]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in _Fake.requests[1]


def test_no_role_prompt_is_injected_for_a_named_model_or_with_tools(tmp_path: Path, monkeypatch, fake_server) -> None:
    """With LocalMesh's coder prompt Qwen4 skipped the tool call 2 times in 6 (gpu-node, 2026-12-05)."""
    client = _client(tmp_path, monkeypatch, fake_server)
    tools = [{"type": "function", "function": {"name": "stato_macchine", "parameters": {"type": "object", "properties": {}}}}]
    msgs = [{"role": "user", "content": "Come sta il home PC?"}]
    client.post("/v1/chat/completions", json={"model": "qwen4-35b-a3b", "messages": msgs})
    client.post("/v1/chat/completions", json={"model": "localmesh-coder", "messages": msgs, "tools": tools})
    client.post("/v1/chat/completions", json={"model": "localmesh-coder", "messages": msgs})
    roles = [[m["role"] for m in r["messages"]] for r in _Fake.requests]
    assert roles == [["user"], ["user"], ["system", "user"]]


def test_images_for_qwen4_go_to_qwen4_when_it_has_its_projector(tmp_path: Path, monkeypatch, fake_server) -> None:
    client = _client(tmp_path, monkeypatch, fake_server)
    img = [{"type": "text", "text": "che colore è?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    r = client.post("/v1/chat/completions", json={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": img}]})
    assert r.status_code == 200, r.text
    assert _Fake.requests[-1]["model"] == "qwen4-35b-a3b-vision"
    vision = next(s for s in client.get("/api/system").json()["specialists"] if s["role"] == "vision")
    assert vision["served_by"] == fake_server


def test_a_server_without_projector_never_gets_images(fake_server) -> None:
    _Fake.vision = False
    reg = ModelRegistry.load_default()
    ext = parse_external_specs([f"qwen4-35b-a3b={fake_server}"], reg)
    assert external_for(reg.get("qwen4-35b-a3b-coder"), ext) is not None
    assert external_for(reg.get("qwen4-35b-a3b-vision"), ext) is None
    # and its VRAM reservation is the text model's, not the projector's
    assert local_reservation_gb(ext, reg, {"127.0.0.1"}) == 20.5


def test_gpu_turn_gives_a_recognisable_503(tmp_path: Path, monkeypatch) -> None:
    marker = tmp_path / "turno-flux.txt"
    marker.write_text("flux")
    client = _client(tmp_path, monkeypatch, "http://127.0.0.1:9", external_pause_file=marker)  # Qwen4 stopped
    r = client.post("/v1/chat/completions", json={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "ciao"}]})
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["type"] == "gpu_turn" and err["retry_after_s"] >= 15 and err["model"] == "qwen4-35b-a3b"
    assert int(r.headers["Retry-After"]) == err["retry_after_s"]
    assert "turn" in client.get("/health").json()
