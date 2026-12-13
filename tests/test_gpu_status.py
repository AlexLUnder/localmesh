"""Read-only GPU status: who holds the card (the external LLM service or a neighbour such as the image worker)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localmesh.hardware.profiler import GPUInfo, HardwareProfiler
from localmesh.registry.catalog import ModelRegistry
from localmesh.runtime import backend as backend_mod
from localmesh.runtime import gpu_status as gs
from localmesh.runtime.external import parse_external_specs
from localmesh.runtime.gpu_status import GpuNeighbor, gpu_status, parse_gpu_neighbors


class _Worker(BaseHTTPRequestHandler):
    body: dict = {}

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/props":
            data = json.dumps({"default_generation_settings": {"n_ctx": 65536}, "total_slots": 1}).encode()
        elif self.path == "/llm-health":
            data = json.dumps({"status": "ok"}).encode()
        else:
            data = json.dumps(_Worker.body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def worker(monkeypatch):
    monkeypatch.setattr(gs, "_TTL_S", 0.0)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Worker)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_neighbor_states_from_the_image_worker_health(worker) -> None:
    n = GpuNeighbor("flux", f"{worker}/health")
    for body, state in (
        ({"ok": True, "busy": False, "warm": False, "turn": "idle"}, "idle"),
        ({"ok": True, "busy": False, "warm": False, "turn": "preparing"}, "preparing"),
        ({"ok": True, "busy": True, "warm": True, "turn": "flux"}, "active"),
        ({"ok": True, "busy": False, "warm": False, "turn": "restoring"}, "restoring"),
        ({"ok": True, "warm": True}, "active"),  # a worker without turns: warm model = holding the GPU
    ):
        _Worker.body = body
        st = n.status()
        assert st["reachable"] and st["state"] == state
    assert GpuNeighbor("gone", "http://127.0.0.1:9/health").status() == {
        "name": "gone", "reachable": False, "state": "unknown", "rendering": False, "warm": False}


def test_parse_gpu_neighbors() -> None:
    ns = parse_gpu_neighbors(["flux=http://10.0.0.1:11436/health, train=http://10.0.0.1:9000/s"])
    assert [(n.name, n.url) for n in ns] == [("flux", "http://10.0.0.1:11436/health"), ("train", "http://10.0.0.1:9000/s")]
    for bad in (["flux"], ["=http://x"], ["flux=ftp://x"]):
        with pytest.raises(ValueError):
            parse_gpu_neighbors(bad)
    assert parse_gpu_neighbors(None) == [] and gpu_status([], []) is None


def test_holder_is_the_llm_service_then_the_neighbor_during_its_turn(worker, tmp_path: Path) -> None:
    reg = ModelRegistry.load_default()
    marker = tmp_path / "turno-flux.txt"
    flux = [GpuNeighbor("flux", f"{worker}/health")]
    _Worker.body = {"ok": True, "turn": "idle"}
    up = parse_external_specs([f"qwen4-35b-a3b={worker}/llm-health-base"], reg, pause_file=marker)
    srv = next(iter(up.values()))
    srv.healthy = lambda **kw: True  # type: ignore[method-assign]
    st = gpu_status(up.values(), flux)
    assert (st["holder"], st["holder_kind"]) == ("qwen4-35b-a3b", "llm") and len(st["llm"]) == 1

    # FLUX turn: the LLM service is stopped (marker written), the worker reports its turn
    srv.healthy = lambda **kw: False  # type: ignore[method-assign]
    marker.write_text("x")
    _Worker.body = {"ok": True, "busy": True, "warm": True, "turn": "flux"}
    st = gpu_status(up.values(), flux)
    assert (st["holder"], st["holder_kind"]) == ("flux", "neighbor") and st["since_s"] is not None
    assert st["llm"][0]["state"] == "paused"

    # paused but no neighbour known to hold it
    st = gpu_status(up.values(), [])
    assert st["holder"] is None and st["holder_kind"] == "other"


def _busy_4090(cls=None, override_tier=None):
    return HardwareProfiler.classify(
        os_name="Windows", cpu_arch="AMD64", cpu_cores_physical=16, cpu_cores_logical=32, ram_total_gb=32.0,
        ram_available_gb=12.0,
        gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=1.6)],
    )


def test_api_reports_gpu_status_and_drops_the_misleading_busy_warning(tmp_path: Path, monkeypatch, worker) -> None:
    """gpu-node: the 'other app' holding the card is the Qwen4 service LocalMesh itself uses -> no 'smaller models' warning."""
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod
    from localmesh.runtime.external import ExternalServer

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(_busy_4090))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    monkeypatch.setattr(HardwareProfiler, "gpu_processes", staticmethod(lambda: []))
    monkeypatch.setattr(ExternalServer, "healthy", lambda self, **kw: True)
    _Worker.body = {"ok": True, "turn": "idle", "warm": False, "busy": False}
    common = dict(mock=False, models_dir=tmp_path / "models", bin_dir=tmp_path / "bin")
    app = api_mod.create_app(db_path=tmp_path / "a.sqlite", external_servers=[f"qwen4-35b-a3b={worker}"],
                             gpu_neighbors=[f"flux={worker}/health"], **common)
    data = TestClient(app).get("/api/system").json()
    assert data["gpu_status"]["holder"] == "qwen4-35b-a3b" and data["gpu_status"]["neighbors"][0]["state"] == "idle"
    assert data["gpu_busy"] is None

    plain = api_mod.create_app(db_path=tmp_path / "b.sqlite", **common)
    data = TestClient(plain).get("/api/system").json()
    assert data["gpu_status"] is None and data["gpu_busy"] is not None  # unchanged without --external
