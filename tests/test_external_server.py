"""--external: use a llama-server another service keeps loaded (e.g. the user's Qwen4 service on :11450)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localmesh.hardware.profiler import GPUInfo, HardwareProfiler
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime import backend as backend_mod
from localmesh.runtime.backend import LlamaServerBackend
from localmesh.runtime.external import parse_external_specs
from localmesh.runtime.pool import ModelPoolManager


class _FakeLlama(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def log_message(self, *a):  # quiet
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
            self._json({"default_generation_settings": {"n_ctx": 65536}})
        else:
            self._json({}, 404)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeLlama.requests.append(payload)
        self._json(
            {
                "choices": [{"message": {"role": "assistant", "content": "hello from the external server"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6},
            }
        )


@pytest.fixture()
def fake_server():
    _FakeLlama.requests = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlama)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _busy_4090():
    # the external service holds most of the card: only ~6 GB left for LocalMesh
    return HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        ram_total_gb=32.0,
        ram_available_gb=12.0,
        gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=6.0)],
    )


def test_parse_external_specs_maps_every_role_of_the_gguf(fake_server) -> None:
    reg = ModelRegistry.load_default()
    m = parse_external_specs([f"qwen4-35b-a3b={fake_server}/v1/"], reg)
    assert list(m) == ["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"]
    assert m["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"].base_url == fake_server
    with pytest.raises(ValueError):
        parse_external_specs(["nope=http://127.0.0.1:1"], reg)
    with pytest.raises(ValueError):
        parse_external_specs(["qwen4-35b-a3b"], reg)
    with pytest.raises(ValueError):
        parse_external_specs(["qwen4-35b-a3b=file:///etc/passwd"], reg)


def test_selection_prefers_the_external_model_even_without_vram(fake_server) -> None:
    reg = ModelRegistry.load_default()
    ext = parse_external_specs([f"qwen4-35b-a3b={fake_server}"], reg)
    be = LlamaServerBackend.__new__(LlamaServerBackend)  # only serves_externally is needed here
    be.external_servers = ext
    reg.served_externally = be.serves_externally
    prof = _busy_4090()
    for role in (SpecialistRole.CODER, SpecialistRole.REASONER, SpecialistRole.WRITER):
        assert reg.select_best_model(role, prof, prefer_available=True).family == "qwen4"
    assert reg.select_best_model(SpecialistRole.ROUTER, prof).family != "qwen4"


def test_backend_and_pool_use_the_external_server_without_a_process(tmp_path: Path, monkeypatch, fake_server) -> None:
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    reg = ModelRegistry.load_default()
    ext = parse_external_specs([f"qwen4-35b-a3b={fake_server}"], reg)
    be = LlamaServerBackend(models_dir=tmp_path, bin_dir=tmp_path, server_binary="/nonexistent/llama-server",
                            registry=reg, external_servers=ext)
    pool = ModelPoolManager(be, _busy_4090())
    spec = reg.get("qwen4-35b-a3b-coder")
    res, load_ms = pool.generate(spec, "sys", "hi", max_tokens=32)
    assert load_ms == 0.0
    assert res.content == "hello from the external server"
    assert _FakeLlama.requests and _FakeLlama.requests[0]["messages"][1]["content"] == "hi"
    assert be._servers[spec.id].ctx_size == 65536  # fitted to the external server's context
    assert pool.stats().used_memory_gb == 0.0
    assert be.openai_base_url(spec.id) == f"{fake_server}/v1"
    # the reasoner role shares it; unloading never touches the external service
    pool.generate(reg.get("qwen4-35b-a3b-reasoner"), "sys", "again", max_tokens=8)
    pool.unload_all()
    assert len(_FakeLlama.requests) == 2


def test_falls_back_to_local_when_the_external_server_is_down(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    reg = ModelRegistry.load_default()
    ext = parse_external_specs(["qwen4-35b-a3b=http://127.0.0.1:9"], reg)  # nothing listens on port 9
    be = LlamaServerBackend(models_dir=tmp_path, bin_dir=tmp_path, registry=reg, external_servers=ext)
    assert not be.serves_externally(reg.get("qwen4-35b-a3b-coder"))
    with pytest.raises(FileNotFoundError):  # tries its own copy of the GGUF (absent here)
        be.load(reg.get("qwen4-35b-a3b-coder"), _busy_4090())


def test_api_system_marks_externally_served_specialists(tmp_path: Path, monkeypatch, fake_server) -> None:
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(lambda cls, override_tier=None: _busy_4090()))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    app = api_mod.create_app(
        mock=False, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "models", bin_dir=tmp_path / "bin",
        external_servers=[f"qwen4-35b-a3b={fake_server}"],
    )
    data = TestClient(app).get("/api/system").json()
    by_role = {s["role"]: s for s in data["specialists"]}
    for role in ("coder", "reasoner", "writer"):
        assert by_role[role]["model_id"].startswith("qwen4-35b-a3b")
        assert by_role[role]["served_by"] == fake_server
        assert by_role[role]["downloaded"] is True
    assert by_role["router"]["served_by"] is None


def test_output_budget_is_not_shrunk_by_vram_held_by_the_external_server(tmp_path: Path, monkeypatch, fake_server) -> None:
    """gpu-node: Qwen4 service holds the GPU -> 1.5 GB local budget; replies were capped at tier 0's 3584 tokens."""
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    def tiny_budget(cls, override_tier=None):
        return HardwareProfiler.classify(
            os_name="Windows", cpu_arch="AMD64", cpu_cores_physical=16, cpu_cores_logical=32, ram_total_gb=32.0,
            ram_available_gb=12.0,
            gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=1.3)],
        )

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(tiny_budget))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    common = dict(mock=False, models_dir=tmp_path / "models", bin_dir=tmp_path / "bin")
    with_ext = api_mod.create_app(db_path=tmp_path / "a.sqlite", external_servers=[f"qwen4-35b-a3b={fake_server}"], **common)
    budget = TestClient(with_ext).get("/api/system").json()["context_budget"]
    assert budget["max_output_tokens"] == 16384  # a quarter of the external server's 64K window, not tier 0's 3584
    # the chat memory grows with the window too: ~37% of 64K tokens (~98K chars), not the tier's few thousand
    assert budget["max_history_chars"] == int(65536 * 4 * 0.375) and budget["max_doc_chars"] == int(65536 * 4 * 0.09)
    assert budget["max_turns"] == 40
    without = api_mod.create_app(db_path=tmp_path / "b.sqlite", **common)
    assert TestClient(without).get("/api/system").json()["context_budget"]["max_output_tokens"] == 3584


def test_truncated_blender_script_gets_an_actionable_message() -> None:
    from localmesh.runtime.blender_exec import check_blender_script_safety

    cut = "import bpy\n\nbpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0,\n"
    msg = check_blender_script_safety(cut)
    assert msg and msg.startswith("The script is incomplete: the answer was cut off")


def test_coder_prompt_and_sampling_do_not_force_short_code() -> None:
    reg = ModelRegistry.load_default()
    for mid in ("qwen4-35b-a3b-coder", "qwen3.8-27b-coder"):
        assert "240 lines" not in reg.get(mid).system_prompt
    assert reg.get("qwen4-35b-a3b-coder").sampling["presence_penalty"] == 0.0
    assert reg.get("qwen4-35b-a3b-writer").sampling["presence_penalty"] == 1.5


def _free_4090(cls=None, override_tier=None):
    # right after the external server restarted: it has not paged its weights into VRAM yet
    return HardwareProfiler.classify(
        os_name="Windows", cpu_arch="AMD64", cpu_cores_physical=16, cpu_cores_logical=32, ram_total_gb=32.0,
        ram_available_gb=12.0,
        gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=22.4)],
    )


def test_vram_of_a_local_external_server_is_reserved_even_when_it_looks_free(tmp_path: Path, monkeypatch, fake_server) -> None:
    """gpu-node 2026-12-04: Qwen4 (lazy loading) had just restarted, LocalMesh saw 22 GB free and loaded a 26B beside it."""
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(_free_4090))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    common = dict(mock=False, models_dir=tmp_path / "models", bin_dir=tmp_path / "bin")
    app = api_mod.create_app(db_path=tmp_path / "a.sqlite", external_servers=[f"qwen4-35b-a3b={fake_server}"], **common)
    data = TestClient(app).get("/api/system").json()
    assert data["hardware"]["safe_memory_budget_gb"] == pytest.approx(23.99 - 20.5 - 1.5, abs=0.01)
    vision = next(s for s in data["specialists"] if s["role"] == "vision")
    assert vision["params_b"] < 20  # not the 27B that shares the card with the external model

    plain = api_mod.create_app(db_path=tmp_path / "b.sqlite", **common)
    assert TestClient(plain).get("/api/system").json()["hardware"]["safe_memory_budget_gb"] > 15  # no external: unchanged


def test_budget_shrinks_when_the_external_server_comes_back(tmp_path: Path, monkeypatch, fake_server) -> None:
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod
    from localmesh.runtime.external import ExternalServer

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(_free_4090))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    up = {"v": False}
    monkeypatch.setattr(ExternalServer, "healthy", lambda self, **kw: up["v"])
    app = api_mod.create_app(mock=False, db_path=tmp_path / "a.sqlite", models_dir=tmp_path / "models", bin_dir=tmp_path / "bin",
                             external_servers=[f"qwen4-35b-a3b={fake_server}"])
    client = TestClient(app)
    assert client.get("/api/system").json()["hardware"]["safe_memory_budget_gb"] > 15  # server down: LocalMesh may use the card
    up["v"] = True
    assert client.get("/api/system").json()["hardware"]["safe_memory_budget_gb"] < 2.5  # back: its VRAM is reserved again


def test_a_remote_external_server_reserves_nothing_here() -> None:
    from localmesh.runtime.external import ExternalServer, local_reservation_gb

    reg = ModelRegistry.load_default()
    srv = ExternalServer("http://10.9.8.7:11450")
    srv.healthy = lambda **kw: True  # type: ignore[method-assign]
    servers = {"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": srv}
    assert local_reservation_gb(servers, reg, {"127.0.0.1", "localhost"}) == 0.0
    assert local_reservation_gb(servers, reg, {"10.9.8.7"}) == 20.5


def test_wizard_shows_the_external_model_even_while_it_is_paused(tmp_path: Path, monkeypatch) -> None:
    """gpu-node 2026-12-05: with Qwen4 paused for another app's GPU turn, the wizard offered 4B downloads."""
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(_free_4090))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    app = api_mod.create_app(db_path=tmp_path / "a.sqlite", mock=False, models_dir=tmp_path / "models",
                             bin_dir=tmp_path / "bin", external_servers=["qwen4-35b-a3b=http://127.0.0.1:9"])
    specs = {s["role"]: s for s in TestClient(app).get("/api/system").json()["specialists"]}
    for role in ("coder", "reasoner", "writer"):
        assert specs[role]["model_id"].startswith("qwen4-35b-a3b") and specs[role]["served_by"] and specs[role]["downloaded"]


def test_every_part_of_a_split_gguf_counts_as_in_use(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    models = tmp_path / "models"
    models.mkdir()
    for part in ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", "old.gguf"):
        (models / part).write_bytes(b"x")
    app = api_mod.create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=models)
    files = {f["filename"]: f for f in TestClient(app).get("/api/models/disk").json()["files"]}
    assert files["Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"]["in_catalog"]  # not offered to 'Clean Unused'
    assert files["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"]["in_catalog"] and not files["old.gguf"]["in_catalog"]


def test_thinking_requests_get_the_thinking_sampling(tmp_path: Path, monkeypatch, fake_server) -> None:
    """Claude Code (2026-12-05) sends thinking {"type": "adaptive"} and no temperature: Qwen4 must think, with its
    official thinking sampling (1.0 / top_p 0.95), not LocalMesh's 0.2 and the non-thinking top_p 0.8."""
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(_free_4090))
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    app = api_mod.create_app(mock=False, db_path=tmp_path / "a.sqlite", models_dir=tmp_path / "models",
                             bin_dir=tmp_path / "bin", external_servers=[f"qwen4-35b-a3b={fake_server}"])
    client = TestClient(app)
    msg = {"model": "qwen4-35b-a3b", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}

    def sent(path: str, body: dict) -> dict:
        _FakeLlama.requests.clear()
        r = client.post(path, json=body)
        assert r.status_code == 200, r.text
        return _FakeLlama.requests[-1]

    s = sent("/v1/messages", {**msg, "thinking": {"type": "adaptive", "display": "omitted"}})
    assert s["chat_template_kwargs"]["enable_thinking"] is True
    assert (s["temperature"], s["top_p"], s["top_k"], s["presence_penalty"]) == (1.0, 0.95, 20, 0.0)
    s = sent("/v1/messages", {**msg, "thinking": {"type": "enabled", "budget_tokens": 2000}, "temperature": 0.6})
    assert s["chat_template_kwargs"]["enable_thinking"] is True and s["temperature"] == 0.6 and s["top_p"] == 0.95
    s = sent("/v1/messages", msg)  # no thinking: the non-thinking profile and LocalMesh's low default
    assert s["chat_template_kwargs"]["enable_thinking"] is False and (s["temperature"], s["top_p"]) == (0.2, 0.8)
    s = sent("/v1/chat/completions", {**msg, "reasoning_effort": "medium"})
    assert s["reasoning_effort"] == "high"  # Qwen templates reject "medium" with a 400 (pi, OpenAI SDKs)
    s = sent("/v1/chat/completions", {**msg, "reasoning_effort": "high"})
    assert s["chat_template_kwargs"]["enable_thinking"] is True and (s["temperature"], s["top_p"]) == (1.0, 0.95)
    s = sent("/v1/chat/completions", msg)
    assert (s["temperature"], s["top_p"]) == (0.2, 0.8)
