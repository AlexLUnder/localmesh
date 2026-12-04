"""Built-in MTP speculative decoding, long Extended context, busy-GPU warning, split GGUFs (Qwen4)."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import httpx
import pytest

from localmesh.hardware.profiler import GPUInfo, HardwareProfiler, HardwareTier
from localmesh.registry.catalog import ModelRegistry, ModelSpec, SpecialistRole
from localmesh.runtime import backend as backend_mod
from localmesh.runtime.backend import LlamaServerBackend, _EarlyExit
from localmesh.runtime.downloader import download_model
from localmesh.runtime.gguf_meta import gguf_mtp_layers, known_sha256, read_gguf_metadata, split_part_names
from localmesh.runtime.tuner import RuntimeTuner


def _gguf(path: Path, kv: list[tuple[str, int, object]]) -> Path:
    """Write a minimal GGUF v3 header. kv: (key, type, value); type 4=u32, 8=string, 9=array of strings."""

    def s(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(kv))
    for key, vtype, value in kv:
        out += s(key) + struct.pack("<I", vtype)
        if vtype == 4:
            out += struct.pack("<I", value)
        elif vtype == 8:
            out += s(str(value))
        elif vtype == 9:
            items = list(value)  # type: ignore[arg-type]
            out += struct.pack("<I", 8) + struct.pack("<Q", len(items)) + b"".join(s(i) for i in items)
    path.write_bytes(out + b"\x00" * 32)
    return path


def _rtx4090(free_gb: float = 22.5):
    return HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        ram_total_gb=32.0,
        ram_available_gb=20.0,
        gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=free_gb)],
    )


# --- GGUF metadata -----------------------------------------------------------------------------------------


def test_gguf_reader_finds_mtp_layers_and_skips_vocab_arrays(tmp_path: Path) -> None:
    f = _gguf(
        tmp_path / "m.gguf",
        [
            ("general.architecture", 8, "qwen35"),
            ("tokenizer.ggml.tokens", 9, ["a", "b", "c"] * 1000),
            ("qwen35.nextn_predict_layers", 4, 1),
        ],
    )
    meta = read_gguf_metadata(f)
    assert meta["general.architecture"] == "qwen35"
    assert "tokenizer.ggml.tokens" not in meta
    assert gguf_mtp_layers(f) == 1

    plain = _gguf(tmp_path / "plain.gguf", [("general.architecture", 8, "llama")])
    assert gguf_mtp_layers(plain) == 0
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"NOPE" * 10)
    assert gguf_mtp_layers(junk) == 0


def test_split_part_names() -> None:
    assert split_part_names("Q-00001-of-00003.gguf") == ["Q-00001-of-00003.gguf", "Q-00002-of-00003.gguf", "Q-00003-of-00003.gguf"]
    assert split_part_names("single.gguf") == ["single.gguf"]


# --- tuner ---------------------------------------------------------------------------------------------------


def test_mtp_replaces_draft_model_when_engine_supports_it(monkeypatch) -> None:
    monkeypatch.delenv("LOCALMESH_MTP", raising=False)
    reg = ModelRegistry.load_default()
    m = reg.get("qwen3.8-27b-coder")
    tuned = RuntimeTuner.tune(m, _rtx4090(), mtp_layers=1, engine_supports_mtp=True, enable_speculative=True)
    assert tuned.spec_type == "draft-mtp"
    assert tuned.draft_max_tokens == 4
    assert tuned.draft_model_path is None

    old_engine = RuntimeTuner.tune(m, _rtx4090(), mtp_layers=1, engine_supports_mtp=False)
    assert old_engine.spec_type is None
    assert any("update the engine" in n for n in old_engine.notes)

    monkeypatch.setenv("LOCALMESH_MTP", "0")
    assert RuntimeTuner.tune(m, _rtx4090(), mtp_layers=1, engine_supports_mtp=True).spec_type is None


def test_mtp_never_used_for_vision_projector_models() -> None:
    vision = ModelRegistry.load_default().get("qwen3.8-27b-vision")
    assert RuntimeTuner.tune(vision, _rtx4090(), mtp_layers=1, engine_supports_mtp=True).spec_type is None


def test_27b_defaults_and_extended_128k_only_with_headroom() -> None:
    m = ModelRegistry.load_default().get("qwen3.8-27b-coder")
    normal = RuntimeTuner.tune(m, _rtx4090())
    assert (normal.ctx_size, normal.kv_quant) == (32768, "q4_0")

    ext = RuntimeTuner.tune(m, _rtx4090(free_gb=22.5), context_preset="extended")
    assert (ext.ctx_size, ext.kv_quant) == (131072, "q4_0")

    # another app holds VRAM: budget ~19 GB -> under 3 GB of headroom -> stays at the tier's 64K
    tight = RuntimeTuner.tune(m, _rtx4090(free_gb=20.0), context_preset="extended")
    assert tight.ctx_size == 65536


# --- catalog -------------------------------------------------------------------------------------------------


def test_qwen4_is_opt_in_until_downloaded() -> None:
    reg = ModelRegistry.load_default()
    prof = _rtx4090()
    assert reg.select_best_model(SpecialistRole.CODER, prof).id == "qwen3.8-27b-coder"

    reg.availability = lambda spec: spec.family in {"qwen4", "qwen3.8"}
    assert reg.select_best_model(SpecialistRole.CODER, prof).id == "qwen4-35b-a3b-coder"
    assert reg.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id == "qwen4-35b-a3b-coder"

    reg.availability = lambda spec: spec.family == "qwen3.8"
    assert reg.select_best_model(SpecialistRole.CODER, prof).id == "qwen3.8-27b-coder"


def test_extra_args_are_allow_listed() -> None:
    base = dict(id="x", name="x", role="coder", hf_repo="r", filename="f.gguf", params_b=1, est_ram_gb=1, est_vram_gb=1, min_tier=0)
    ModelSpec(**base, extra_args=["-ot", "per_layer_token_embd=CPU"])
    with pytest.raises(ValueError):
        ModelSpec(**base, extra_args=["--host", "0.0.0.0"])
    with pytest.raises(ValueError):
        ModelSpec(**base, sampling={"grammar": 1.0})


# --- downloader ----------------------------------------------------------------------------------------------


def test_split_model_downloads_every_part_from_subdir_and_records_sha(tmp_path: Path) -> None:
    import hashlib

    model = ModelRegistry.load_default().get("qwen4-35b-a3b-coder")
    bodies = {1: b"GGUF-part-one", 2: b"GGUF-part-two!"}
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        idx = 1 if "00001-of" in request.url.path else 2
        body = bodies[idx]
        return httpx.Response(
            200, content=body, headers={"content-length": str(len(body)), "x-linked-etag": hashlib.sha256(body).hexdigest()}
        )

    progress: list[tuple[int, int]] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = download_model(model, models_dir=tmp_path, client=client, progress_callback=lambda d, t: progress.append((d, t)))
    assert all("/resolve/main/UD-IQ4_XS/" in p for p in seen) and len(seen) == 2
    assert res.file_path.name.endswith("00001-of-00002.gguf")
    assert (tmp_path / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf").read_bytes() == bodies[2]
    assert progress[-1][0] == len(bodies[1]) + len(bodies[2])  # progress spans both parts
    assert known_sha256(res.file_path) == hashlib.sha256(bodies[1]).hexdigest()

    # a missing second part is fetched again, the complete first part is not
    (tmp_path / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf").unlink()
    seen.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        download_model(model, models_dir=tmp_path, client=client)
    assert len(seen) == 1 and "00002-of" in seen[0]


# --- backend -------------------------------------------------------------------------------------------------


class _FakeProc:
    pid = 4242

    def poll(self):
        return None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0


def _backend_with_model(tmp_path: Path, monkeypatch, *, mtp: bool) -> tuple[LlamaServerBackend, ModelSpec, list]:
    models = tmp_path / "models"
    models.mkdir()
    reg = ModelRegistry.load_default()
    spec = reg.get("qwen3.8-27b-coder")
    kv = [("general.architecture", 8, "qwen35")] + ([("qwen35.nextn_predict_layers", 4, 1)] if mtp else [])
    _gguf(models / spec.filename, kv)
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(backend_mod, "terminate_orphan_servers", lambda *a, **k: [])
    be = LlamaServerBackend(models_dir=models, bin_dir=tmp_path, server_binary=str(fake_bin), registry=reg)
    be._help_cache = "--spec-type none,draft-simple,draft-mtp\n--rpc"
    calls: list[list[str]] = []
    return be, spec, calls


def test_backend_launches_with_mtp_flags(tmp_path: Path, monkeypatch) -> None:
    be, spec, calls = _backend_with_model(tmp_path, monkeypatch, mtp=True)
    monkeypatch.setattr(be, "_spawn_and_wait", lambda cmd, *a: calls.append(cmd) or _FakeProc())
    be.load(spec, _rtx4090())
    cmd = calls[0]
    i = cmd.index("--spec-type")
    assert cmd[i : i + 4] == ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]
    assert cmd[cmd.index("--cache-type-k") + 1] == "q4_0"
    assert be.last_tuned_config.spec_type == "draft-mtp"
    be._servers.clear()


def test_backend_retries_without_speculation_when_engine_rejects_it(tmp_path: Path, monkeypatch) -> None:
    be, spec, calls = _backend_with_model(tmp_path, monkeypatch, mtp=True)

    def spawn(cmd, *a):
        calls.append(cmd)
        if "--spec-type" in cmd:
            raise _EarlyExit("llama-server exited prematurely (code 1): unknown spec type")
        return _FakeProc()

    monkeypatch.setattr(be, "_spawn_and_wait", spawn)
    be.load(spec, _rtx4090())
    assert len(calls) == 2
    assert "--spec-type" not in calls[1] and "--spec-draft-n-max" not in calls[1]
    assert "-t" in calls[1]  # unrelated flags untouched
    assert be.last_tuned_config.spec_type is None
    be._servers.clear()


def test_backend_without_mtp_layers_sends_no_spec_flags(tmp_path: Path, monkeypatch) -> None:
    be, spec, calls = _backend_with_model(tmp_path, monkeypatch, mtp=False)
    monkeypatch.setattr(be, "_spawn_and_wait", lambda cmd, *a: calls.append(cmd) or _FakeProc())
    be.load(spec, _rtx4090())
    assert "--spec-type" not in calls[0]
    be._servers.clear()


def test_backend_refuses_split_model_with_missing_part(tmp_path: Path, monkeypatch) -> None:
    be, _spec, _calls = _backend_with_model(tmp_path, monkeypatch, mtp=False)
    q4 = ModelRegistry.load_default().get("qwen4-35b-a3b-coder")
    _gguf(be.models_dir / q4.filename, [("general.architecture", 8, "qwen4")])
    with pytest.raises(FileNotFoundError, match="00002-of-00002"):
        be.load(q4, _rtx4090())


def test_qwen4_sampling_and_engram_args(tmp_path: Path, monkeypatch) -> None:
    be, _spec, calls = _backend_with_model(tmp_path, monkeypatch, mtp=False)
    q4 = ModelRegistry.load_default().get("qwen4-35b-a3b-coder")
    for name in q4.part_filenames():
        _gguf(be.models_dir / name, [("general.architecture", 8, "qwen4"), ("qwen4.nextn_predict_layers", 4, 1)])
    monkeypatch.setattr(be, "_spawn_and_wait", lambda cmd, *a: calls.append(cmd) or _FakeProc())
    be.load(q4, _rtx4090())
    cmd = calls[0]
    assert cmd[cmd.index("-ot") + 1] == "per_layer_token_embd=CPU"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "2"
    be._servers.clear()


# --- busy GPU ------------------------------------------------------------------------------------------------


def test_gpu_contention_reported_only_when_other_apps_hold_vram(monkeypatch) -> None:
    assert HardwareProfiler.gpu_contention(_rtx4090(free_gb=22.5)) is None
    busy = HardwareProfiler.gpu_contention(_rtx4090(free_gb=4.0))
    assert busy is not None and busy["used_by_others_gb"] == pytest.approx(19.99)

    def fake_run(*a, **k):
        return subprocess.CompletedProcess(
            a,
            0,
            stdout=(
                "2144, C:\\Windows\\System32\\dwm.exe, [N/A]\n"
                "5232, C:\\Windows\\explorer.exe, [N/A]\n"
                "31416, C:\\Program Files\\NVIDIA Corporation\\NVIDIA app\\CEF\\NVIDIA Overlay.exe, [N/A]\n"
                "7216, C:\\Users\\a\\AppData\\Local\\Programs\\OpenBot\\OpenBot.exe, [N/A]\n"
                "17828, C:\\Users\\a\\qwen4-unsloth\\llama\\llama-server.exe, [N/A]\n"
                "77, /usr/bin/python3, 2048\n"
            ),
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    procs = HardwareProfiler.gpu_processes()
    names = [p["name"] for p in procs]
    assert "dwm.exe" not in names and "explorer.exe" not in names and "NVIDIA Overlay.exe" not in names
    assert names[:2] == ["python3", "llama-server.exe"]  # heavy GPU users first, largest known size first
    assert procs[0]["used_gb"] == 2.0 and procs[1]["used_gb"] is None


def test_api_system_exposes_gpu_busy_and_redetect_unloads_first(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    order: list[str] = []
    monkeypatch.setattr(HardwareProfiler, "detect", classmethod(lambda cls, override_tier=None: order.append("detect") or _rtx4090(free_gb=4.0)))
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite")
    client = TestClient(app)
    payload = client.get("/api/system").json()
    assert "gpu_busy" in payload  # None in mock mode (no real GPU probing)

    from localmesh.runtime.pool import ModelPoolManager

    real_unload = ModelPoolManager.unload_all
    monkeypatch.setattr(ModelPoolManager, "unload_all", lambda self: order.append("unload") or real_unload(self))
    order.clear()
    assert client.post("/api/tier", json={"tier": None}).status_code == 200
    assert order[:2] == ["unload", "detect"]
    assert HardwareTier(client.get("/api/system").json()["hardware"]["tier"]) == HardwareTier.TIER_2_PROSUMER


def test_deleting_a_split_model_removes_every_part(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    models = tmp_path / "models"
    models.mkdir()
    q4 = ModelRegistry.load_default().get("qwen4-35b-a3b-coder")
    for name in q4.part_filenames():
        (models / name).write_bytes(b"GGUF" + b"\x00" * 16)
    (models / (q4.filename + ".sha256")).write_text("ab" * 32 + " 20\n")
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=models))
    r = client.delete(f"/api/models/disk/{q4.filename}")
    assert r.status_code == 200, r.text
    assert not list(models.iterdir())
