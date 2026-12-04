"""Custom models: any public GGUF from Hugging Face becomes an opt-in catalog entry."""

from __future__ import annotations

from pathlib import Path

import pytest

from localmesh.hardware.profiler import GPUInfo, HardwareProfiler
from localmesh.registry import custom
from localmesh.registry.catalog import ModelRegistry, SpecialistRole

GB = 1024**3
TREE = [
    {"type": "file", "path": "README.md", "size": 100},
    {"type": "file", "path": "Model-12B-Q4_K_M.gguf", "size": 10, "lfs": {"size": int(7.4 * GB)}},
    {"type": "file", "path": "Model-12B-Q8_0.gguf", "size": int(13.1 * GB)},
    {"type": "file", "path": "mmproj-Model-12B-f16.gguf", "size": GB},
    {"type": "directory", "path": "UD-IQ4_XS", "size": 0},
    {"type": "file", "path": "UD-IQ4_XS/Model-12B-UD-IQ4_XS-00001-of-00002.gguf", "size": 4 * GB},
    {"type": "file", "path": "UD-IQ4_XS/Model-12B-UD-IQ4_XS-00002-of-00002.gguf", "size": 3 * GB},
    {"type": "file", "path": "../evil.gguf", "size": GB},
]


class _Resp:
    def __init__(self, status=200, data=None):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_parse_hf_source_accepts_repo_names_and_links_only() -> None:
    assert custom.parse_hf_source(" unsloth/Qwen3.5-9B-GGUF ") == ("unsloth/Qwen3.5-9B-GGUF", None)
    assert custom.parse_hf_source("https://huggingface.co/unsloth/Qwen3.5-9B-GGUF") == ("unsloth/Qwen3.5-9B-GGUF", None)
    assert custom.parse_hf_source("https://huggingface.co/a/b/blob/main/UD-Q4/x-00001-of-00002.gguf") == ("a/b", "UD-Q4/x-00001-of-00002.gguf")
    assert custom.parse_hf_source("https://huggingface.co/a/b/resolve/main/x.gguf?download=true") == ("a/b", "x.gguf")
    for bad in ("", "justname", "http://huggingface.co/a/b", "https://evil.example/a/b", "a/b/c/d", "a/../b",
                "https://huggingface.co/a/b/blob/main/readme.md", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            custom.parse_hf_source(bad)


def test_list_repo_ggufs_groups_split_files_and_skips_projectors(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(custom.httpx, "get", lambda url, **kw: calls.append(url) or _Resp(200, TREE))
    files = custom.list_repo_ggufs("owner/Model-12B-GGUF")
    assert calls == ["https://huggingface.co/api/models/owner/Model-12B-GGUF/tree/main"]
    assert [(f["path"], f["parts"], round(f["size_bytes"] / GB, 1)) for f in files] == [
        ("UD-IQ4_XS/Model-12B-UD-IQ4_XS-00001-of-00002.gguf", 2, 7.0),
        ("Model-12B-Q4_K_M.gguf", 1, 7.4),
        ("Model-12B-Q8_0.gguf", 1, 13.1),
    ]
    monkeypatch.setattr(custom.httpx, "get", lambda url, **kw: _Resp(404))
    with pytest.raises(ValueError, match="No repository"):
        custom.list_repo_ggufs("owner/none")
    monkeypatch.setattr(custom.httpx, "get", lambda url, **kw: _Resp(401))
    with pytest.raises(ValueError, match="private or gated"):
        custom.list_repo_ggufs("owner/gated")


def test_build_save_load_and_selection(tmp_path: Path) -> None:
    reg = ModelRegistry.load_default()
    specs = custom.build_custom_specs("owner/Model-12B-GGUF", "UD-IQ4_XS/Model-12B-UD-IQ4_XS-00001-of-00002.gguf",
                                      7 * GB, ["coder", "Reasoner", "coder"], reg)
    assert [s.role.value for s in specs] == ["coder", "reasoner"]
    c = specs[0]
    assert c.id == "custom-owner-model-12b-ud-iq4_xs-coder".replace("_", "-") or c.id.startswith("custom-owner-model-12b")
    assert (c.params_b, c.quantization, c.hf_subdir, c.opt_in, c.family) == (12.0, "UD-IQ4_XS", "UD-IQ4_XS", True, "custom")
    assert c.est_vram_gb == round(7 * 1.05 + 1.5, 1) and c.min_tier == 1 and c.system_prompt
    assert c.part_filenames() == ["Model-12B-UD-IQ4_XS-00001-of-00002.gguf", "Model-12B-UD-IQ4_XS-00002-of-00002.gguf"]
    assert c.hf_file_url(c.filename) == "https://huggingface.co/owner/Model-12B-GGUF/resolve/main/UD-IQ4_XS/Model-12B-UD-IQ4_XS-00001-of-00002.gguf"
    for bad_roles in ([], ["vision"], ["coder", "router"]):
        with pytest.raises(ValueError):
            custom.build_custom_specs("owner/x", "a.gguf", GB, bad_roles, reg)
    with pytest.raises(ValueError):
        custom.build_custom_specs("owner/x", "../a.gguf", GB, ["coder"], reg)

    path = tmp_path / "custom_models.yaml"
    custom.save_custom_specs(specs, path)
    fresh = ModelRegistry.load_default()
    assert custom.merge_custom_into(fresh, path) == 2 and custom.merge_custom_into(fresh, path) == 0
    assert fresh.get(c.id).hf_repo == "owner/Model-12B-GGUF"

    # opt-in: never the recommendation; used once downloaded when it is the largest that fits
    prof = HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=64.0, ram_available_gb=48.0,
                                     gpus=[GPUInfo(name="RTX 3060", vendor="nvidia", vram_total_gb=12.0, vram_free_gb=11.5)])
    assert fresh.select_best_model(SpecialistRole.CODER, prof).family != "custom"
    fresh.availability = lambda m: m.family == "custom" or m.params_b <= 9
    assert fresh.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id == c.id
    assert fresh.remove_model(c.id) and not fresh.remove_model(c.id)


def test_params_guess_from_name_or_size() -> None:
    assert custom.guess_params_b("Qwen3.5-9B-Q4_K_M", 5 * GB) == 9.0
    assert custom.guess_params_b("gemma-4-26B-A4B-it-UD-Q4_K_M", 16 * GB) == 26.0
    assert custom.guess_params_b("mystery-model-q4", int(6.2 * GB)) == 10.0


def test_a_broken_custom_file_never_breaks_the_catalog(tmp_path: Path) -> None:
    path = tmp_path / "custom_models.yaml"
    path.write_text("models:\n  - id: x\n    this is not: [valid", encoding="utf-8")
    assert custom.load_custom_specs(path) == []
    path.write_text("models:\n  - {id: a, name: a, role: coder, family: other, hf_repo: a/b, filename: a.gguf, params_b: 1, est_ram_gb: 1, est_vram_gb: 1, min_tier: 0}\n  - {id: b}\n", encoding="utf-8")
    assert custom.load_custom_specs(path) == []  # not family 'custom' / invalid: ignored


def test_api_inspect_add_list_remove(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from localmesh import api as api_mod

    monkeypatch.setattr(custom.httpx, "get", lambda url, **kw: _Resp(200, TREE))
    client = TestClient(api_mod.create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    assert client.get("/api/models/custom").json()["models"] == []
    data = client.post("/api/models/custom/inspect", json={"source": "owner/Model-12B-GGUF"}).json()
    assert data["repo"] == "owner/Model-12B-GGUF" and len(data["files"]) == 3
    # the suggestion depends on this machine's memory: Q4_K_M when it fits, else the largest that fits, else the smallest
    fitting = [f for f in data["files"] if f["fits"]]
    q4 = next((f for f in fitting if "q4_k_m" in f["path"].lower()), None)
    expected = q4 or (fitting[-1] if fitting else None)
    assert [f["path"] for f in data["files"] if f["selected"]] == ([expected["path"]] if expected else [])
    linked = client.post("/api/models/custom/inspect", json={"source": "https://huggingface.co/owner/Model-12B-GGUF/blob/main/Model-12B-Q8_0.gguf"}).json()
    assert [f["path"] for f in linked["files"] if f["selected"]] == ["Model-12B-Q8_0.gguf"]  # a file link picks that file
    assert client.post("/api/models/custom/inspect", json={"source": "https://evil.example/a/b"}).status_code == 400

    r = client.post("/api/models/custom", json={"source": "owner/Model-12B-GGUF", "path": "Model-12B-Q4_K_M.gguf", "roles": ["coder", "writer"]})
    assert r.status_code == 200 and len(r.json()["added"]) == 2
    models = client.get("/api/models/custom").json()["models"]
    assert sorted(m["role"] for m in models) == ["coder", "writer"] and models[0]["params_b"] == 12.0
    again = client.post("/api/models/custom", json={"source": "owner/Model-12B-GGUF", "path": "Model-12B-Q4_K_M.gguf", "roles": ["coder"]})
    assert again.json()["added"] == []
    assert client.post("/api/models/custom", json={"source": "owner/Model-12B-GGUF", "path": "mmproj-Model-12B-f16.gguf", "roles": ["coder"]}).status_code == 400
    assert client.post("/api/models/custom", json={"source": "owner/Model-12B-GGUF", "path": "Model-12B-Q4_K_M.gguf", "roles": ["vision"]}).status_code == 400

    mid = models[0]["model_id"]
    assert len(client.delete(f"/api/models/custom/{mid}").json()["models"]) == 1
    assert client.delete(f"/api/models/custom/{mid}").status_code == 404
    assert client.delete("/api/models/custom/qwen3.5-9b-coder").status_code == 400  # bundled models are not removable
