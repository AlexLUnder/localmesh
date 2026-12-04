"""Tests for zero-copy local GGUF discovery & hardlink import (Ollama + LM Studio)."""

from __future__ import annotations

import json
from pathlib import Path

from localmesh.registry.catalog import ModelRegistry
from localmesh.runtime.local_import import discover_and_link_local_models, resolve_model_file


def _fake_ollama_model(ollama_dir: Path, name: str, tag: str, digest_hex: str) -> None:
    blobs = ollama_dir / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    (blobs / f"sha256-{digest_hex}").write_bytes(b"GGUF" + b"\x00" * 64)
    manifest = ollama_dir / "manifests" / "registry.ollama.ai" / Path(name) / tag
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest_hex}", "size": 68}]}
        ),
        encoding="utf-8",
    )


def test_ollama_library_quant_with_a_different_hash_is_not_linked(tmp_path: Path) -> None:
    """Ollama's own qwen3.8:27b is a different (worse-reasoning) file than the pinned Unsloth upload."""
    models_dir, ollama_dir = tmp_path / "m", tmp_path / "o"
    _fake_ollama_model(ollama_dir, "library/qwen3.8", "27b", "ab" * 32)
    report = discover_and_link_local_models(ModelRegistry.load_default(), models_dir=models_dir, ollama_dir=ollama_dir)
    assert "Qwen3.8-27B-UD-Q4_K_M.gguf" not in {x["filename"] for x in report["linked"]}


def test_split_gguf_is_linked_with_all_parts(tmp_path: Path) -> None:
    models_dir, src = tmp_path / "m", tmp_path / "manual"
    src.mkdir()
    for i in (1, 2):
        (src / f"Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf").write_bytes(b"GGUF" + bytes([i]) * 64)
    registry = ModelRegistry.load_default()
    report = discover_and_link_local_models(registry, models_dir=models_dir, ollama_dir=tmp_path / "none", extra_dirs=[src])
    assert "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" in {x["filename"] for x in report["linked"]}
    from localmesh.runtime.local_import import model_files_present

    assert model_files_present(models_dir, registry.get("qwen4-35b-a3b-coder"))
    # with only part 1 the model does not count as downloaded
    (models_dir / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf").unlink()
    assert not model_files_present(models_dir, registry.get("qwen4-35b-a3b-coder"))


def test_discover_and_link_ollama_and_custom_gguf_zero_copy(tmp_path: Path) -> None:
    models_dir = tmp_path / "localmesh_models"
    ollama_dir = tmp_path / "ollama_models"
    lmstudio_dir = tmp_path / "lmstudio_models"

    # 1. Fake Ollama blob of the pinned (tested) Qwen3.8 27B upload, pulled under any tag name
    registry = ModelRegistry.load_default()
    pinned = registry.get("qwen3.8-27b-coder").sha256
    assert pinned
    _fake_ollama_model(ollama_dir, "hf.co/unsloth/qwen3.8-27b-gguf", "UD-Q4_K_M", pinned)

    # 2. Fake LM Studio GGUF file for gemma-4-E4B
    lmstudio_dir.mkdir(parents=True)
    lm_file = lmstudio_dir / "gemma-4-E4B-it-Q4_K_M.gguf"
    lm_file.write_bytes(b"GGUF" + b"\x01" * 64)

    report = discover_and_link_local_models(
        registry,
        models_dir=models_dir,
        ollama_dir=ollama_dir,
        extra_dirs=[lmstudio_dir],
    )

    linked_files = {item["filename"]: item for item in report["linked"]}
    assert "Qwen3.8-27B-UD-Q4_K_M.gguf" in linked_files
    assert linked_files["Qwen3.8-27B-UD-Q4_K_M.gguf"]["source"] == "ollama"
    assert "gemma-4-E4B-it-Q4_K_M.gguf" in linked_files
    assert resolve_model_file(models_dir, "Qwen3.8-27B-UD-Q4_K_M.gguf").exists()
    assert resolve_model_file(models_dir, "gemma-4-E4B-it-Q4_K_M.gguf").exists()
    # the blob name is its hash: the version is recorded without hashing 17 GB
    from localmesh.runtime.local_import import model_version_status

    assert model_version_status(models_dir, registry.get("qwen3.8-27b-coder")) == "ok"

    # Second run should report 0 new links (already present)
    report2 = discover_and_link_local_models(
        registry,
        models_dir=models_dir,
        ollama_dir=ollama_dir,
        extra_dirs=[lmstudio_dir],
    )
    assert report2["linked_count"] == 0
    assert report2["already_present_count"] >= 2


def test_ollama_manifests_v2_layout_is_scanned(tmp_path: Path) -> None:
    """Ollama 0.40.21+ keeps manifests in manifests-v2/ollama.com/...; the pinned blob must still be found."""
    registry = ModelRegistry.load_default()
    pinned = registry.get("qwen3.8-27b-coder").sha256
    ollama_dir = tmp_path / "o"
    (ollama_dir / "blobs").mkdir(parents=True)
    (ollama_dir / "blobs" / f"sha256-{pinned}").write_bytes(b"GGUF" + b"\x00" * 64)
    mf = ollama_dir / "manifests-v2" / "ollama.com" / "library" / "qwen3.8-unsloth" / "27b-ud-q4"
    mf.parent.mkdir(parents=True)
    mf.write_text(
        json.dumps({"schemaVersion": 2, "layers": [
            {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{pinned}", "size": 68},
            {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:" + "cd" * 32, "size": 1},
        ]}),
        encoding="utf-8",
    )
    report = discover_and_link_local_models(registry, models_dir=tmp_path / "m", ollama_dir=ollama_dir)
    assert "Qwen3.8-27B-UD-Q4_K_M.gguf" in {x["filename"] for x in report["linked"]}
