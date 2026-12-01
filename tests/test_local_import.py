"""Tests for zero-copy local GGUF discovery & hardlink import (Ollama + LM Studio)."""

from __future__ import annotations

import json
from pathlib import Path

from localmesh.registry.catalog import ModelRegistry
from localmesh.runtime.local_import import discover_and_link_local_models, resolve_model_file


def test_discover_and_link_ollama_and_custom_gguf_zero_copy(tmp_path: Path) -> None:
    models_dir = tmp_path / "localmesh_models"
    ollama_dir = tmp_path / "ollama_models"
    lmstudio_dir = tmp_path / "lmstudio_models"

    # 1. Fake Ollama manifest + valid GGUF blob for qwen3.8:27b
    blobs = ollama_dir / "blobs"
    blobs.mkdir(parents=True)
    blob_file = blobs / "sha256-deadbeef"
    blob_file.write_bytes(b"GGUF" + b"\x00" * 64)

    manifest = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / "qwen3.8" / "27b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:deadbeef",
                        "size": 68,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 2. Fake LM Studio GGUF file for gemma-4-E4B
    lmstudio_dir.mkdir(parents=True)
    lm_file = lmstudio_dir / "gemma-4-E4B-it-Q4_K_M.gguf"
    lm_file.write_bytes(b"GGUF" + b"\x01" * 64)

    registry = ModelRegistry.load_default()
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

    # Second run should report 0 new links (already present)
    report2 = discover_and_link_local_models(
        registry,
        models_dir=models_dir,
        ollama_dir=ollama_dir,
        extra_dirs=[lmstudio_dir],
    )
    assert report2["linked_count"] == 0
    assert report2["already_present_count"] >= 2
