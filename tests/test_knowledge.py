"""Tests for persistent local Folder RAG KnowledgeBase (SQLite FTS5 BM25)."""

from __future__ import annotations

from pathlib import Path

from localmesh.api import KBIndexRequest, create_app
from localmesh.hardware.profiler import HardwareTier
from localmesh.storage.knowledge import KnowledgeBase


def test_knowledge_base_indexes_folder_and_ranks_bm25(tmp_path: Path) -> None:
    docs = tmp_path / "notes"
    docs.mkdir()
    (docs / "architecture.md").write_text(
        "# LocalMesh Architecture\nLocalMesh uses LRU hot-swapping and Tailscale Mesh routing for consumer GPUs.",
        encoding="utf-8",
    )
    (docs / "recipes.txt").write_text(
        "Pasta carbonara requires guanciale, pecorino romano, eggs, and black pepper.",
        encoding="utf-8",
    )
    # Ignored directory must not be indexed
    ignored = docs / "node_modules"
    ignored.mkdir()
    (ignored / "junk.js").write_text("Tailscale Mesh junk", encoding="utf-8")

    kb = KnowledgeBase(db_path=tmp_path / "kb.db")
    stats = kb.index_folder(docs)
    assert stats["files_indexed"] == 2
    assert stats["chunks_indexed"] >= 2

    hits = kb.search("Tailscale hot-swapping")
    assert len(hits) >= 1
    assert hits[0].source == "notes/architecture.md"

    ctx = kb.format_context("pecorino carbonara").text
    assert "recipes.txt" in ctx
    assert "guanciale" in ctx

    kb.clear()
    assert kb.status()["files"] == 0


def test_knowledge_base_api_routes(tmp_path: Path) -> None:
    docs = tmp_path.parent / f"{tmp_path.name}-folder"  # outside the LocalMesh home (sessions.db lives in tmp_path)
    docs.mkdir()
    (docs / "guide.md").write_text("Zero-cost local inference with GGUF quantization.", encoding="utf-8")

    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    res = routes["/api/kb/index"](KBIndexRequest(path=str(docs)))
    assert res["status"] == "ok"
    assert res["files_indexed"] == 1

    st = routes["/api/kb/status"]()
    assert st["files"] == 1
    assert st["chunks"] >= 1

    routes["/api/kb/clear"]()
    assert routes["/api/kb/status"]()["files"] == 0


def test_knowledge_base_unicode_search_and_folder_isolation(tmp_path: Path) -> None:
    import pytest

    a = tmp_path / "progetto-a"
    b = tmp_path / "progetto-b"
    a.mkdir()
    b.mkdir()
    (a / "README.md").write_text("La città di Bologna ha i portici più lunghi.", encoding="utf-8")
    (b / "README.md").write_text("Manuale della caldaia: pressione e manutenzione.", encoding="utf-8")
    kb = KnowledgeBase(db_path=tmp_path / "kb.db")
    kb.index_folder(a)
    kb.index_folder(b)
    assert kb.status()["files"] == 2  # same file name in two folders: both kept
    hits = kb.search("città portici")
    assert hits and hits[0].source == "progetto-a/README.md"
    assert kb.search('caldaia AND "NEAR( -*')  # FTS operators in user text don't crash
    with pytest.raises(ValueError):
        kb.index_folder(Path(tmp_path.anchor))
