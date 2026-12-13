"""Knowledge-base source identity (issue #132): same-name folders stay apart, rescans drop what is gone."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3

import pytest

from localmesh.storage.knowledge import KnowledgeBase


def _fake_embed(texts: list[str], query: bool = False) -> list[list[float]]:
    return [[1.0, float(len(t) % 7)] for t in texts]


def _two_docs(tmp_path: Path) -> tuple[Path, Path]:
    a = tmp_path / "alpha" / "docs"
    b = tmp_path / "beta" / "docs"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    (a / "file.txt").write_text("alpha notes mention zanzibarite", encoding="utf-8")
    (b / "file.txt").write_text("beta notes mention quokkalite", encoding="utf-8")
    return a, b


def _kw(kb: KnowledgeBase, word: str) -> list[str]:
    """Keyword-only view of the same database (the fake embedder finds a 'meaning' match for anything)."""
    return [h.source_id for h in KnowledgeBase(kb.db_path).search(word, top_k=10)]


def test_same_name_roots_are_two_sources_and_rescan_drops_deleted_file(tmp_path: Path) -> None:
    a, b = _two_docs(tmp_path)
    kb = KnowledgeBase(tmp_path / "kb.db", embed=_fake_embed)
    kb.index_folder(a)
    kb.index_folder(b)
    st = kb.status()
    assert st["files"] == 2 and st["vectors"] == 2
    assert {s["source"] for s in st["sources"]} == {"docs/file.txt"}  # same display name, two identities
    assert len({s["source_id"] for s in st["sources"]}) == 2
    plain = KnowledgeBase(kb.db_path)
    hit_a, hit_b = plain.search("zanzibarite")[0], plain.search("quokkalite")[0]
    assert hit_a.source == hit_b.source == "docs/file.txt" and hit_a.source_id != hit_b.source_id

    (b / "file.txt").unlink()
    res = kb.index_folder(b)
    assert res["complete"] and not res["partial"] and res["files_removed"] == 1
    assert res["removed"] == ["docs/file.txt"]
    assert _kw(kb, "quokkalite") == []
    assert _kw(kb, "zanzibarite")  # the other docs folder is untouched
    st = kb.status()
    assert st["files"] == 1 and st["vectors"] == 1  # the vector of the removed file is gone too


def test_emptied_file_loses_its_chunks_and_vectors(tmp_path: Path) -> None:
    a, _ = _two_docs(tmp_path)
    (a / "other.md").write_text("keep this wombatite", encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.db", embed=_fake_embed)
    kb.index_folder(a)
    assert kb.status()["vectors"] == 2
    (a / "file.txt").write_text("   \n", encoding="utf-8")
    res = kb.index_folder(a)
    assert res["files_emptied"] == 1 and res["files_indexed"] == 1
    assert _kw(kb, "zanzibarite") == []
    assert _kw(kb, "wombatite")
    st = kb.status()
    assert st["files"] == 1 and st["vectors"] == 1


def test_rename_drops_old_name_and_finds_new(tmp_path: Path) -> None:
    a, _ = _two_docs(tmp_path)
    kb = KnowledgeBase(tmp_path / "kb.db")
    kb.index_folder(a)
    (a / "file.txt").rename(a / "renamed.txt")
    kb.index_folder(a)
    hits = kb.search("zanzibarite")
    assert [h.source for h in hits] == ["docs/renamed.txt"]
    assert [s["source"] for s in kb.status()["sources"]] == ["docs/renamed.txt"]


def test_missing_root_on_rescan_deletes_nothing(tmp_path: Path) -> None:
    a, _ = _two_docs(tmp_path)
    kb = KnowledgeBase(tmp_path / "kb.db")
    kb.index_folder(a)
    moved = tmp_path / "unplugged"
    a.rename(moved)  # the drive / share is not there any more
    with pytest.raises(FileNotFoundError):
        kb.index_folder(a)
    assert kb.search("zanzibarite") and kb.status()["files"] == 1


def test_truncated_scan_deletes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "many"
    root.mkdir()
    for i in range(3):
        (root / f"f{i}.txt").write_text(f"word{i} unique{i}x", encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.db")
    kb.index_folder(root)
    (root / "f2.txt").unlink()
    res = kb.index_folder(root, max_files=1)  # limit hit: the scan saw only part of the folder
    assert res["truncated"] == 1 and res["partial"] and res["files_removed"] == 0
    assert kb.status()["files"] == 3
    assert kb.search("unique2x")  # stays until a complete scan confirms it is gone
    res = kb.index_folder(root)
    assert res["complete"] and res["files_removed"] == 1 and kb.search("unique2x") == []


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions as non-root")
def test_unreadable_subfolder_makes_scan_partial(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    sub = root / "private"
    sub.mkdir(parents=True)
    (root / "top.txt").write_text("top level kiwiite", encoding="utf-8")
    (sub / "secret.txt").write_text("hidden pangolinite", encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.db")
    kb.index_folder(root)
    sub.chmod(0)
    try:
        res = kb.index_folder(root)
    finally:
        sub.chmod(0o755)
    assert res["partial"] and res["unreadable_dirs"] and res["files_removed"] == 0
    assert kb.search("pangolinite")


def test_single_file_indexing_keeps_working(tmp_path: Path) -> None:
    f = tmp_path / "upload.md"
    f.write_text("uploaded capybarite manual", encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.db")
    assert kb.index_file(f, display_name="upload.md") == 1
    hit = kb.search("capybarite")[0]
    assert hit.source == "upload.md" and hit.source_id == str(f.resolve())
    assert kb.index_file(f, display_name="upload.md") == 1  # re-upload replaces, no duplicate
    assert kb.status()["files"] == 1
    assert kb.remove_source(str(f.resolve())) and kb.search("capybarite") == []


def _old_schema_db(path: Path, rows: list[tuple[str, str]]) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE kb_sources (source TEXT PRIMARY KEY, chunk_count INTEGER NOT NULL DEFAULT 0,
                                 updated_at TEXT NOT NULL);
        CREATE VIRTUAL TABLE kb_chunks_fts USING fts5(source UNINDEXED, chunk_index UNINDEXED, content);
        CREATE TABLE kb_vectors (source TEXT NOT NULL, chunk_index INTEGER NOT NULL, vec BLOB NOT NULL,
                                 PRIMARY KEY (source, chunk_index));
        """
    )
    for source, text in rows:
        conn.execute("INSERT INTO kb_sources VALUES (?, 1, '2026-01-01T00:00:00Z')", (source,))
        conn.execute("INSERT INTO kb_chunks_fts VALUES (?, 0, ?)", (source, text))
    conn.commit()
    conn.close()


def test_old_schema_database_opens_and_still_searches(tmp_path: Path) -> None:
    a, b = _two_docs(tmp_path)
    db = tmp_path / "old.db"
    abs_key = str((tmp_path / "loose.txt").resolve())
    # the collapsed row of the bug: "docs/file.txt" held whichever docs folder was scanned last
    _old_schema_db(db, [("docs/file.txt", "beta notes mention quokkalite"), (abs_key, "loose llamaite")])
    kb = KnowledgeBase(db)
    assert kb.search("quokkalite")[0].source == "docs/file.txt"
    assert kb.search("llamaite")[0].source == abs_key
    st = kb.status()
    assert st["files"] == 2 and st["needs_reindex"] == 1
    flags = {s["source"]: s["needs_reindex"] for s in st["sources"]}
    assert flags == {"docs/file.txt": True, abs_key: False}

    # after a complete scan of a "docs" folder its pre-migration rows are re-indexed or gone: dropped (the
    # same-name folder elsewhere gets its text back on its own rescan)
    kb.index_folder(a)
    assert kb.status()["needs_reindex"] == 0 and not _kw(kb, "quokkalite")
    kb.index_folder(b)
    st = kb.status()
    assert st["needs_reindex"] == 0 and st["files"] == 3
    assert [h.source_id for h in kb.search("quokkalite")] != ["docs/file.txt"]
    assert len(kb.search("quokkalite")) == 1

    KnowledgeBase(db)  # opening again is a no-op
    assert KnowledgeBase(db).status()["files"] == 3


def test_old_rows_of_edited_or_deleted_files_go_after_a_complete_scan(tmp_path: Path) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "kept.txt").write_text("fresh text about wombatite", encoding="utf-8")
    (root / "big.txt").write_text("x", encoding="utf-8")
    db = tmp_path / "old.db"
    _old_schema_db(db, [("notes/kept.txt", "stale text about dingoite"), ("notes/gone.txt", "deleted emuite"),
                        ("notes/big.txt", "older index of koalaite")])
    kb = KnowledgeBase(db)
    import localmesh.storage.knowledge as kmod

    real = kmod._MAX_FILE_BYTES
    kmod._MAX_FILE_BYTES = 0  # every file "too big" this time: nothing re-indexed, so nothing old is dropped
    try:
        kb.index_folder(root)
    finally:
        kmod._MAX_FILE_BYTES = real
    assert _kw(kb, "koalaite") and _kw(kb, "dingoite")
    kb.index_folder(root)
    assert _kw(kb, "wombatite") and not _kw(kb, "dingoite")  # the edited file's old text is gone
    assert not _kw(kb, "emuite")  # the deleted file's old row is gone
