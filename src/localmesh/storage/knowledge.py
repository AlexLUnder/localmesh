"""Persistent local Folder RAG Knowledge Base: SQLite FTS5 (BM25) keyword search, plus search by meaning
when an embedder is available.

With an embedder (runtime/embedder.py) every chunk also gets a vector; a search then merges the keyword
ranking and the meaning ranking (reciprocal rank fusion), so "come si riavvia il server" finds a passage
that says "restart the service". Without one, search is keyword-only as before. Vectors are float32 blobs
in the same database; the scan is brute force, fine for the few thousand chunks of personal folders."""

from __future__ import annotations

import array
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Optional

from pydantic import BaseModel

from localmesh.orchestrator.doc_parser import parse_binary_document
from localmesh.runtime.downloader import default_localmesh_dir


_TEXT_EXTS = {
    ".md", ".txt", ".py", ".js", ".ts", ".json", ".yaml", ".yml",
    ".csv", ".sql", ".html", ".css", ".toml", ".ini", ".rst", ".sh", ".ps1",
}
_BINARY_EXTS = {".pdf", ".xlsx"}
_IGNORE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
# Unicode-aware (città, perché, Straße, 日本): FTS5's unicode61 tokenizer folds accents on both sides.
_TOKEN_RE = re.compile(r"\w{2,}", re.UNICODE)
_MAX_SCANNED_ENTRIES = 50_000
#: rank-fusion constant (the usual 60) and how many candidates each ranking contributes
_RRF_K = 60
_CANDIDATES = 20
#: the keyword ranking ORs every word of the query, common ones too ("the", "di"): on a tie, meaning wins
_KEYWORD_WEIGHT = 0.7
#: meaning candidates must reach this share of the best similarity: a far-off passage that happens to rank
#: third out of four must not be lifted by a stray keyword match
_MEANING_FLOOR = 0.5

#: texts -> normalised vectors; query=True marks a search query (embedders may phrase it differently)
EmbedFn = Callable[..., list[list[float]]]


class KnowledgeHit(BaseModel):
    #: human name shown in the UI and in citations (e.g. "docs/file.txt"); not unique across folders
    source: str
    chunk_index: int
    content: str
    score: float
    #: the source's stable identity (root identity + relative path); empty for hits built by hand
    source_id: str = ""


def default_kb_path() -> Path:
    base = default_localmesh_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "knowledge.db"


#: schema version stored in PRAGMA user_version. 0/1: sources keyed by display name or absolute path.
#: 2: sources keyed by a stable identity, display name and root kept in their own columns.
_SCHEMA_VERSION = 2
#: how many removed / failed names a folder scan lists in its result (the counts are always complete)
_MAX_LISTED = 50
_MAX_FILE_BYTES = 4 * 1024 * 1024


def root_identity(root: Path) -> str:
    """Stable identity of an indexed folder: a hash of its resolved absolute path. Two folders that are
    both called `docs` get different identities; no home path ends up in a source id."""
    return hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]


def folder_source_id(root_id: str, rel: str) -> str:
    return f"{root_id}:{rel}"


class KnowledgeBase:
    """Zero-VRAM local document store with SQLite FTS5 BM25 retrieval across folders.

    Every source has a stable identity (`source` column, the key of chunks and vectors): for a file found
    by a folder scan it is `<root identity>:<relative path>`, for a file indexed on its own its resolved
    absolute path (or the `source_id` the caller passes). The name shown to people (`display_name`, e.g.
    `docs/file.txt`) is kept apart and never used as a key, so two folders with the same name no longer
    collapse into one source."""

    def __init__(self, db_path: Optional[Path] = None, *, embed: Optional[EmbedFn] = None,
                 embed_ready: Optional[Callable[[], bool]] = None) -> None:
        self.db_path = db_path or default_kb_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embed = embed
        self.embed_ready = embed_ready or (lambda: embed is not None)
        self._init_schema()

    def _semantic(self) -> bool:
        try:
            return self.embed is not None and bool(self.embed_ready())
        except Exception:
            return False

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kb_sources (
                    source TEXT PRIMARY KEY,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS kb_chunks_fts USING fts5(
                    source UNINDEXED,
                    chunk_index UNINDEXED,
                    content
                );
                CREATE TABLE IF NOT EXISTS kb_vectors (
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    PRIMARY KEY (source, chunk_index)
                );
                """
            )
            self._migrate(conn)

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Additive migration to schema 2: new nullable columns on kb_sources, nothing dropped or rewritten.

        Rows written before it keep their key, chunks and vectors, so they stay searchable. A key that is an
        absolute path was a single-file identity and still is. Any other old key was a `<folder>/<path>`
        display name: which folder it came from is ambiguous, so the row is kept, flagged `needs_reindex`,
        and dropped only when a rescan proves it redundant (same name, identical text, see index_folder)."""
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(kb_sources)")}
        for name, decl in (
            ("display_name", "TEXT"),
            ("root_id", "TEXT"),
            ("root_path", "TEXT"),
            ("rel_path", "TEXT"),
            ("needs_reindex", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if name not in cols:
                conn.execute(f"ALTER TABLE kb_sources ADD COLUMN {name} {decl}")
        conn.execute("CREATE INDEX IF NOT EXISTS kb_sources_root ON kb_sources(root_id)")
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version < _SCHEMA_VERSION:
            legacy = conn.execute("SELECT source FROM kb_sources WHERE display_name IS NULL").fetchall()
            for r in legacy:
                key = str(r["source"])
                ambiguous = not Path(key).is_absolute()
                conn.execute(
                    "UPDATE kb_sources SET display_name = ?, needs_reindex = ? WHERE source = ?",
                    (key, 1 if ambiguous else 0, key),
                )
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def _chunk_text(text: str, *, chunk_size: int = 800, overlap: int = 120) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= chunk_size:
            return [cleaned]
        chunks: list[str] = []
        start = 0
        step = max(200, chunk_size - overlap)
        while start < len(cleaned):
            chunk = cleaned[start : start + chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            if start + chunk_size >= len(cleaned):
                break
            start += step
        return chunks

    @staticmethod
    def _read_text(file_path: Path) -> Optional[str]:
        ext = file_path.suffix.lower()
        if ext in _TEXT_EXTS:
            return file_path.read_text(encoding="utf-8", errors="replace")
        if ext in _BINARY_EXTS:
            text, _ = parse_binary_document(file_path.name, file_path.read_bytes())
            return text
        return None

    @staticmethod
    def _delete_source(conn: sqlite3.Connection, key: str) -> None:
        conn.execute("DELETE FROM kb_chunks_fts WHERE source = ?", (key,))
        conn.execute("DELETE FROM kb_vectors WHERE source = ?", (key,))
        conn.execute("DELETE FROM kb_sources WHERE source = ?", (key,))

    def remove_source(self, source_id: str) -> bool:
        """Drop one source with its chunks and vectors. Returns whether it existed."""
        with self._connect() as conn:
            found = conn.execute("SELECT 1 FROM kb_sources WHERE source = ?", (source_id,)).fetchone()
            self._delete_source(conn, source_id)
        return found is not None

    def index_file(self, file_path: Path, *, display_name: Optional[str] = None,
                   source_id: Optional[str] = None, _root: Optional[tuple[str, str, str]] = None) -> int:
        """Read, chunk, and index a single text/PDF/Excel file. Returns chunk count.

        The source is keyed by `source_id`, by default the file's resolved absolute path; `display_name` is
        only what people see. A file that is now empty loses its old chunks and vectors."""
        text = self._read_text(file_path)
        if text is None:
            return 0
        resolved = str(file_path.resolve())
        key = source_id or resolved
        chunks = self._chunk_text(text)
        if not chunks:
            with self._connect() as conn:
                self._delete_source(conn, key)
            return 0

        shown = display_name or resolved
        root_id, root_path, rel_path = _root or (None, None, None)
        now = self._now()
        vectors = self._embed_chunks(chunks)
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks_fts WHERE source = ?", (key,))
            conn.execute("DELETE FROM kb_vectors WHERE source = ?", (key,))
            if vectors:
                conn.executemany(
                    "INSERT INTO kb_vectors (source, chunk_index, vec) VALUES (?, ?, ?)",
                    [(key, idx, array.array("f", v).tobytes()) for idx, v in enumerate(vectors)],
                )
            conn.executemany(
                "INSERT INTO kb_chunks_fts (source, chunk_index, content) VALUES (?, ?, ?)",
                [(key, idx, c) for idx, c in enumerate(chunks)],
            )
            conn.execute(
                """
                INSERT INTO kb_sources (source, chunk_count, updated_at, display_name, root_id, root_path,
                                        rel_path, needs_reindex)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(source) DO UPDATE SET chunk_count = excluded.chunk_count,
                    updated_at = excluded.updated_at, display_name = excluded.display_name,
                    root_id = excluded.root_id, root_path = excluded.root_path, rel_path = excluded.rel_path,
                    needs_reindex = 0
                """,
                (key, len(chunks), now, shown, root_id, root_path, rel_path),
            )
            if display_name and display_name != key:
                self._drop_redundant_legacy(conn, display_name, chunks)
        return len(chunks)

    @classmethod
    def _drop_redundant_legacy(cls, conn: sqlite3.Connection, name: str, chunks: list[str]) -> None:
        """A pre-migration row keyed by this display name whose text is identical to what was just indexed
        under the new identity holds nothing that is not searchable anyway: drop it. Different text (it may
        come from another folder with the same name) is kept."""
        row = conn.execute(
            "SELECT 1 FROM kb_sources WHERE source = ? AND needs_reindex = 1 AND root_id IS NULL", (name,)
        ).fetchone()
        if row is None:
            return
        old = [
            str(r["content"])
            for r in conn.execute(
                "SELECT content FROM kb_chunks_fts WHERE source = ? ORDER BY CAST(chunk_index AS INTEGER)", (name,)
            )
        ]
        if old == chunks:
            cls._delete_source(conn, name)

    def index_folder(self, folder: Path, *, max_files: int = 500) -> dict[str, Any]:
        """Recursively index supported documents inside `folder`, then reconcile.

        Each file gets an outcome (indexed, emptied, skipped, failed). Only when the scan was complete (no
        unreadable directory, no file or entry limit hit) are sources of this folder that are no longer on
        disk dropped, chunks and vectors included. A partial scan deletes nothing and says so."""
        import os

        root = folder.expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")
        if root == Path(root.anchor) or root == Path.home().resolve():
            raise ValueError(
                f"Refusing to index '{root}' as a whole: pick a project or documents folder instead."
            )

        root_id = root_identity(root)
        files_indexed = 0
        chunks_indexed = 0
        files_emptied = 0
        files_skipped = 0
        failed: list[str] = []
        kept_names: set[str] = set()  # skipped or unreadable this time: their older index stays
        walk_errors: list[str] = []
        seen: set[str] = set()
        scanned = 0
        truncated = False
        wanted = _TEXT_EXTS | _BINARY_EXTS

        def on_walk_error(err: OSError) -> None:
            walk_errors.append(str(getattr(err, "filename", "") or err))

        # os.walk with pruning: ignored/hidden directories are never descended into.
        for dirpath, dirnames, filenames in os.walk(root, onerror=on_walk_error):
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS and not d.startswith("."))
            for name in sorted(filenames):
                scanned += 1
                if files_indexed >= max_files or scanned > _MAX_SCANNED_ENTRIES:
                    truncated = True
                    break
                p = Path(dirpath) / name
                if p.suffix.lower() not in wanted:
                    continue
                rel = p.relative_to(root).as_posix()
                key = folder_source_id(root_id, rel)
                # present on disk: whatever happens below, reconciliation must not treat it as removed
                seen.add(key)
                # "<folder>/<relative path>" is only the name people see: no absolute home path ends up
                # in prompts sent to mesh peers, and it is not the key.
                shown = f"{root.name}/{rel}"
                try:
                    if p.stat().st_size > _MAX_FILE_BYTES:
                        files_skipped += 1  # too big to index now; an older index of it is kept
                        kept_names.add(shown)
                        continue
                    n = self.index_file(p, display_name=shown, source_id=key, _root=(root_id, str(root), rel))
                except Exception:
                    failed.append(shown)  # unreadable this time: its previous chunks are kept
                    kept_names.add(shown)
                    continue
                if n > 0:
                    files_indexed += 1
                    chunks_indexed += n
                else:
                    files_emptied += 1
            if truncated:
                break

        complete = not truncated and not walk_errors
        removed: list[str] = []
        if complete:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT source, display_name FROM kb_sources WHERE root_id = ?", (root_id,)
                ).fetchall()
                for r in rows:
                    if str(r["source"]) not in seen:
                        self._delete_source(conn, str(r["source"]))
                        removed.append(str(r["display_name"] or r["source"]))
                # Rows indexed before the migration were keyed "<folder name>/<rel>": after a complete scan
                # of this folder they are either indexed again under the new identity (an edited file would
                # otherwise keep its old text searchable) or gone from disk. Drop them, except the files that
                # could not be read this time. A same-name folder elsewhere gets its rows back on its rescan.
                prefix = f"{root.name}/"
                legacy = conn.execute(
                    "SELECT source FROM kb_sources WHERE root_id IS NULL AND needs_reindex = 1"
                    " AND substr(source, 1, ?) = ?",
                    (len(prefix), prefix),
                ).fetchall()
                for r in legacy:
                    name = str(r["source"])
                    if name not in kept_names:
                        self._delete_source(conn, name)

        return {
            "files_indexed": files_indexed,
            "chunks_indexed": chunks_indexed,
            "truncated": int(truncated),
            "complete": complete,
            "partial": not complete,
            "files_removed": len(removed),
            "files_emptied": files_emptied,
            "files_skipped": files_skipped,
            "files_failed": len(failed),
            "removed": removed[:_MAX_LISTED],
            "failed": failed[:_MAX_LISTED],
            "unreadable_dirs": walk_errors[:_MAX_LISTED],
        }

    def _embed_chunks(self, chunks: list[str]) -> Optional[list[list[float]]]:
        if not self._semantic():
            return None
        embed = self.embed
        if embed is None:
            return None
        try:
            return embed(chunks)
        except Exception:
            return None  # keyword search still works; `embed_missing` can fill the vectors in later

    def embed_missing(self, *, limit: int = 5000) -> int:
        """Give a vector to chunks indexed before the embedder was available. Returns how many were added."""
        embed = self.embed
        if embed is None or not self._semantic():
            return 0
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT f.source, f.chunk_index, f.content FROM kb_chunks_fts f
                   LEFT JOIN kb_vectors v ON v.source = f.source AND v.chunk_index = CAST(f.chunk_index AS INTEGER)
                   WHERE v.source IS NULL LIMIT ?""",
                (limit,),
            ).fetchall()
        done = 0
        for i in range(0, len(rows), 64):
            part = rows[i:i + 64]
            vecs = embed([str(r["content"]) for r in part])
            with self._connect() as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO kb_vectors (source, chunk_index, vec) VALUES (?, ?, ?)",
                    [(str(r["source"]), int(r["chunk_index"]), array.array("f", v).tobytes()) for r, v in zip(part, vecs)],
                )
            done += len(part)
        return done

    def _semantic_ranking(self, query: str, limit: int) -> list[tuple[str, int, float]]:
        if self.embed is None:
            return []
        try:
            qvec = self.embed([query], query=True)[0]
        except Exception:
            return []
        scored: list[tuple[float, str, int]] = []
        with self._connect() as conn:
            for r in conn.execute("SELECT source, chunk_index, vec FROM kb_vectors"):
                v = array.array("f")
                v.frombytes(r["vec"])
                if len(v) != len(qvec):
                    continue
                scored.append((sum(a * b for a, b in zip(qvec, v)), str(r["source"]), int(r["chunk_index"])))
        scored.sort(reverse=True)
        if not scored or scored[0][0] <= 0:
            return []
        floor = scored[0][0] * _MEANING_FLOOR
        return [(src, idx, score) for score, src, idx in scored[:limit] if score >= floor]

    def search(self, query: str, *, top_k: int = 5) -> list[KnowledgeHit]:
        """Keyword (BM25) search, merged with search by meaning when an embedder is available."""
        keyword = self._keyword_search(query, top_k=_CANDIDATES if self._semantic() else top_k)
        if not self._semantic():
            return keyword
        meaning = self._semantic_ranking(query, _CANDIDATES)
        if not meaning:
            return keyword[:top_k]
        fused: dict[tuple[str, int], float] = {}
        for rank, h in enumerate(keyword):
            fused[(h.source_id, h.chunk_index)] = fused.get((h.source_id, h.chunk_index), 0.0) + _KEYWORD_WEIGHT / (_RRF_K + rank + 1)
        for rank, (src, idx, _score) in enumerate(meaning):
            fused[(src, idx)] = fused.get((src, idx), 0.0) + 1.0 / (_RRF_K + rank + 1)
        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        known = {(h.source_id, h.chunk_index): h.content for h in keyword}
        hits: list[KnowledgeHit] = []
        with self._connect() as conn:
            names = self._display_names(conn, [src for (src, _idx), _s in best])
            for (src, idx), score in best:
                content = known.get((src, idx))
                if content is None:
                    row = conn.execute(
                        "SELECT content FROM kb_chunks_fts WHERE source = ? AND chunk_index = ?", (src, idx)
                    ).fetchone()
                    if row is None:
                        continue
                    content = str(row["content"])
                hits.append(KnowledgeHit(source=names.get(src, src), source_id=src, chunk_index=idx,
                                         content=content, score=round(score * 1000, 3)))
        return hits

    def _keyword_search(self, query: str, *, top_k: int = 5) -> list[KnowledgeHit]:
        """Search indexed chunks using SQLite FTS5 BM25 ranking."""
        tokens = _TOKEN_RE.findall(query.lower())
        if not tokens:
            return []
        # Quote every term so FTS5 operators (AND/OR/NEAR, '-', '*') in user text are taken literally.
        fts_query = " OR ".join('"' + t.replace('"', "") + '"' for t in dict.fromkeys(tokens[:12]))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source, chunk_index, content, bm25(kb_chunks_fts) AS rank
                FROM kb_chunks_fts
                WHERE kb_chunks_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, top_k),
            ).fetchall()
            names = self._display_names(conn, [str(r["source"]) for r in rows])
        return [
            KnowledgeHit(
                source=names.get(str(r["source"]), str(r["source"])),
                source_id=str(r["source"]),
                chunk_index=int(r["chunk_index"]),
                content=str(r["content"]),
                score=round(-float(r["rank"]), 4),
            )
            for r in rows
        ]

    @staticmethod
    def _display_names(conn: sqlite3.Connection, keys: list[str]) -> dict[str, str]:
        unique = list(dict.fromkeys(keys))
        if not unique:
            return {}
        marks = ",".join("?" * len(unique))
        return {
            str(r["source"]): str(r["display_name"])
            for r in conn.execute(
                f"SELECT source, display_name FROM kb_sources WHERE source IN ({marks}) AND display_name IS NOT NULL",
                unique,
            )
        }

    def status(self) -> dict:
        with self._connect() as conn:
            totals = conn.execute("SELECT COUNT(*) AS files, COALESCE(SUM(chunk_count), 0) AS chunks FROM kb_sources").fetchone()
            rows = conn.execute(
                """SELECT source, display_name, chunk_count, updated_at, root_id, rel_path, needs_reindex
                   FROM kb_sources ORDER BY updated_at DESC LIMIT 50"""
            ).fetchall()
            vectors = int(conn.execute("SELECT COUNT(*) FROM kb_vectors").fetchone()[0])
            stale = int(conn.execute("SELECT COUNT(*) FROM kb_sources WHERE needs_reindex = 1").fetchone()[0])
        sources = [
            {
                # `source` stays the name people see (as before); `source_id` is the stable identity
                "source": str(r["display_name"] or r["source"]),
                "source_id": str(r["source"]),
                "chunk_count": int(r["chunk_count"]),
                "updated_at": r["updated_at"],
                "root_id": r["root_id"],
                "rel_path": r["rel_path"],
                "needs_reindex": bool(r["needs_reindex"]),
            }
            for r in rows
        ]
        return {
            "files": int(totals["files"]),
            "chunks": int(totals["chunks"]),
            "vectors": vectors,
            "semantic": self._semantic(),
            "needs_reindex": stale,
            "sources": sources,
        }

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks_fts")
            conn.execute("DELETE FROM kb_sources")
            conn.execute("DELETE FROM kb_vectors")

    def format_context(self, query: str, *, top_k: int = 4, max_chars: int = 2400) -> str:
        hits = self.search(query, top_k=top_k)
        if not hits:
            return ""
        parts = ["KNOWLEDGE BASE EXCERPTS (from indexed local folders):"]
        used = len(parts[0])
        for h in hits:
            block = f"[{h.source} #{h.chunk_index}]\n{h.content}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block) + 2
        return "\n\n".join(parts) if len(parts) > 1 else ""
