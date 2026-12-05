"""Persistent local Folder RAG Knowledge Base: SQLite FTS5 (BM25) keyword search, plus search by meaning
when an embedder is available.

With an embedder (runtime/embedder.py) every chunk also gets a vector; a search then merges the keyword
ranking and the meaning ranking (reciprocal rank fusion), so "come si riavvia il server" finds a passage
that says "restart the service". Without one, search is keyword-only as before. Vectors are float32 blobs
in the same database; the scan is brute force, fine for the few thousand chunks of personal folders."""

from __future__ import annotations

import array
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Callable, Optional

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
    source: str
    chunk_index: int
    content: str
    score: float


def default_kb_path() -> Path:
    base = default_localmesh_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "knowledge.db"


class KnowledgeBase:
    """Zero-VRAM local document store with SQLite FTS5 BM25 retrieval across folders."""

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

    def index_file(self, file_path: Path, *, display_name: Optional[str] = None) -> int:
        """Read, chunk, and index a single text/PDF/Excel file. Returns chunk count."""
        ext = file_path.suffix.lower()
        if ext in _TEXT_EXTS:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        elif ext in _BINARY_EXTS:
            text, _ = parse_binary_document(file_path.name, file_path.read_bytes())
        else:
            return 0

        chunks = self._chunk_text(text)
        if not chunks:
            return 0

        source_key = display_name or str(file_path.resolve())
        now = self._now()
        vectors = self._embed_chunks(chunks)
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks_fts WHERE source = ?", (source_key,))
            conn.execute("DELETE FROM kb_vectors WHERE source = ?", (source_key,))
            if vectors:
                conn.executemany(
                    "INSERT INTO kb_vectors (source, chunk_index, vec) VALUES (?, ?, ?)",
                    [(source_key, idx, array.array("f", v).tobytes()) for idx, v in enumerate(vectors)],
                )
            conn.executemany(
                "INSERT INTO kb_chunks_fts (source, chunk_index, content) VALUES (?, ?, ?)",
                [(source_key, idx, c) for idx, c in enumerate(chunks)],
            )
            conn.execute(
                """
                INSERT INTO kb_sources (source, chunk_count, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET chunk_count = excluded.chunk_count, updated_at = excluded.updated_at
                """,
                (source_key, len(chunks), now),
            )
        return len(chunks)

    def index_folder(self, folder: Path, *, max_files: int = 500) -> dict[str, int]:
        """Recursively index supported documents inside `folder`."""
        import os

        root = folder.expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")
        if root == Path(root.anchor) or root == Path.home().resolve():
            raise ValueError(
                f"Refusing to index '{root}' as a whole: pick a project or documents folder instead."
            )

        files_indexed = 0
        chunks_indexed = 0
        scanned = 0
        truncated = False
        wanted = _TEXT_EXTS | _BINARY_EXTS
        # os.walk with pruning: ignored/hidden directories are never descended into.
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS and not d.startswith("."))
            for name in sorted(filenames):
                scanned += 1
                if files_indexed >= max_files or scanned > _MAX_SCANNED_ENTRIES:
                    truncated = True
                    break
                p = Path(dirpath) / name
                if p.suffix.lower() not in wanted:
                    continue
                try:
                    if p.stat().st_size > 4 * 1024 * 1024:
                        continue
                    # "<folder>/<relative path>": two indexed folders with a README.md no longer overwrite
                    # each other, and no absolute home path ends up in prompts sent to mesh peers.
                    rel = p.relative_to(root).as_posix()
                    n = self.index_file(p, display_name=f"{root.name}/{rel}")
                    if n > 0:
                        files_indexed += 1
                        chunks_indexed += n
                except Exception:
                    continue
            if truncated:
                break

        return {"files_indexed": files_indexed, "chunks_indexed": chunks_indexed, "truncated": int(truncated)}

    def _embed_chunks(self, chunks: list[str]) -> Optional[list[list[float]]]:
        if not self._semantic():
            return None
        try:
            return self.embed(chunks)
        except Exception:
            return None  # keyword search still works; `embed_missing` can fill the vectors in later

    def embed_missing(self, *, limit: int = 5000) -> int:
        """Give a vector to chunks indexed before the embedder was available. Returns how many were added."""
        if not self._semantic():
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
            vecs = self.embed([str(r["content"]) for r in part])
            with self._connect() as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO kb_vectors (source, chunk_index, vec) VALUES (?, ?, ?)",
                    [(str(r["source"]), int(r["chunk_index"]), array.array("f", v).tobytes()) for r, v in zip(part, vecs)],
                )
            done += len(part)
        return done

    def _semantic_ranking(self, query: str, limit: int) -> list[tuple[str, int, float]]:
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
            fused[(h.source, h.chunk_index)] = fused.get((h.source, h.chunk_index), 0.0) + _KEYWORD_WEIGHT / (_RRF_K + rank + 1)
        for rank, (src, idx, _score) in enumerate(meaning):
            fused[(src, idx)] = fused.get((src, idx), 0.0) + 1.0 / (_RRF_K + rank + 1)
        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        known = {(h.source, h.chunk_index): h.content for h in keyword}
        hits: list[KnowledgeHit] = []
        with self._connect() as conn:
            for (src, idx), score in best:
                content = known.get((src, idx))
                if content is None:
                    row = conn.execute(
                        "SELECT content FROM kb_chunks_fts WHERE source = ? AND chunk_index = ?", (src, idx)
                    ).fetchone()
                    if row is None:
                        continue
                    content = str(row["content"])
                hits.append(KnowledgeHit(source=src, chunk_index=idx, content=content, score=round(score * 1000, 3)))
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
        return [
            KnowledgeHit(
                source=str(r["source"]),
                chunk_index=int(r["chunk_index"]),
                content=str(r["content"]),
                score=round(-float(r["rank"]), 4),
            )
            for r in rows
        ]

    def status(self) -> dict:
        with self._connect() as conn:
            totals = conn.execute("SELECT COUNT(*) AS files, COALESCE(SUM(chunk_count), 0) AS chunks FROM kb_sources").fetchone()
            rows = conn.execute(
                "SELECT source, chunk_count, updated_at FROM kb_sources ORDER BY updated_at DESC LIMIT 50"
            ).fetchall()
            vectors = int(conn.execute("SELECT COUNT(*) FROM kb_vectors").fetchone()[0])
        return {
            "files": int(totals["files"]),
            "chunks": int(totals["chunks"]),
            "vectors": vectors,
            "semantic": self._semantic(),
            "sources": [dict(r) for r in rows],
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
