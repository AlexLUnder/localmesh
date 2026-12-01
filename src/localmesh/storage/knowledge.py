"""Persistent local Folder RAG Knowledge Base backed by stdlib SQLite FTS5 (BM25)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Optional

from pydantic import BaseModel

from localmesh.orchestrator.doc_parser import parse_binary_document
from localmesh.runtime.downloader import default_localmesh_dir


_TEXT_EXTS = {
    ".md", ".txt", ".py", ".js", ".ts", ".json", ".yaml", ".yml",
    ".csv", ".sql", ".html", ".css", ".toml", ".ini", ".rst", ".sh", ".ps1",
}
_BINARY_EXTS = {".pdf", ".xlsx"}
_IGNORE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")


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

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or default_kb_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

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
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks_fts WHERE source = ?", (source_key,))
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
        root = folder.resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")

        files_indexed = 0
        chunks_indexed = 0
        for p in sorted(root.rglob("*")):
            if files_indexed >= max_files:
                break
            if any(part in _IGNORE_DIRS or part.startswith(".") for part in p.relative_to(root).parts[:-1]):
                continue
            if not p.is_file():
                continue
            if p.suffix.lower() not in (_TEXT_EXTS | _BINARY_EXTS):
                continue
            try:
                if p.stat().st_size > 4 * 1024 * 1024:
                    continue
                n = self.index_file(p, display_name=str(p.relative_to(root)).replace("\\", "/"))
                if n > 0:
                    files_indexed += 1
                    chunks_indexed += n
            except Exception:
                continue

        return {"files_indexed": files_indexed, "chunks_indexed": chunks_indexed}

    def search(self, query: str, *, top_k: int = 5) -> list[KnowledgeHit]:
        """Search indexed chunks using SQLite FTS5 BM25 ranking."""
        tokens = _TOKEN_RE.findall(query.lower())
        if not tokens:
            return []
        fts_query = " OR ".join(dict.fromkeys(tokens[:12]))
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
            rows = conn.execute(
                "SELECT source, chunk_count, updated_at FROM kb_sources ORDER BY updated_at DESC LIMIT 50"
            ).fetchall()
            total_chunks = sum(int(r["chunk_count"]) for r in rows)
        return {
            "files": len(rows),
            "chunks": total_chunks,
            "sources": [dict(r) for r in rows],
        }

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks_fts")
            conn.execute("DELETE FROM kb_sources")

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
