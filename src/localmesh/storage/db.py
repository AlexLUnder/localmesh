"""SQLite persistence for LocalMesh chat sessions, messages, artifacts, and compactions."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from localmesh.runtime.downloader import default_localmesh_dir


_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")


def default_db_path() -> Path:
    base = default_localmesh_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "sessions.db"


class SessionStore:
    """Lightweight stdlib SQLite store so chats and artifacts survive page reloads and restarts."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or default_db_path()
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
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    profile TEXT NOT NULL DEFAULT 'general',
                    compacted_turns INTEGER NOT NULL DEFAULT 0,
                    compacted_summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL DEFAULT '{}',
                    artifacts_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def upsert_session(
        self,
        session_id: str,
        *,
        title: str,
        profile: str = "general",
        compacted_turns: int = 0,
        compacted_summary: str = "",
    ) -> None:
        now = self._now()
        short_title = title.strip()[:64] or "New chat"
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE sessions
                    SET profile = ?, compacted_turns = ?, compacted_summary = ?, updated_at = ?
                    WHERE session_id = ?
                    """,
                    (profile, compacted_turns, compacted_summary, now, session_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, title, profile, compacted_turns, compacted_summary, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, short_title, profile, compacted_turns, compacted_summary, now, now),
                )

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        telemetry: Optional[dict] = None,
        artifacts: Optional[list[dict]] = None,
    ) -> None:
        now = self._now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, telemetry_json, artifacts_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    json.dumps(telemetry or {}, ensure_ascii=False),
                    json.dumps(artifacts or [], ensure_ascii=False),
                    now,
                ),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))

    @staticmethod
    def _last_exchange(conn: sqlite3.Connection, session_id: str) -> tuple[list[int], list[str]]:
        """Ids of the trailing assistant message(s) and the user message before them, and the assistant texts."""
        rows = conn.execute(
            "SELECT id, role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 8", (session_id,)
        ).fetchall()
        ids: list[int] = []
        answers: list[str] = []
        idx = 0
        while idx < len(rows) and rows[idx][1] == "assistant":
            ids.append(rows[idx][0])
            answers.append(rows[idx][2])
            idx += 1
        if idx < len(rows) and rows[idx][1] == "user":
            ids.append(rows[idx][0])
        return ids, answers

    @staticmethod
    def _replaceable_exchange(conn: sqlite3.Connection, session_id: str, prompt: str) -> Optional[list[int]]:
        """The ids of the last exchange when it is the plain chat turn being regenerated: one question with this
        text followed by one answer that is not a media result. None otherwise (the chat changed since the
        person pressed Regenerate: another device's turn, a song's result arrived...)."""
        rows = conn.execute(
            "SELECT id, role, content, telemetry_json FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 2",
            (session_id,),
        ).fetchall()
        if len(rows) != 2 or rows[0][1] != "assistant" or rows[1][1] != "user" or rows[1][2] != prompt:
            return None
        if "media" in json.loads(rows[0][3] or "{}"):
            return None
        return [rows[0][0], rows[1][0]]

    def can_replace_last(self, session_id: str, prompt: str) -> bool:
        with self._connect() as conn:
            return self._replaceable_exchange(conn, session_id, prompt) is not None

    def remove_last_exchange(self, session_id: str) -> int:
        """Delete the trailing assistant message(s) and the user message before them.

        Returns the number of rows removed (0 if the session is empty).
        """
        with self._connect() as conn:
            to_delete, _ = self._last_exchange(conn, session_id)
            if to_delete:
                conn.executemany("DELETE FROM messages WHERE id = ?", [(i,) for i in to_delete])
            return len(to_delete)

    def save_turn(
        self,
        session_id: str,
        user: str,
        assistant: str,
        *,
        title: str,
        profile: str = "general",
        compacted_turns: int = 0,
        compacted_summary: str = "",
        telemetry: Optional[dict] = None,
        artifacts: Optional[list[dict]] = None,
        replace_last: bool = False,
    ) -> bool:
        """Save one exchange in a single transaction: either the whole turn is stored or nothing changes.

        `replace_last` (Regenerate): the previous exchange is replaced by this one in the same transaction, so
        the old answer disappears only once the new one is written; its text is kept in the new answer's
        telemetry (`previous_answers`) so it can be brought back. Only a plain exchange with the same question is
        replaced; if the chat changed meanwhile the turn is appended and nothing is deleted.

        Returns whether an exchange was replaced."""
        now = self._now()
        telemetry = dict(telemetry or {})
        replaced = False
        conn = self._connect()
        try:
            with conn:  # one transaction: committed at the end, rolled back on any error
                ids = self._replaceable_exchange(conn, session_id, user) if replace_last else None
                if ids:
                    old = conn.execute(
                        "SELECT content, telemetry_json FROM messages WHERE id = ?", (ids[0],)
                    ).fetchone()
                    earlier = json.loads(old[1] or "{}").get("previous_answers") or []
                    telemetry["previous_answers"] = (list(earlier) + [old[0]])[-5:]
                    conn.executemany("DELETE FROM messages WHERE id = ?", [(i,) for i in ids])
                    replaced = True
                existing = conn.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE sessions SET profile = ?, compacted_turns = ?, compacted_summary = ?, updated_at = ?"
                        " WHERE session_id = ?",
                        (profile, compacted_turns, compacted_summary, now, session_id),
                    )
                else:
                    conn.execute(
                        "INSERT INTO sessions (session_id, title, profile, compacted_turns, compacted_summary,"
                        " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (session_id, title.strip()[:64] or "New chat", profile, compacted_turns,
                         compacted_summary, now, now),
                    )
                conn.executemany(
                    "INSERT INTO messages (session_id, role, content, telemetry_json, artifacts_json, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (session_id, "user", user, "{}", "[]", now),
                        (session_id, "assistant", assistant, json.dumps(telemetry, ensure_ascii=False),
                         json.dumps(artifacts or [], ensure_ascii=False), now),
                    ],
                )
        finally:
            conn.close()
        return replaced

    def list_sessions(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.title, s.profile, s.compacted_turns, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def session_exists(self, session_id: str) -> bool:
        with self._connect() as conn:
            return conn.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone() is not None

    def existing_sessions(self, session_ids: Iterable[str]) -> set[str]:
        """The ones of these session ids that exist."""
        ids = list(dict.fromkeys(session_ids))
        found: set[str] = set()
        with self._connect() as conn:
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                rows = conn.execute(
                    f"SELECT session_id FROM sessions WHERE session_id IN ({','.join('?' * len(chunk))})", chunk
                ).fetchall()
                found.update(r[0] for r in rows)
        return found

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._connect() as conn:
            s_row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not s_row:
                return None
            m_rows = conn.execute(
                "SELECT role, content, telemetry_json, artifacts_json, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        messages = []
        for m in m_rows:
            messages.append(
                {
                    "role": m["role"],
                    "content": m["content"],
                    "telemetry": json.loads(m["telemetry_json"] or "{}"),
                    "artifacts": json.loads(m["artifacts_json"] or "[]"),
                    "created_at": m["created_at"],
                }
            )
        result = dict(s_row)
        result["messages"] = messages
        return result

    @property
    def uploads_dir(self) -> Path:
        return self.db_path.parent / "uploads"

    @staticmethod
    def _safe_session_key(session_id: str) -> str:
        return _SAFE_ID_RE.sub("_", session_id.strip()) or "default"

    def save_session_file(self, session_id: str, filename: str, raw_content: str) -> Path:
        safe_sid = self._safe_session_key(session_id)
        safe_name = Path(filename).name
        target_dir = self.uploads_dir / safe_sid
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / safe_name
        dest.write_text(raw_content, encoding="utf-8")
        return dest

    def load_session_files(self, session_id: str) -> dict[str, str]:
        safe_sid = self._safe_session_key(session_id)
        target_dir = self.uploads_dir / safe_sid
        if not target_dir.exists() or not target_dir.is_dir():
            return {}
        loaded: dict[str, str] = {}
        for p in sorted(target_dir.iterdir()):
            if p.is_file():
                loaded[p.name] = p.read_text(encoding="utf-8", errors="replace")
        return loaded

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        safe_sid = self._safe_session_key(session_id)
        target_dir = self.uploads_dir / safe_sid
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
