"""SQLite persistence for LocalMesh chat sessions, messages, artifacts, and compactions."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from localmesh.runtime.downloader import default_localmesh_dir


_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")
#: 1: sessions.pinned/archived, FTS5 indexes over messages and titles (backfilled once)
#: 2: projects (#152, 0.10.0): the projects table and sessions.project_id (NULL = no project), message_context;
#:    then (step 4) sessions.variant_of and project_items. Every version-2 step is checked on every open (the no-FTS5
#:    path sets user_version back to 0), so new tables and columns join version 2 without a new number; step 8
#:    adds memory_items, memory_proposals and memory_settings the same way.
_SCHEMA_VERSION = 2
#: the version from which the FTS indexes exist and hold every row (no backfill needed)
_FTS_VERSION = 1
#: the project colours (the five swatches of the New project sheet)
PROJECT_COLORS = ("em", "cy", "am", "vi", "ro")
PROJECT_NAME_MAX = 80
PROJECT_INSTRUCTIONS_MAX = 8000
_SEARCH_TERM_RE = re.compile(r"\w+", re.UNICODE)
#: snippet markers: private-use characters no chat text contains, turned into <mark> after HTML escaping
MARK_OPEN = "\ue000"
MARK_CLOSE = "\ue001"

_FTS_SCHEMA = (
    """CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
        content, content='messages', content_rowid='id', tokenize='unicode61 remove_diacritics 2')""",
    """CREATE TRIGGER IF NOT EXISTS messages_fts_ai AFTER INSERT ON messages BEGIN
        INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
    END""",
    """CREATE TRIGGER IF NOT EXISTS messages_fts_ad AFTER DELETE ON messages BEGIN
        INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
    END""",
    """CREATE TRIGGER IF NOT EXISTS messages_fts_au AFTER UPDATE OF content ON messages BEGIN
        INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
        INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
    END""",
    """CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts USING fts5(
        session_id UNINDEXED, title, tokenize='unicode61 remove_diacritics 2')""",
    """CREATE TRIGGER IF NOT EXISTS sessions_fts_ai AFTER INSERT ON sessions BEGIN
        INSERT INTO sessions_fts(session_id, title) VALUES (new.session_id, new.title);
    END""",
    """CREATE TRIGGER IF NOT EXISTS sessions_fts_ad AFTER DELETE ON sessions BEGIN
        DELETE FROM sessions_fts WHERE session_id = old.session_id;
    END""",
    """CREATE TRIGGER IF NOT EXISTS sessions_fts_au AFTER UPDATE OF title ON sessions BEGIN
        DELETE FROM sessions_fts WHERE session_id = old.session_id;
        INSERT INTO sessions_fts(session_id, title) VALUES (new.session_id, new.title);
    END""",
)
_FTS_TRIGGERS = ("messages_fts_ai", "messages_fts_ad", "messages_fts_au", "sessions_fts_ai", "sessions_fts_ad",
                 "sessions_fts_au")


class _Unset:
    """A keyword left out (a chat's model preference: None is a value, "Auto")."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _Unset()
#: zero-width characters (space, non-joiner, joiner, BOM): a title made only of them is empty
_ZERO_WIDTH_RE = re.compile("[\u200b-\u200d\ufeff]")


def clean_title(title: str) -> str:
    """A chat title as stored: no zero-width characters, whitespace collapsed, at most 64 characters."""
    return " ".join(_ZERO_WIDTH_RE.sub("", title).split())[:64]


def clean_project_name(name: str) -> str:
    """A project name as stored: no zero-width characters, whitespace collapsed (the length is checked by the
    caller: a name is never cut silently)."""
    return " ".join(_ZERO_WIDTH_RE.sub("", name).split())


#: the most a variant copies of its original's attachments (#152): above it the variant is refused (413)
VARIANT_MAX_BYTES = 200 * 1024 * 1024


class VariantTooLarge(ValueError):
    """The attachments a variant would copy are over VARIANT_MAX_BYTES."""

    def __init__(self, total: int, limit: int) -> None:
        super().__init__(f"The chat's attached files are too large to copy ({total // (1024 * 1024)} MB, "
                         f"the limit is {limit // (1024 * 1024)} MB).")
        self.total = total
        self.limit = limit


class ProjectNotFound(LookupError):
    """A project id that does not exist."""


def default_db_path() -> Path:
    base = default_localmesh_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "sessions.db"


#: put a chat being created into a project (#152), only if the project is live: one that was deleted or archived
#: meanwhile gives a chat with no project (never a dead link, never a chat hidden in an archived project)
#: the message id of a filed Canvas item (its ref is "<message id>:<artifact index>")
_CANVAS_MSG = "CAST(substr(ref, 1, instr(ref, ':') - 1) AS INTEGER)"
#: what a project can hold explicitly (project_items.kind)
PROJECT_ITEM_KINDS = ("media", "canvas", "agent")
_SET_LIVE_PROJECT = ("UPDATE sessions SET project_id = ? WHERE session_id = ?"
                     " AND EXISTS (SELECT 1 FROM projects WHERE project_id = ? AND archived = 0)")
#: why an answer did not complete (telemetry `interrupted.reason` of its assistant message): `restart` is written
#: when the run starts and stays if LocalMesh stops (or is killed) before the answer is complete
INTERRUPTED_REASONS = ("restart", "cancelled", "error")


def is_interrupted(telemetry: Optional[dict]) -> bool:
    """Whether an assistant message is the mark of an answer that did not complete (begin_turn)."""
    return isinstance(telemetry, dict) and isinstance(telemetry.get("interrupted"), dict)


def _interrupted_telemetry(run_id: str, reason: str, error: str = "", previous: Optional[list] = None) -> str:
    mark: dict[str, Any] = {"reason": reason if reason in INTERRUPTED_REASONS else "restart"}
    if error:
        mark["error"] = str(error)[:300]
    out: dict[str, Any] = {"interrupted": mark, "run_id": run_id}
    if previous:  # the text an interrupted answer this one retries had written (begin_turn): kept, never lost
        out["previous_answers"] = list(previous)[-5:]
    return json.dumps(out, ensure_ascii=False)


class SessionStore:
    """Lightweight stdlib SQLite store so chats and artifacts survive page reloads and restarts."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.fts_enabled = False
        self.db_path = db_path or default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        #: run ids whose interrupted mark (begin_turn) stands for an answer still being written in this process: a
        #: variant or an export made meanwhile leaves that mark out (a copy would say "stopped" forever)
        self._live_runs: set[str] = set()
        self._live_lock = threading.Lock()
        self._init_schema()

    def live_run_ids(self) -> set[str]:
        """The run ids of the answers being written now (their marks are not interrupted answers yet)."""
        with self._live_lock:
            return set(self._live_runs)

    def _run_over(self, run_id: str) -> None:
        with self._live_lock:
            self._live_runs.discard(run_id)

    def is_live_mark(self, telemetry_json: Optional[str], live: Optional[set[str]] = None) -> bool:
        """Whether a stored assistant message is the mark of an answer still being written in this process."""
        live = self.live_run_ids() if live is None else live
        if not live or not telemetry_json or '"interrupted"' not in telemetry_json:
            return False
        try:
            tm = json.loads(telemetry_json)
        except ValueError:
            return False
        return is_interrupted(tm) and tm.get("run_id") in live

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
        self._migrate()

    def _migrate(self) -> None:
        """Additive migrations, recorded in PRAGMA user_version so each runs once on an old database.

        Runs in one BEGIN IMMEDIATE transaction (the write lock is taken first and the schema read inside it): two
        processes opening an old database at once do not both add the same column, the second waits and finds
        the work done."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                columns = {r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
                for name in ("pinned", "archived"):
                    if name not in columns:
                        try:
                            conn.execute(f"ALTER TABLE sessions ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")
                        except sqlite3.OperationalError as exc:  # added meanwhile by an older, unlocked opener
                            if "duplicate column" not in str(exc).lower():
                                raise
                if "model_pref" not in columns:
                    # the chat's own model (#149): NULL is Auto, otherwise the id of one of the node's chat models
                    try:
                        conn.execute("ALTER TABLE sessions ADD COLUMN model_pref TEXT")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column" not in str(exc).lower():
                            raise
                if "variant_of" not in columns:
                    # version 2 (#152, step 4): the chat this one is a variant of (its session_id), NULL otherwise.
                    # Deleting the original keeps the variant: the link is only read, never followed by a delete.
                    try:
                        conn.execute("ALTER TABLE sessions ADD COLUMN variant_of TEXT")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column" not in str(exc).lower():
                            raise
                if "project_id" not in columns:
                    # version 2 (#152): the chat's project, NULL = no project. Every existing chat stays NULL, no
                    # row is rewritten. Checked on every open, not only below version 2: the no-FTS5 path sets
                    # user_version back to 0, so this step must be safe to run again.
                    try:
                        conn.execute("ALTER TABLE sessions ADD COLUMN project_id TEXT")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column" not in str(exc).lower():
                            raise
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sessions_list ON sessions (archived, pinned, updated_at, session_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions (project_id, archived, pinned, updated_at)"
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, id)")
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS projects (
                        project_id   TEXT PRIMARY KEY,
                        name         TEXT NOT NULL,
                        color        TEXT NOT NULL DEFAULT 'em',
                        instructions TEXT NOT NULL DEFAULT '',
                        pinned       INTEGER NOT NULL DEFAULT 0,
                        archived     INTEGER NOT NULL DEFAULT 0,
                        created_at   TEXT NOT NULL,
                        updated_at   TEXT NOT NULL
                    )"""
                )
                # version 2 (#152/#153): what the model was given for each answer (Context used); its rows are
                # deleted with their message by hand (foreign keys are off in this database)
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS message_context (
                        message_id   INTEGER NOT NULL,
                        ord          INTEGER NOT NULL,
                        kind         TEXT NOT NULL,
                        status       TEXT NOT NULL DEFAULT 'ok',
                        cite_n       INTEGER,
                        ref          TEXT NOT NULL DEFAULT '',
                        label        TEXT NOT NULL DEFAULT '',
                        chunk_index  INTEGER,
                        excerpt      TEXT NOT NULL DEFAULT '',
                        content_hash TEXT,
                        detail       TEXT NOT NULL DEFAULT '',
                        tokens       INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (message_id, ord)
                    )"""
                )
                # version 2 (#153): a project's sources (uploaded files and linked KB folders) and their state;
                # deleted with their project by hand (foreign keys are off)
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS project_sources (
                        source_ref   TEXT PRIMARY KEY,
                        project_id   TEXT NOT NULL,
                        kind         TEXT NOT NULL,
                        kb_key       TEXT NOT NULL,
                        display_name TEXT NOT NULL,
                        sha256       TEXT,
                        bytes        INTEGER,
                        state        TEXT NOT NULL DEFAULT 'pending',
                        state_detail TEXT NOT NULL DEFAULT '',
                        added_at     TEXT NOT NULL
                    )"""
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_psources_project ON project_sources (project_id)")
                # version 2 (#152, step 4): what is filed in a project explicitly. Media and Canvas made in a
                # project chat are derived (library session_id, the messages' artifacts) and get no row here; an
                # item filed from elsewhere ("Add to project"), and agent results, do. `data_json`: what the item
                # needs to be shown after a restart (an agent run's summary, changed files and diff). Rows are
                # deleted by hand with their project, message or library item (foreign keys are off).
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS project_items (
                        item_ref     TEXT PRIMARY KEY,
                        project_id   TEXT NOT NULL,
                        kind         TEXT NOT NULL,
                        ref          TEXT NOT NULL,
                        title        TEXT NOT NULL DEFAULT '',
                        variant_of   TEXT,
                        data_json    TEXT NOT NULL DEFAULT '{}',
                        created_at   TEXT NOT NULL
                    )"""
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_pitems_project ON project_items (project_id, kind)")
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_pitems_unique ON project_items (project_id, kind, ref)"
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_pitems_ref ON project_items (kind, ref)")
                # version 2 (#152, step 8): personal memory (storage/memory.py). Off by default: the switch lives in
                # memory_settings and no row there means off. The model's proposals: a pending one keeps its text,
                # a dismissed one keeps only the hash of its text (so "No" is never asked again).
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS memory_items (
                        memory_id    TEXT PRIMARY KEY,
                        text         TEXT NOT NULL,
                        project_id   TEXT,
                        origin       TEXT NOT NULL DEFAULT '',
                        created_at   TEXT NOT NULL,
                        updated_at   TEXT NOT NULL
                    )"""
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_memory_project ON memory_items (project_id)")
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS memory_proposals (
                        proposal_id  TEXT PRIMARY KEY,
                        text_key     TEXT NOT NULL,
                        text         TEXT NOT NULL DEFAULT '',
                        project_id   TEXT,
                        origin       TEXT NOT NULL DEFAULT '',
                        status       TEXT NOT NULL DEFAULT 'pending',
                        created_at   TEXT NOT NULL
                    )"""
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_memprop_key ON memory_proposals (text_key)")
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS memory_settings (
                        key          TEXT PRIMARY KEY,
                        value        TEXT NOT NULL
                    )"""
                )
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                if self._fts5_available(conn):
                    self._ensure_fts(conn, backfill=version < _FTS_VERSION)
                    self.fts_enabled = True
                    if version < _SCHEMA_VERSION:
                        conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
                else:
                    # a SQLite without FTS5 (search falls back to LIKE): the triggers a newer SQLite left behind
                    # would make every save fail, and the index they kept will be stale: drop them and mark the
                    # database for a rebuild the next time it is opened with FTS5
                    self.fts_enabled = False
                    for trig in _FTS_TRIGGERS:
                        conn.execute(f"DROP TRIGGER IF EXISTS {trig}")
                    conn.execute("PRAGMA user_version = 0")
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    @staticmethod
    def _fts5_available(conn: sqlite3.Connection) -> bool:
        """Whether this SQLite has FTS5. Only "no such module" means no: a locked or full database is an error."""
        try:
            conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.lm_fts5_probe USING fts5(x)")
            conn.execute("DROP TABLE IF EXISTS temp.lm_fts5_probe")
        except sqlite3.OperationalError as exc:
            if "no such module" in str(exc).lower():
                return False
            raise
        return True

    @staticmethod
    def _ensure_fts(conn: sqlite3.Connection, *, backfill: bool) -> None:
        """Full-text indexes over message text and chat titles (messages: external content, the text lives once),
        kept in sync by triggers so every write path (save_turn, Regenerate, delete, rename) follows. Statement by
        statement (executescript would commit the caller's transaction)."""
        for stmt in _FTS_SCHEMA:
            conn.execute(stmt)
        if backfill:  # once, for the rows written before the index existed
            conn.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")
            conn.execute("DELETE FROM sessions_fts")
            conn.execute("INSERT INTO sessions_fts(session_id, title) SELECT session_id, title FROM sessions")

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
        project_id: Optional[str] = None,
    ) -> None:
        """Create or touch a chat. `project_id` (#152): the project a chat this call creates is born in, with the
        rule of save_turn (only for a new chat, only a live project: not deleted, not archived)."""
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
                if project_id:
                    conn.execute(_SET_LIVE_PROJECT, (project_id, session_id, project_id))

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

    @staticmethod
    def _delete_messages(conn: sqlite3.Connection, ids: Iterable[int]) -> None:
        """Delete these messages and their saved context (foreign keys are off: nothing cascades)."""
        rows = [(i,) for i in ids]
        conn.executemany("DELETE FROM message_context WHERE message_id = ?", rows)
        conn.executemany(f"DELETE FROM project_items WHERE kind = 'canvas' AND {_CANVAS_MSG} = ?", rows)
        conn.executemany("DELETE FROM messages WHERE id = ?", rows)

    def can_replace_last(self, session_id: str, prompt: str) -> bool:
        with self._connect() as conn:
            return self._replaceable_exchange(conn, session_id, prompt) is not None

    def last_answer_interrupted(self, session_id: str) -> bool:
        """Whether the chat's last message is the mark of an answer that did not complete (never model context)."""
        with self._connect() as conn:
            row = conn.execute("SELECT role, telemetry_json FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                               (session_id,)).fetchone()
        return bool(row) and row[0] == "assistant" and is_interrupted(json.loads(row[1] or "{}"))

    def remove_last_exchange(self, session_id: str) -> int:
        """Delete the trailing assistant message(s) and the user message before them.

        Returns the number of rows removed (0 if the session is empty).
        """
        with self._connect() as conn:
            to_delete, _ = self._last_exchange(conn, session_id)
            if to_delete:
                self._delete_messages(conn, to_delete)
            return len(to_delete)

    @staticmethod
    def _interrupted_exchange(conn: sqlite3.Connection, session_id: str, prompt: str) -> Optional[list[int]]:
        """The ids of the last exchange when it is this question followed by the mark of an answer that did not
        complete: a new send of the same question (Retry, Resend, Enter) takes its place."""
        rows = conn.execute(
            "SELECT id, role, content, telemetry_json FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 2",
            (session_id,),
        ).fetchall()
        if len(rows) != 2 or rows[0][1] != "assistant" or rows[1][1] != "user" or rows[1][2] != prompt:
            return None
        if not is_interrupted(json.loads(rows[0][3] or "{}")):
            return None
        return [rows[0][0], rows[1][0]]

    def begin_turn(
        self,
        session_id: str,
        user: str,
        *,
        run_id: str,
        title: str,
        profile: str = "general",
        project_id: Optional[str] = None,
        model_pref: Union[Optional[str], _Unset] = UNSET,
    ) -> dict[str, Any]:
        """Keep the question as soon as its run starts (Integrity: zero lost turns): the question and, after it, an
        assistant message marked as interrupted (reason `restart`), in one transaction. The run's end replaces the
        mark: save_turn(pending=...) writes the answer into it, mark_interrupted says why it did not complete. If
        LocalMesh stops first, the chat keeps the question and the mark (Retry sends it again).

        A previous exchange that is this same question with an interrupted mark is replaced (a retry never
        duplicates the question); the text that interrupted answer had written goes into the new answer's
        `previous_answers` (as Regenerate keeps older answers), so nothing the model wrote is lost. A chat this call
        creates gets its title, work mode, project and model choice (`model_pref`, when given) as save_turn would
        give them, so the choice stays even if this first run never completes.

        Returns {"user_id", "answer_id", "run_id", "created"}: what save_turn and mark_interrupted take."""
        now = self._now()
        conn = self._connect()
        try:
            with conn:
                ids = self._interrupted_exchange(conn, session_id, user)
                previous: list = []
                if ids:
                    old = conn.execute("SELECT content, telemetry_json FROM messages WHERE id = ?", (ids[0],)).fetchone()
                    previous = list(json.loads(old[1] or "{}").get("previous_answers") or [])
                    if (old[0] or "").strip():
                        previous.append(old[0])
                    self._delete_messages(conn, ids)
                existing = conn.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if existing:
                    conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))
                else:
                    conn.execute(
                        "INSERT INTO sessions (session_id, title, profile, compacted_turns, compacted_summary,"
                        " created_at, updated_at) VALUES (?, ?, ?, 0, '', ?, ?)",
                        (session_id, title.strip()[:64] or "New chat", profile, now, now),
                    )
                    if project_id:
                        conn.execute(_SET_LIVE_PROJECT, (project_id, session_id, project_id))
                    if not isinstance(model_pref, _Unset):
                        conn.execute("UPDATE sessions SET model_pref = ? WHERE session_id = ?", (model_pref, session_id))
                insert = ("INSERT INTO messages (session_id, role, content, telemetry_json, artifacts_json, created_at)"
                          " VALUES (?, ?, ?, ?, '[]', ?)")
                user_id = conn.execute(insert, (session_id, "user", user, "{}", now)).lastrowid
                answer_id = conn.execute(
                    insert, (session_id, "assistant", "", _interrupted_telemetry(run_id, "restart", previous=previous),
                             now)
                ).lastrowid
                with self._live_lock:
                    self._live_runs.add(run_id)
        finally:
            conn.close()
        return {"user_id": int(user_id or 0), "answer_id": int(answer_id or 0), "run_id": run_id,
                "created": not existing}

    def mark_interrupted(self, pending: dict[str, Any], reason: str, *, partial: str = "", error: str = "") -> bool:
        """Say why the answer begun by begin_turn did not complete (cancelled, error, restart), with the text written
        so far. Only that run's mark is changed: an answer saved meanwhile, or a mark already replaced by a retry,
        is left alone. Returns whether the mark was written."""
        answer_id, run_id = int(pending.get("answer_id") or 0), str(pending.get("run_id") or "")
        self._run_over(run_id)
        with self._connect() as conn:
            row = conn.execute("SELECT telemetry_json FROM messages WHERE id = ? AND role = 'assistant'",
                               (answer_id,)).fetchone()
            tm = json.loads(row[0] or "{}") if row else {}
            if not is_interrupted(tm) or tm.get("run_id") != run_id:
                return False
            conn.execute("UPDATE messages SET content = ?, telemetry_json = ? WHERE id = ?",
                         (partial or "", _interrupted_telemetry(run_id, reason, error, tm.get("previous_answers")),
                          answer_id))
            return True

    def _pending_mark(self, conn: sqlite3.Connection, session_id: str, user: str,
                      pending: Optional[dict[str, Any]]) -> Optional[tuple[int, dict]]:
        """The id (and telemetry) of the interrupted mark begin_turn wrote for this run, when it is still there after
        its question."""
        if not pending:
            return None
        answer_id, user_id = int(pending.get("answer_id") or 0), int(pending.get("user_id") or 0)
        rows = {r[0]: r for r in conn.execute(
            "SELECT id, session_id, role, content, telemetry_json FROM messages WHERE id IN (?, ?)",
            (user_id, answer_id)).fetchall()}
        ans, usr = rows.get(answer_id), rows.get(user_id)
        if ans is None:
            return None
        tm = json.loads(ans[4] or "{}")
        if (ans[1] != session_id or ans[2] != "assistant" or not is_interrupted(tm)
                or tm.get("run_id") != pending.get("run_id")):
            return None
        if usr is None or usr[1] != session_id or usr[2] != "user" or usr[3] != user:
            self._delete_messages(conn, [answer_id])  # its question is gone: the answer is saved as a new turn
            return None
        return answer_id, tm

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
        model_pref: Union[str, None, _Unset] = UNSET,
        project_id: Optional[str] = None,
        context: Optional[list[dict]] = None,
        saved_ids: Optional[dict[str, int]] = None,
        pending: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Save one exchange in a single transaction: either the whole turn is stored or nothing changes.

        `replace_last` (Regenerate): the previous exchange is replaced by this one in the same transaction, so
        the old answer disappears only once the new one is written; its text is kept in the new answer's
        telemetry (`previous_answers`) so it can be brought back. Only a plain exchange with the same question is
        replaced; if the chat changed meanwhile the turn is appended and nothing is deleted.

        `model_pref` (given): stored when this turn creates the chat (a brand-new chat whose model was chosen before
        its first message exists only from here); an existing chat's choice is left alone.

        `project_id`: the project a chat this turn creates is born in (ignored for an existing chat, and for a
        project that no longer exists or is archived). `context`: the `message_context` rows of the answer (what the model was
        given), written in the same transaction; `message_id` and `ord` are filled in here. A context that cannot be
        written fails the whole turn (nothing is stored), as any other part of it would.

        `saved_ids` (given): filled with `user_id` and `answer_id` once the turn is committed.

        `pending` (begin_turn's result): the question is already stored with an interrupted mark after it; the answer
        is written into that mark (same rows, nothing added), so a completed run leaves exactly one question and
        one answer. If the mark is gone (a retry took its place, the chat was deleted) the turn is saved as before.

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
                    old_tm = json.loads(old[1] or "{}")
                    earlier = old_tm.get("previous_answers") or []
                    if not is_interrupted(old_tm):  # an answer that never completed is not one to bring back
                        earlier = list(earlier) + [old[0]]
                    if earlier:
                        telemetry["previous_answers"] = list(earlier)[-5:]
                    self._delete_messages(conn, ids)
                    replaced = True
                mark = None if replace_last else self._pending_mark(conn, session_id, user, pending)
                mark_id = mark[0] if mark else None
                created = bool(mark_id and pending and pending.get("created"))
                if mark and mark[1].get("previous_answers"):  # what an interrupted answer it retries had written
                    telemetry["previous_answers"] = (list(mark[1]["previous_answers"])
                                                     + list(telemetry.get("previous_answers") or []))[-5:]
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
                if (not existing or created) and not isinstance(model_pref, _Unset):
                    # only for the chat this turn creates: later changes go through update_session (PATCH), so a
                    # stale device or a turn still running cannot overwrite a newer choice
                    conn.execute("UPDATE sessions SET model_pref = ? WHERE session_id = ?", (model_pref, session_id))
                if not existing and project_id:
                    conn.execute(_SET_LIVE_PROJECT, (project_id, session_id, project_id))
                insert = ("INSERT INTO messages (session_id, role, content, telemetry_json, artifacts_json, created_at)"
                          " VALUES (?, ?, ?, ?, ?, ?)")
                if mark_id is not None and pending is not None:
                    user_id, answer_id = int(pending["user_id"]), mark_id
                    conn.execute(
                        "UPDATE messages SET content = ?, telemetry_json = ?, artifacts_json = ?, created_at = ?"
                        " WHERE id = ?",
                        (assistant, json.dumps(telemetry, ensure_ascii=False),
                         json.dumps(artifacts or [], ensure_ascii=False), now, mark_id),
                    )
                else:
                    user_id = conn.execute(insert, (session_id, "user", user, "{}", "[]", now)).lastrowid
                    answer_id = conn.execute(
                        insert,
                        (session_id, "assistant", assistant, json.dumps(telemetry, ensure_ascii=False),
                         json.dumps(artifacts or [], ensure_ascii=False), now),
                    ).lastrowid
                if context:
                    conn.executemany(
                        "INSERT INTO message_context (message_id, ord, kind, status, cite_n, ref, label, chunk_index,"
                        " excerpt, content_hash, detail, tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (answer_id, ord_, str(row["kind"]), str(row.get("status") or "ok"), row.get("cite_n"),
                             str(row.get("ref") or ""), str(row.get("label") or ""), row.get("chunk_index"),
                             str(row.get("excerpt") or ""), row.get("content_hash"), str(row.get("detail") or ""),
                             int(row.get("tokens") or 0))
                            for ord_, row in enumerate(context)
                        ],
                    )
        finally:
            conn.close()
            if pending:
                self._run_over(str(pending.get("run_id") or ""))
        if saved_ids is not None:
            saved_ids.update(user_id=int(user_id or 0), answer_id=int(answer_id or 0))
        return replaced

    @staticmethod
    def _cursor(row: dict) -> str:
        return f"{int(row.get('pinned') or 0)}|{row['updated_at']}|{row['session_id']}"

    def list_sessions(
        self,
        limit: int = 20,
        *,
        before: Optional[str] = None,
        archived: bool = False,
        project: Union[str, None, _Unset] = UNSET,
    ) -> list[dict]:
        """One page of chats, pinned first then the most recently updated. `before` is the `next_cursor` of the
        previous page ("pinned|updated_at|session_id"); a bare updated_at is accepted and means older unpinned
        chats. `project`: only that project's chats, None for the chats with no project (left out: every chat)."""
        where = ["s.archived = ?"]
        params: list = [1 if archived else 0]
        if project is None:
            # a link to a project that no longer exists counts as no project (as search already does)
            where.append("(s.project_id IS NULL OR s.project_id NOT IN (SELECT project_id FROM projects))")
        elif not isinstance(project, _Unset):
            where.append("s.project_id = ?")
            params.append(project)
        if before:
            parts = before.split("|", 2)
            if len(parts) == 3:
                try:
                    pinned = int(parts[0])
                except ValueError:
                    pinned = 0
                updated, sid = parts[1], parts[2]
            else:
                pinned, updated, sid = 0, before, ""
            where.append(
                "(s.pinned < ? OR (s.pinned = ? AND (s.updated_at < ? OR (s.updated_at = ? AND s.session_id < ?))))"
            )
            params += [pinned, pinned, updated, updated, sid]
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT s.session_id, s.title, s.profile, s.compacted_turns, s.updated_at, s.pinned, s.archived,
                       s.model_pref, s.project_id, s.variant_of,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) AS message_count
                FROM sessions s
                WHERE {' AND '.join(where)}
                ORDER BY s.pinned DESC, s.updated_at DESC, s.session_id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def list_sessions_page(
        self,
        limit: int = 50,
        *,
        before: Optional[str] = None,
        archived: bool = False,
        project: Union[str, None, _Unset] = UNSET,
    ) -> tuple[list[dict], Optional[str]]:
        """A page and the cursor of the next one (None on the last page)."""
        rows = self.list_sessions(limit + 1, before=before, archived=archived, project=project)
        more = len(rows) > limit
        rows = rows[:limit]
        return rows, (self._cursor(rows[-1]) if more and rows else None)

    def update_session(
        self,
        session_id: str,
        *,
        title: Optional[str] = None,
        pinned: Optional[bool] = None,
        archived: Optional[bool] = None,
        model_pref: Union[str, None, _Unset] = UNSET,
        project_id: Union[str, None, _Unset] = UNSET,
    ) -> Optional[dict]:
        """Rename, pin or archive a chat, set its model (None: Auto) or move it into a project (None: no project);
        only the fields given change. Returns the updated row, None if the chat does not exist; raises
        ProjectNotFound for a project that does not exist (nothing changes). The order of the list does not move:
        updated_at is left alone."""
        sets: list[str] = []
        params: list = []
        if title is not None:
            clean = clean_title(title)
            if clean:
                sets.append("title = ?")
                params.append(clean)
        if pinned is not None:
            sets.append("pinned = ?")
            params.append(1 if pinned else 0)
        if archived is not None:
            sets.append("archived = ?")
            params.append(1 if archived else 0)
        if not isinstance(model_pref, _Unset):
            sets.append("model_pref = ?")
            params.append(model_pref)
        if not isinstance(project_id, _Unset):
            sets.append("project_id = ?")
            params.append(project_id)
        with self._connect() as conn:
            if project_id is not None and not isinstance(project_id, _Unset):
                # check and move in one write transaction (BEGIN IMMEDIATE: sqlite3 would only open it at the
                # UPDATE), so a project deleted meanwhile is never linked to
                conn.execute("BEGIN IMMEDIATE")
                if conn.execute("SELECT 1 FROM projects WHERE project_id = ?", (project_id,)).fetchone() is None:
                    raise ProjectNotFound(project_id)
            if sets:
                conn.execute(f"UPDATE sessions SET {', '.join(sets)} WHERE session_id = ?", (*params, session_id))
            row = conn.execute(
                "SELECT session_id, title, profile, compacted_turns, updated_at, pinned, archived, model_pref,"
                " project_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return dict(row) if row else None

    @staticmethod
    def fts_query(query: str) -> str:
        """User text as a safe FTS5 query: every word quoted (operators, '-', '*', quotes taken literally),
        all words required, the last one matched as a prefix (search as you type)."""
        terms = list(dict.fromkeys(_SEARCH_TERM_RE.findall(query)))[:12]
        if not terms:
            return ""
        quoted = ['"' + t.replace('"', "") + '"' for t in terms]
        quoted[-1] += "*"
        return " ".join(quoted)

    def search_sessions(self, query: str, limit: int = 20) -> list[dict]:
        """Chats whose title or messages contain the query, best match first, one result per chat: the
        snippet (with MARK_OPEN/MARK_CLOSE around the matched words) and the position of the matching message
        in the chat (`message_index`, the order of get_session's messages; None for a title match)."""
        limit = max(1, int(limit))
        if not self.fts_enabled:
            return self._search_like(query, limit)
        match = self.fts_query(query)
        if not match:
            return []
        results: dict[str, dict] = {}
        with self._connect() as conn:
            # the best-ranked message of each chat, chosen in SQL: a chat with hundreds of matches takes one
            # place, not all of them
            best = conn.execute(
                """
                WITH hits AS (
                    SELECT m.id, m.session_id, bm25(messages_fts) AS score
                    FROM messages_fts JOIN messages m ON m.id = messages_fts.rowid
                    WHERE messages_fts MATCH ?
                ), ranked AS (
                    SELECT id, session_id, score,
                           ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY score, id) AS rn
                    FROM hits
                )
                SELECT r.id, r.session_id, s.title, s.updated_at, s.pinned, s.archived, s.project_id
                FROM ranked r JOIN sessions s ON s.session_id = r.session_id
                WHERE r.rn = 1
                ORDER BY r.score, r.id
                LIMIT ?
                """,
                (match, limit),
            ).fetchall()
            snippets: dict[int, str] = {}
            if best:
                ids = [int(r["id"]) for r in best]
                for row in conn.execute(
                    f"""
                    SELECT rowid, snippet(messages_fts, 0, '{MARK_OPEN}', '{MARK_CLOSE}', '…', 16)
                    FROM messages_fts WHERE messages_fts MATCH ? AND rowid IN ({','.join('?' * len(ids))})
                    """,
                    (match, *ids),
                ).fetchall():
                    snippets[int(row[0])] = row[1]
            msg_rows = [{**dict(r), "snippet": snippets.get(int(r["id"]), "")} for r in best]
            title_rows = conn.execute(
                f"""
                SELECT s.session_id, s.title, s.updated_at, s.pinned, s.archived, s.project_id,
                       highlight(sessions_fts, 1, '{MARK_OPEN}', '{MARK_CLOSE}') AS title_marked
                FROM sessions_fts
                JOIN sessions s ON s.session_id = sessions_fts.session_id
                WHERE sessions_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match, limit),
            ).fetchall()
            for r in msg_rows:
                if r["session_id"] in results or len(results) >= limit:
                    continue
                results[r["session_id"]] = {
                    "session_id": r["session_id"],
                    "title": r["title"],
                    "snippet": r["snippet"],
                    "message_id": r["id"],
                    "message_index": None,
                    "updated_at": r["updated_at"],
                    "pinned": r["pinned"],
                    "archived": r["archived"],
                    "project_id": r["project_id"],
                }
            for r in title_rows:
                hit = results.get(r["session_id"])
                if hit is not None:
                    hit["title_marked"] = r["title_marked"]
                elif len(results) < limit:
                    results[r["session_id"]] = {
                        "session_id": r["session_id"],
                        "title": r["title"],
                        "title_marked": r["title_marked"],
                        "snippet": "",
                        "message_id": None,
                        "message_index": None,
                        "updated_at": r["updated_at"],
                        "pinned": r["pinned"],
                        "archived": r["archived"],
                        "project_id": r["project_id"],
                    }
            self._add_project_names(conn, results.values())
            for hit in results.values():
                if hit["message_id"] is not None:
                    hit["message_index"] = conn.execute(
                        "SELECT COUNT(*) FROM messages WHERE session_id = ? AND id < ?",
                        (hit["session_id"], hit["message_id"]),
                    ).fetchone()[0]
        return list(results.values())

    def _search_like(self, query: str, limit: int) -> list[dict]:
        """Without FTS5: a plain substring search over titles and messages, newest chats first."""
        needle = query.strip()
        if not needle:
            return []
        pattern = "%" + needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        out: list[dict] = []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.title, s.updated_at, s.pinned, s.archived, s.project_id,
                       (SELECT m.id FROM messages m WHERE m.session_id = s.session_id
                        AND m.content LIKE ? ESCAPE '\\' ORDER BY m.id LIMIT 1) AS message_id
                FROM sessions s
                WHERE s.title LIKE ? ESCAPE '\\' OR message_id IS NOT NULL
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (pattern, pattern, limit),
            ).fetchall()
            for r in rows:
                hit = dict(r)
                hit["snippet"] = ""
                hit["message_index"] = None
                if r["message_id"] is not None:
                    content, index = conn.execute(
                        "SELECT content, (SELECT COUNT(*) FROM messages WHERE session_id = ? AND id < ?)"
                        " FROM messages WHERE id = ?",
                        (r["session_id"], r["message_id"], r["message_id"]),
                    ).fetchone()
                    found = re.search(re.escape(needle), content, re.IGNORECASE)
                    if found:  # positions in the original text: lower() can change the length (İ -> i̇)
                        pos, end = found.span()
                        start = max(0, pos - 60)
                        hit["snippet"] = (
                            ("…" if start else "") + content[start:pos] + MARK_OPEN + content[pos:end]
                            + MARK_CLOSE + content[end:end + 60]
                        )
                    else:  # matched by SQLite's LIKE but not here: the opening text, no highlight
                        hit["snippet"] = content[:120]
                    hit["message_index"] = index
                out.append(hit)
            self._add_project_names(conn, out)
        return out

    @staticmethod
    def _add_project_names(conn: sqlite3.Connection, hits: Iterable[dict]) -> None:
        """`project_name` on each search hit (None for a chat with no project, or one whose project is gone)."""
        hits = list(hits)
        ids = sorted({h["project_id"] for h in hits if h.get("project_id")})
        names: dict[str, str] = {}
        if ids:
            rows = conn.execute(
                f"SELECT project_id, name FROM projects WHERE project_id IN ({','.join('?' * len(ids))})", ids
            ).fetchall()
            names = {r[0]: r[1] for r in rows}
        for h in hits:
            pid = h.get("project_id")
            h["project_name"] = names.get(pid) if pid else None
            if pid and pid not in names:
                h["project_id"] = None  # a dangling link reads as no project

    # ---- projects (#152) ----

    _PROJECT_COLUMNS = "p.project_id, p.name, p.color, p.instructions, p.pinned, p.archived, p.created_at, p.updated_at"

    def _project_row(self, conn: sqlite3.Connection, project_id: str) -> Optional[dict]:
        row = conn.execute(
            f"""SELECT {self._PROJECT_COLUMNS},
                       (SELECT COUNT(*) FROM sessions s WHERE s.project_id = p.project_id) AS chat_count
                FROM projects p WHERE p.project_id = ?""",
            (project_id,),
        ).fetchone()
        return dict(row) if row else None

    def create_project(self, name: str, *, color: str = "em", instructions: str = "") -> dict:
        """A new project ("p_" + 16 hex). The caller validates the name, colour and instructions."""
        now = self._now()
        with self._connect() as conn:
            while True:
                project_id = "p_" + secrets.token_hex(8)
                if conn.execute("SELECT 1 FROM projects WHERE project_id = ?", (project_id,)).fetchone() is None:
                    break
            conn.execute(
                "INSERT INTO projects (project_id, name, color, instructions, pinned, archived, created_at,"
                " updated_at) VALUES (?, ?, ?, ?, 0, 0, ?, ?)",
                (project_id, name, color, instructions, now, now),
            )
            row = self._project_row(conn, project_id)
        assert row is not None
        return row

    def list_projects(self, *, archived: bool = False, q: str = "") -> list[dict]:
        """Projects, pinned first then the most recently updated; `q` keeps those whose name contains it."""
        where = ["p.archived = ?"]
        params: list = [1 if archived else 0]
        needle = q.strip()
        if needle:
            where.append("p.name LIKE ? ESCAPE '\\'")
            params.append("%" + needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT {self._PROJECT_COLUMNS},
                           (SELECT COUNT(*) FROM sessions s WHERE s.project_id = p.project_id) AS chat_count
                    FROM projects p WHERE {' AND '.join(where)}
                    ORDER BY p.pinned DESC, p.updated_at DESC, p.project_id DESC""",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_project(self, project_id: str) -> Optional[dict]:
        with self._connect() as conn:
            return self._project_row(conn, project_id)

    def update_project(
        self,
        project_id: str,
        *,
        name: Optional[str] = None,
        color: Optional[str] = None,
        instructions: Optional[str] = None,
        pinned: Optional[bool] = None,
        archived: Optional[bool] = None,
    ) -> Optional[dict]:
        """Rename, recolour, pin or archive a project, or change its instructions; only the fields given change.
        None if the project does not exist. A rename or new instructions move updated_at; pin and archive do not
        (the order of the list stays)."""
        sets: list[str] = []
        params: list = []
        for column, value in (("name", name), ("color", color), ("instructions", instructions)):
            if value is not None:
                sets.append(f"{column} = ?")
                params.append(value)
        touched = bool(sets)
        for column, flag in (("pinned", pinned), ("archived", archived)):
            if flag is not None:
                sets.append(f"{column} = ?")
                params.append(1 if flag else 0)
        if touched:
            sets.append("updated_at = ?")
            params.append(self._now())
        with self._connect() as conn:
            if sets:
                conn.execute(f"UPDATE projects SET {', '.join(sets)} WHERE project_id = ?", (*params, project_id))
            return self._project_row(conn, project_id)

    def delete_project(self, project_id: str, *, delete_chats: bool = False) -> Optional[list[str]]:
        """Delete a project. Its chats go back to no project, or are deleted with it when `delete_chats`; one
        transaction either way. Returns the ids of the chats deleted ([] when they are kept), None if the project
        does not exist."""
        deleted: list[str] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")  # the check, the list of chats and the deletes see the same rows
            if conn.execute("SELECT 1 FROM projects WHERE project_id = ?", (project_id,)).fetchone() is None:
                return None
            if delete_chats:
                deleted = [r[0] for r in conn.execute(
                    "SELECT session_id FROM sessions WHERE project_id = ?", (project_id,)).fetchall()]
                conn.execute(
                    "DELETE FROM message_context WHERE message_id IN (SELECT m.id FROM messages m JOIN sessions s"
                    " ON s.session_id = m.session_id WHERE s.project_id = ?)",
                    (project_id,),
                )
                conn.execute(
                    f"DELETE FROM project_items WHERE kind = 'canvas' AND {_CANVAS_MSG} IN (SELECT m.id FROM"
                    " messages m JOIN sessions s ON s.session_id = m.session_id WHERE s.project_id = ?)",
                    (project_id,),
                )
                conn.execute(
                    "DELETE FROM messages WHERE session_id IN (SELECT session_id FROM sessions WHERE project_id = ?)",
                    (project_id,),
                )
                conn.execute("DELETE FROM sessions WHERE project_id = ?", (project_id,))
            else:
                conn.execute("UPDATE sessions SET project_id = NULL WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM project_sources WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM project_items WHERE project_id = ?", (project_id,))
            # its project-scoped memory goes with it (#152), and the proposals made there
            conn.execute("DELETE FROM memory_items WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM memory_proposals WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
        for sid in deleted:
            target_dir = self.uploads_dir / self._safe_session_key(sid)
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
        return deleted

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

    def get_model_pref(self, session_id: str) -> Optional[str]:
        """The chat's model preference: None for Auto (and for a chat that does not exist)."""
        with self._connect() as conn:
            row = conn.execute("SELECT model_pref FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return row[0] if row and row[0] else None

    def session_project(self, session_id: str) -> Optional[str]:
        """The project chat `session_id` is in (a live link only: a dead one counts as no project), or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT s.project_id FROM sessions s JOIN projects p ON p.project_id = s.project_id"
                " WHERE s.session_id = ?", (session_id,)
            ).fetchone()
        return row[0] if row else None

    def project_for_turn(self, session_id: Optional[str], project_id: Optional[str] = None) -> Optional[dict]:
        """The project whose instructions a turn of this chat gets, read now (a Regenerate sees the current
        ones): the chat's own project, or for a chat that does not exist yet the one it is being created in
        (`project_id`, only when that project is live). None for a chat with no project, or a project that no longer
        exists."""
        with self._connect() as conn:
            pid: Optional[str] = project_id
            requested = True  # the chat does not exist yet: it is born in `project_id` only if that one is live
            if session_id:
                row = conn.execute("SELECT project_id FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if row is not None:
                    pid, requested = row[0], False
            if not pid:
                return None
            proj = conn.execute(
                "SELECT project_id, name, instructions FROM projects WHERE project_id = ?"
                + (" AND archived = 0" if requested else ""), (pid,)
            ).fetchone()
        return dict(proj) if proj else None

    def get_message_context(self, message_id: int, session_id: Optional[str] = None) -> Optional[list[dict]]:
        """The saved context rows of one answer, in order. With `session_id`: None when that chat has no such
        message (a context is only read through its own chat)."""
        with self._connect() as conn:
            if session_id is not None and conn.execute(
                "SELECT 1 FROM messages WHERE id = ? AND session_id = ?", (message_id, session_id)
            ).fetchone() is None:
                return None
            rows = conn.execute(
                "SELECT * FROM message_context WHERE message_id = ? ORDER BY ord", (message_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def message_telemetry(self, message_id: int) -> Optional[dict]:
        """The telemetry saved with one message (None when there is no such message)."""
        with self._connect() as conn:
            row = conn.execute("SELECT telemetry_json FROM messages WHERE id = ?", (message_id,)).fetchone()
        if row is None:
            return None
        try:
            data = json.loads(row["telemetry_json"] or "{}")
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _context_summaries(conn: sqlite3.Connection, session_id: str) -> dict[int, dict]:
        """What a chat's history says about each answer's saved context (#153), without the excerpts' text: the
        knowledge-base outcome and its citations, shaped like the chat's `done` event (`context`), and whether the
        answer has any saved context at all (`has_context`, e.g. only the project's instructions)."""
        out: dict[int, dict] = {}
        rows = conn.execute(
            "SELECT c.message_id, c.kind, c.status, c.cite_n, c.ref, c.label, c.chunk_index, c.detail"
            " FROM message_context c JOIN messages m ON m.id = c.message_id WHERE m.session_id = ?"
            " ORDER BY c.message_id, c.ord", (session_id,)).fetchall()
        for r in rows:
            entry = out.setdefault(int(r["message_id"]), {"has_context": True, "context": None})
            if r["kind"] != "kb":
                continue
            if r["cite_n"] is None:
                try:
                    detail = json.loads(r["detail"] or "{}")
                except ValueError:
                    detail = {}
                detail = detail if isinstance(detail, dict) else {}
                kb: dict[str, Any] = {"status": r["status"], "scope": detail.get("scope") or r["label"] or "global",
                                      "excerpts": 0, "citations": []}
                if detail.get("reason"):
                    kb["reason"] = detail["reason"]
                if isinstance(detail.get("searched"), int):
                    kb["searched"] = detail["searched"]
                unreadable = detail.get("unreadable")
                if isinstance(unreadable, list) and unreadable:
                    kb["unreadable"] = [str(u.get("name") or "") if isinstance(u, dict) else str(u) for u in unreadable]
                entry["context"] = kb
            elif entry["context"] is not None:
                entry["context"]["citations"].append({"n": int(r["cite_n"]), "ref": r["ref"], "label": r["label"],
                                                      "chunk_index": r["chunk_index"]})
                entry["context"]["excerpts"] = len(entry["context"]["citations"])
        return out

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._connect() as conn:
            s_row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not s_row:
                return None
            m_rows = conn.execute(
                "SELECT id, role, content, telemetry_json, artifacts_json, created_at FROM messages WHERE session_id = ?"
                " ORDER BY id ASC",
                (session_id,),
            ).fetchall()
            contexts = self._context_summaries(conn, session_id)
            original = None
            if s_row["variant_of"]:
                original = conn.execute(
                    "SELECT title FROM sessions WHERE session_id = ?", (s_row["variant_of"],)
                ).fetchone()

        messages = []
        for m in m_rows:
            messages.append(
                {
                    "id": m["id"],
                    "role": m["role"],
                    "content": m["content"],
                    "telemetry": json.loads(m["telemetry_json"] or "{}"),
                    "artifacts": json.loads(m["artifacts_json"] or "[]"),
                    "created_at": m["created_at"],
                    # #153: the answer's sources (as the done event gave them) and whether Context used has rows
                    **contexts.get(int(m["id"]), {"has_context": False, "context": None}),
                }
            )
        result = dict(s_row)
        result["messages"] = messages
        # the original of a variant: its title, or None when it was deleted (the variant stays, D9)
        result["variant_of_title"] = original[0] if original else None
        return result

    # ---- variants and project items (#152, step 4) ----

    def create_variant(self, session_id: str, *, up_to_message_id: Optional[int] = None,
                       title: Optional[str] = None, max_bytes: Optional[int] = None) -> Optional[dict]:
        """Copy a chat (up to and including `up_to_message_id`, or all of it) into a new chat in the same project,
        with `variant_of` set to the original. Messages keep their text, telemetry and Canvas artifacts; their saved
        context is copied with them; so are the attachments (only those attached up to the cut, when cut).

        All or nothing: the attachments are copied into a temporary folder first, then the rows are written in one
        transaction, then the folder is renamed into place; any failure leaves no rows and no files behind. None if
        the chat does not exist; ValueError when the message is not one of this chat's; VariantTooLarge when the
        attachments are over `max_bytes` (nothing is copied)."""
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone() is None:
                return None
            cut_at: Optional[str] = None
            if up_to_message_id is not None:
                m = conn.execute("SELECT created_at FROM messages WHERE id = ? AND session_id = ?",
                                 (up_to_message_id, session_id)).fetchone()
                if m is None:
                    raise ValueError("That message is not in this chat.")
                cut_at = m[0]
                # names the kept turns mention: a file rewritten later (same name, newer mtime) still belongs
                mentioned = " ".join(r[0] for r in conn.execute(
                    "SELECT content FROM messages WHERE session_id = ? AND id <= ?", (session_id, up_to_message_id)))
        files = self._variant_files(session_id, cut_at, mentioned if cut_at else "")
        total = sum(size for _, size in files)
        if max_bytes is None:
            max_bytes = VARIANT_MAX_BYTES
        if total > max_bytes:
            raise VariantTooLarge(total, max_bytes)
        tmp: Optional[Path] = None
        if files:
            self._sweep_variant_tmp()
            tmp = self.uploads_dir / f".variant-tmp-{secrets.token_hex(8)}"
            try:
                tmp.mkdir(parents=True)
                for f, _ in files:
                    shutil.copy2(f, tmp / f.name)  # copy2: the times stay, so a variant of a variant cuts right
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        try:
            out = self._insert_variant(session_id, up_to_message_id, title)
        except BaseException:
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
            raise
        if out is None:  # the chat went away meanwhile
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
            return None
        if tmp is not None:
            try:
                tmp.replace(self.uploads_dir / self._safe_session_key(out["session_id"]))
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                self.delete_session(out["session_id"])
                raise
        return out

    def _variant_files(self, session_id: str, cut_at: Optional[str], mentioned: str = "") -> list[tuple[Path, int]]:
        """The attachments a variant copies: all of them, or, for a cut chat, those attached up to the cut message
        (its time, to the second; attachments come before the turn that saves the message)."""
        src = self.uploads_dir / self._safe_session_key(session_id)
        if not src.is_dir():
            return []
        limit: Optional[float] = None
        if cut_at:
            try:
                limit = datetime.strptime(cut_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp() + 1
            except ValueError:
                limit = None
        out = []
        for f in sorted(src.iterdir()):
            if not f.is_file():
                continue
            st = f.stat()
            if limit is not None and st.st_mtime >= limit and f.name not in mentioned:
                continue
            out.append((f, st.st_size))
        return out

    def _sweep_variant_tmp(self) -> None:
        """Temporary folders of variants a crash interrupted (older than an hour)."""
        now = datetime.now(timezone.utc).timestamp()
        try:
            for d in self.uploads_dir.glob(".variant-tmp-*"):
                if d.is_dir() and now - d.stat().st_mtime > 3600:
                    shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass

    def _insert_variant(self, session_id: str, up_to_message_id: Optional[int],
                        title: Optional[str]) -> Optional[dict]:
        """The rows of a variant, in one transaction (see create_variant)."""
        now = self._now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            src = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if src is None:
                return None
            q = "SELECT * FROM messages WHERE session_id = ?"
            params: list = [session_id]
            if up_to_message_id is not None:
                if conn.execute("SELECT 1 FROM messages WHERE id = ? AND session_id = ?",
                                (up_to_message_id, session_id)).fetchone() is None:
                    raise ValueError("That message is not in this chat.")
                q += " AND id <= ?"
                params.append(int(up_to_message_id))
            msgs = conn.execute(q + " ORDER BY id", params).fetchall()
            live = self.live_run_ids()  # the mark of an answer still being written is not copied (not stopped)
            msgs = [m for m in msgs if not (m["role"] == "assistant" and self.is_live_mark(m["telemetry_json"], live))]
            while True:
                new_id = "v_" + secrets.token_hex(8)
                if conn.execute("SELECT 1 FROM sessions WHERE session_id = ?", (new_id,)).fetchone() is None:
                    break
            new_title = clean_title(title or "")[:64] or f"{src['title']} (variant)"[:64]
            # the project only if it is still there and live (same rule as _SET_LIVE_PROJECT): a variant made from
            # a chat of an archived project, or with a dangling link, has no project
            pid = src["project_id"]
            if pid and conn.execute("SELECT 1 FROM projects WHERE project_id = ? AND archived = 0",
                                    (pid,)).fetchone() is None:
                pid = None
            conn.execute(
                "INSERT INTO sessions (session_id, title, profile, compacted_turns, compacted_summary, created_at,"
                " updated_at, model_pref, project_id, variant_of) VALUES (?, ?, ?, 0, '', ?, ?, ?, ?, ?)",
                (new_id, new_title, src["profile"], now, now, src["model_pref"], pid, session_id),
            )
            for m in msgs:
                mid = conn.execute(
                    "INSERT INTO messages (session_id, role, content, telemetry_json, artifacts_json, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (new_id, m["role"], m["content"], m["telemetry_json"], m["artifacts_json"], m["created_at"]),
                ).lastrowid
                conn.execute(
                    "INSERT INTO message_context (message_id, ord, kind, status, cite_n, ref, label, chunk_index,"
                    " excerpt, content_hash, detail, tokens) SELECT ?, ord, kind, status, cite_n, ref, label,"
                    " chunk_index, excerpt, content_hash, detail, tokens FROM message_context WHERE message_id = ?",
                    (mid, m["id"]),
                )
            row = conn.execute(
                "SELECT session_id, title, profile, updated_at, pinned, archived, model_pref, project_id, variant_of"
                " FROM sessions WHERE session_id = ?", (new_id,)
            ).fetchone()
        out = dict(row)
        out["message_count"] = len(msgs)
        return out

    def project_session_ids(self, project_id: str) -> list[str]:
        """The chats of a project (archived ones included: their media still belong to it)."""
        with self._connect() as conn:
            return [r[0] for r in conn.execute(
                "SELECT session_id FROM sessions WHERE project_id = ?", (project_id,)).fetchall()]

    def sessions_projects(self, session_ids: Iterable[str]) -> dict[str, str]:
        """session_id -> project_id for those of these chats that are in a live project."""
        ids = list(dict.fromkeys(s for s in session_ids if s))
        out: dict[str, str] = {}
        with self._connect() as conn:
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                rows = conn.execute(
                    "SELECT s.session_id, s.project_id FROM sessions s JOIN projects p ON p.project_id = s.project_id"
                    f" WHERE s.session_id IN ({','.join('?' * len(chunk))})", chunk
                ).fetchall()
                out.update({r[0]: r[1] for r in rows})
        return out

    def project_canvas(self, project_id: str) -> list[dict]:
        """The Canvas work derived from the project's chats: one entry per artifact of their messages, newest
        first (ref "<message id>:<index>"; the content stays in the chat)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT m.id, m.session_id, m.artifacts_json, m.created_at, s.title AS session_title FROM messages m"
                " JOIN sessions s ON s.session_id = m.session_id WHERE s.project_id = ? AND m.artifacts_json != '[]'"
                " ORDER BY m.id DESC", (project_id,)
            ).fetchall()
        return self._canvas_entries(rows)

    @staticmethod
    def _canvas_entries(rows: Iterable[sqlite3.Row]) -> list[dict]:
        out = []
        for r in rows:
            try:
                arts = json.loads(r["artifacts_json"] or "[]")
            except ValueError:
                continue
            for idx, a in enumerate(arts if isinstance(arts, list) else []):
                if not isinstance(a, dict):
                    continue
                out.append({
                    "kind": "canvas", "ref": f"{r['id']}:{idx}", "title": str(a.get("title") or a.get("filename") or ""),
                    "artifact_kind": str(a.get("kind") or ""), "session_id": r["session_id"],
                    "session_title": r["session_title"], "created_at": r["created_at"],
                })
        return out

    def canvas_by_refs(self, refs: Iterable[str]) -> dict[str, dict]:
        """The Canvas entries of these refs ("<message id>:<index>") that still exist."""
        wanted = {r for r in refs if r}
        mids = sorted({int(r.split(":", 1)[0]) for r in wanted if r.split(":", 1)[0].isdigit()})
        if not mids:
            return {}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT m.id, m.session_id, m.artifacts_json, m.created_at, s.title AS session_title FROM messages m"
                f" JOIN sessions s ON s.session_id = m.session_id WHERE m.id IN ({','.join('?' * len(mids))})", mids
            ).fetchall()
        return {e["ref"]: e for e in self._canvas_entries(rows) if e["ref"] in wanted}

    def list_project_items(self, project_id: str, kind: Optional[str] = None) -> list[dict]:
        """The items filed in a project explicitly, newest first (data_json decoded as `data`)."""
        q = "SELECT * FROM project_items WHERE project_id = ?"
        params: list = [project_id]
        if kind:
            q += " AND kind = ?"
            params.append(kind)
        with self._connect() as conn:
            rows = conn.execute(q + " ORDER BY created_at DESC, item_ref DESC", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["data"] = json.loads(d.pop("data_json") or "{}")
            except ValueError:
                d["data"] = {}
            out.append(d)
        return out

    def add_project_item(self, project_id: str, kind: str, ref: str, *, title: str = "",
                         variant_of: Optional[str] = None, data: Optional[dict] = None) -> dict:
        """File an item in a project; filing the same (kind, ref) again updates its title and data and keeps its
        item_ref. ProjectNotFound for a project that does not exist."""
        if kind not in PROJECT_ITEM_KINDS:
            raise ValueError(f"Unknown item kind {kind!r}.")
        now = self._now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM projects WHERE project_id = ?", (project_id,)).fetchone() is None:
                raise ProjectNotFound(project_id)
            row = conn.execute("SELECT item_ref FROM project_items WHERE project_id = ? AND kind = ? AND ref = ?",
                               (project_id, kind, ref)).fetchone()
            payload = json.dumps(data or {}, ensure_ascii=False)
            if row:
                item_ref = row[0]
                conn.execute("UPDATE project_items SET title = ?, data_json = ? WHERE item_ref = ?",
                             (title[:200], payload, item_ref))
            else:
                item_ref = "pi_" + secrets.token_hex(8)
                conn.execute(
                    "INSERT INTO project_items (item_ref, project_id, kind, ref, title, variant_of, data_json,"
                    " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (item_ref, project_id, kind, ref, title[:200], variant_of, payload, now),
                )
            conn.execute("UPDATE projects SET updated_at = ? WHERE project_id = ?", (now, project_id))
        return next(i for i in self.list_project_items(project_id, kind) if i["item_ref"] == item_ref)

    def update_project_item_data(self, kind: str, ref: str, data: dict) -> int:
        """Merge `data` into every filing of (kind, ref) (an agent run applied or discarded after it was filed)."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute("SELECT item_ref, data_json FROM project_items WHERE kind = ? AND ref = ?",
                                (kind, ref)).fetchall()
            for r in rows:
                try:
                    cur = json.loads(r[1] or "{}")
                except ValueError:
                    cur = {}
                cur.update(data)
                conn.execute("UPDATE project_items SET data_json = ? WHERE item_ref = ?",
                             (json.dumps(cur, ensure_ascii=False), r[0]))
        return len(rows)

    def delete_project_item(self, project_id: str, item_ref: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM project_items WHERE project_id = ? AND item_ref = ?", (project_id, item_ref))
            return cur.rowcount > 0

    def delete_items_for_ref(self, kind: str, ref: str) -> int:
        """Unfile (kind, ref) from every project: its library item or run is gone."""
        with self._connect() as conn:
            return conn.execute("DELETE FROM project_items WHERE kind = ? AND ref = ?", (kind, ref)).rowcount

    def unfile_missing(self, kind: str, existing: Iterable[str], *, before: str) -> int:
        """Unfile every (kind, ref) filed before `before` whose ref is not in `existing` (a startup sweep for rows
        left behind by library rotation before it unfiled what it removed). Rows filed from `before` on are kept:
        an item added and filed while the sweep runs is not in `existing` yet."""
        keep = set(existing)
        with self._connect() as conn:
            rows = conn.execute("SELECT item_ref, ref FROM project_items WHERE kind = ? AND created_at < ?",
                                (kind, before)).fetchall()
            gone = [r[0] for r in rows if r[1] not in keep]
            for i in range(0, len(gone), 500):
                chunk = gone[i:i + 500]
                conn.execute(f"DELETE FROM project_items WHERE item_ref IN ({','.join('?' * len(chunk))})", chunk)
        return len(gone)

    def projects_for_refs(self, kind: str, refs: Iterable[str]) -> dict[str, list[str]]:
        """ref -> the live projects it is filed in explicitly."""
        ids = list(dict.fromkeys(r for r in refs if r))
        out: dict[str, list[str]] = {}
        with self._connect() as conn:
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                rows = conn.execute(
                    "SELECT i.ref, i.project_id FROM project_items i JOIN projects p ON p.project_id = i.project_id"
                    f" WHERE i.kind = ? AND i.ref IN ({','.join('?' * len(chunk))}) ORDER BY i.created_at",
                    [kind, *chunk],
                ).fetchall()
                for r in rows:
                    out.setdefault(r[0], []).append(r[1])
        return out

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

    def delete_session_file(self, session_id: str, filename: str) -> bool:
        """Remove one attachment of a chat (the composer's × before sending). Only a plain name inside the
        chat's own uploads folder is removed."""
        safe_name = Path(filename).name
        if not safe_name or safe_name in {".", ".."}:
            return False
        dest = self.uploads_dir / self._safe_session_key(session_id) / safe_name
        if not dest.is_file():
            return False
        dest.unlink()
        return True

    def delete_session(self, session_id: str) -> None:
        """Delete a chat, its messages, their saved context and the Canvas items filed from them. Its variants
        stay (their variant_of points at a chat that no longer exists, and reads as such)."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM message_context WHERE message_id IN (SELECT id FROM messages WHERE session_id = ?)",
                (session_id,),
            )
            conn.execute(
                f"DELETE FROM project_items WHERE kind = 'canvas' AND {_CANVAS_MSG} IN"
                " (SELECT id FROM messages WHERE session_id = ?)",
                (session_id,),
            )
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            # a memory proposal still waiting for an answer quotes this chat: it goes with it (#152). Saved
            # memory items stay (the person kept them); their origin now reads as a deleted chat.
            conn.execute("DELETE FROM memory_proposals WHERE origin = ? AND status = 'pending'", (session_id,))
        safe_sid = self._safe_session_key(session_id)
        target_dir = self.uploads_dir / safe_sid
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
