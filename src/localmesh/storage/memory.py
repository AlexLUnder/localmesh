"""Personal memory (#152, 0.10.0 step 8): short facts the model reads in every chat, or only in one project's chats.

Optional and off by default (new and existing installs alike): when off, nothing is injected and no proposals are
made. Nothing is remembered without the person's consent: the model may *propose* an item, piggybacked on the
answer it is writing anyway (a `[[ricorda: …]]` line, stripped before the answer is saved, so no extra model call
is ever spent on it), and only an explicit accept saves it. Every item can be read, edited and deleted, and so can
all of them at once.

The rows live in sessions.db (the tables are created by SessionStore._migrate, schema version 2): `memory_items`
(the columns of docs/design/0.10.0.md, which the export reads), `memory_proposals` (pending ones keep their text, a
dismissed one keeps only the hash of its text so "No" is never asked again) and `memory_settings` (no row = off).
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

from localmesh.compat import estimate_tokens

#: the longest item (characters); the API refuses longer ones, a proposal longer than this is dropped
MEMORY_TEXT_MAX = 500
#: the most items kept (a short list, not a diary): adding past it is refused
MEMORY_ITEMS_MAX = 200
#: the most item text put in one prompt (characters, about 750 tokens): items past it are left out of that turn,
#: and the turn's Context used says how many
MEMORY_PROMPT_MAX = 3000
#: the most pending proposals kept: an older one is dropped when a new one comes
MEMORY_PROPOSALS_MAX = 20

_ENABLED_KEY = "enabled"
#: what the model appends to propose an item (the Italian and the English word, any case)
#: the proposal line: one line, at the very end of the answer, of bounded length (a marker inside code or prose, or
#: one spanning lines, is never touched; bounded so a hostile answer cannot make the match slow)
_PROPOSAL_RE = re.compile(r"(?:^|\n)[ \t]*\[\[[ \t]*(?:ricorda|remember)[ \t]*:[ \t]*([^\]\n]{0,2000}?)[ \t]*\]\][ \t]*\Z",
                          re.IGNORECASE)
#: an answer cut off in the middle of its proposal line (max tokens): the half line is dropped, never shown
_PROPOSAL_CUT_RE = re.compile(r"\n[ \t]*\[\[[ \t]*(?:ricorda|remember)[ \t]*:[^\n\]]{0,2000}\Z", re.IGNORECASE)
_ZERO_WIDTH_RE = re.compile("[​-‍﻿]")


class MemoryFull(ValueError):
    """MEMORY_ITEMS_MAX items exist already."""


class _Unset:
    def __repr__(self) -> str:
        return "UNSET"


UNSET = _Unset()


def clean_memory_text(text: str) -> str:
    """An item's text as stored: no zero-width characters, whitespace collapsed (the length is checked by the
    caller: an item is never cut silently)."""
    return " ".join(_ZERO_WIDTH_RE.sub("", str(text or "")).split())


def text_key(text: str) -> str:
    """The identity of an item's text for "already remembered" and "already declined": case, spacing and the final
    full stop do not count. A sha256, so a declined proposal is kept without its words."""
    norm = clean_memory_text(text).casefold().rstrip(" .!;")
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_proposal(answer: str) -> tuple[str, Optional[str]]:
    """The answer without any `[[ricorda: …]]` line, and the text of the last one (None if there is none or it is
    empty or too long). Always strip, even when the text is dropped: the marker is never shown or saved."""
    body = (answer or "").rstrip()
    m = _PROPOSAL_RE.search(body)
    if not m:
        cut = _PROPOSAL_CUT_RE.search(body)
        return (body[:cut.start()].rstrip(), None) if cut else (answer, None)
    cleaned = body[:m.start()].rstrip()
    text = clean_memory_text(m.group(1))
    if len(text) < 3 or len(text) > MEMORY_TEXT_MAX:
        return cleaned, None
    return cleaned, text


#: the guidance that lets the model propose an item: only when memory is on, and never in voice mode (the line
#: would be spoken before it is stripped)
PROPOSAL_GUIDANCE = (
    "If the user's last message states a lasting fact or preference about them that would help in future chats, "
    "and it is not already in the personal memory, you may end your answer with one extra line, exactly: "
    "[[ricorda: <the fact in one short sentence, in the user's language>]]. Add it only for such a fact (at most "
    "once, never for passwords or secrets); the user decides whether it is saved."
)


def memory_context(items: list[dict], *, proposals: bool) -> tuple[str, list[dict]]:
    """The prompt block for the personal memory and its `message_context` rows (one per item given, in order, plus
    one `truncated` row saying how many were left out at the cap). ("", []) when there is nothing to say."""
    lines: list[str] = []
    rows: list[dict] = []
    used = 0
    omitted = 0
    for item in items:
        text = str(item.get("text") or "")
        if not text:
            continue
        if used + len(text) > MEMORY_PROMPT_MAX:
            omitted += 1
            continue
        used += len(text)
        lines.append(f"- {text}")
        project_id = item.get("project_id")
        rows.append({
            "kind": "memory",
            "status": "ok",
            "ref": str(item.get("memory_id") or ""),
            "label": str(item.get("project_name") or "") if project_id else "",
            "excerpt": text,
            "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "detail": json.dumps({"scope": "project" if project_id else "all",
                                  **({"project_id": project_id} if project_id else {})}),
            "tokens": estimate_tokens(text) + 1,
        })
    if omitted:
        rows.append({"kind": "memory", "status": "truncated", "detail": json.dumps({"omitted": omitted})})
    parts: list[str] = []
    if lines:
        parts.append("Personal memory (facts the user chose to keep; use them when they are relevant, do not list "
                     "them unprompted):\n" + "\n".join(lines))
    if proposals:
        parts.append(PROPOSAL_GUIDANCE)
    return "\n\n".join(parts), rows


class MemoryStore:
    """The personal memory rows in sessions.db (created by SessionStore._migrate: open a SessionStore first)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ---- the switch (off unless turned on) -----------------------------------------------------------------
    def enabled(self) -> bool:
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT value FROM memory_settings WHERE key = ?", (_ENABLED_KEY,)).fetchone()
        except sqlite3.OperationalError:
            return False  # no table (an older database not migrated yet): off
        return bool(row) and row[0] == "1"

    def set_enabled(self, on: bool) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO memory_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET"
                         " value = excluded.value", (_ENABLED_KEY, "1" if on else "0"))

    # ---- items ---------------------------------------------------------------------------------------------
    _ITEM_SELECT = (
        "SELECT m.memory_id, m.text, m.project_id, m.origin, m.created_at, m.updated_at,"
        " p.name AS project_name, s.title AS origin_title"
        " FROM memory_items m LEFT JOIN projects p ON p.project_id = m.project_id"
        " LEFT JOIN sessions s ON s.session_id = m.origin AND m.origin != ''"
    )

    def list_items(self) -> list[dict]:
        """Every item, newest first, with its project's name and the title of the chat it came from (None when
        that chat no longer exists)."""
        with self._connect() as conn:
            rows = conn.execute(self._ITEM_SELECT + " ORDER BY m.created_at DESC, m.memory_id DESC").fetchall()
        return [dict(r) for r in rows]

    def get_item(self, memory_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(self._ITEM_SELECT + " WHERE m.memory_id = ?", (memory_id,)).fetchone()
        return dict(row) if row else None

    def items_for_chat(self, project_id: Optional[str]) -> list[dict]:
        """The items a chat reads: every chat's ones, plus its own project's (never another project's). The
        project's first, then the oldest first (a stable prompt from turn to turn)."""
        with self._connect() as conn:
            if project_id:
                rows = conn.execute(
                    self._ITEM_SELECT + " WHERE m.project_id IS NULL OR m.project_id = ?"
                    " ORDER BY (m.project_id IS NULL), m.created_at, m.memory_id", (project_id,)).fetchall()
            else:
                rows = conn.execute(self._ITEM_SELECT + " WHERE m.project_id IS NULL"
                                    " ORDER BY m.created_at, m.memory_id").fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _project_exists(conn: sqlite3.Connection, project_id: str) -> bool:
        return conn.execute("SELECT 1 FROM projects WHERE project_id = ?", (project_id,)).fetchone() is not None

    def _insert_item(self, conn: sqlite3.Connection, text: str, project_id: Optional[str], origin: str) -> str:
        if conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0] >= MEMORY_ITEMS_MAX:
            raise MemoryFull(f"The memory holds at most {MEMORY_ITEMS_MAX} items: delete one first.")
        now = self._now()
        while True:
            memory_id = "m_" + secrets.token_hex(8)
            if conn.execute("SELECT 1 FROM memory_items WHERE memory_id = ?", (memory_id,)).fetchone() is None:
                break
        conn.execute(
            "INSERT INTO memory_items (memory_id, text, project_id, origin, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?)", (memory_id, text, project_id, origin, now, now))
        return memory_id

    def add_item(self, text: str, *, project_id: Optional[str] = None, origin: str = "") -> dict:
        """A new item ("m_" + 16 hex). The caller cleans and checks the text. LookupError for a project that does
        not exist, MemoryFull past MEMORY_ITEMS_MAX."""
        conn = self._connect()
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")  # the count and the insert see the same rows
                if project_id and not self._project_exists(conn, project_id):
                    raise LookupError(project_id)
                memory_id = self._insert_item(conn, text, project_id, origin)
        finally:
            conn.close()
        item = self.get_item(memory_id)
        assert item is not None
        return item

    def update_item(self, memory_id: str, *, text: Optional[str] = None,
                    project_id: Union[str, None, _Unset] = UNSET) -> Optional[dict]:
        """Change an item's text or scope (only the fields given). None if it does not exist; LookupError for a
        project that does not exist."""
        sets: list[str] = []
        params: list = []
        if text is not None:
            sets.append("text = ?")
            params.append(text)
        if not isinstance(project_id, _Unset):
            sets.append("project_id = ?")
            params.append(project_id or None)
        conn = self._connect()
        try:
            with conn:
                if conn.execute("SELECT 1 FROM memory_items WHERE memory_id = ?", (memory_id,)).fetchone() is None:
                    return None
                if isinstance(project_id, str) and project_id and not self._project_exists(conn, project_id):
                    raise LookupError(project_id)
                if sets:
                    sets.append("updated_at = ?")
                    params.append(self._now())
                    conn.execute(f"UPDATE memory_items SET {', '.join(sets)} WHERE memory_id = ?",
                                 (*params, memory_id))
        finally:
            conn.close()
        return self.get_item(memory_id)

    #: what a past answer's Context used keeps of an item deleted since (its words are gone from the database)
    _FORGOTTEN = "UPDATE message_context SET excerpt = '', content_hash = '', label = '' WHERE kind = 'memory'"

    def delete_item(self, memory_id: str) -> bool:
        """The item, and its words in the Context used rows of past answers (they keep only that an item was used)."""
        with self._connect() as conn:
            gone = conn.execute("DELETE FROM memory_items WHERE memory_id = ?", (memory_id,)).rowcount > 0
            conn.execute(self._FORGOTTEN + " AND ref = ?", (memory_id,))
            return gone

    def delete_all(self) -> int:
        """Everything the memory holds: every item, its words in past answers' Context used rows, every proposal,
        and the hashes of declined ones (a hash of a short fact can be guessed). Returns how many items went."""
        with self._connect() as conn:
            n = conn.execute("DELETE FROM memory_items").rowcount
            conn.execute(self._FORGOTTEN)
            conn.execute("DELETE FROM memory_proposals")
        return int(n)

    # ---- proposals -----------------------------------------------------------------------------------------
    _PROPOSAL_SELECT = (
        "SELECT q.proposal_id, q.text, q.project_id, q.origin, q.created_at, p.name AS project_name,"
        " s.title AS origin_title FROM memory_proposals q LEFT JOIN projects p ON p.project_id = q.project_id"
        " LEFT JOIN sessions s ON s.session_id = q.origin AND q.origin != ''"
    )

    def propose(self, text: str, *, project_id: Optional[str], origin: str) -> Optional[dict]:
        """Keep a proposal the model made, unless the same text is already remembered, waiting or was declined.
        Returns the proposal, or None when it is not asked."""
        text = clean_memory_text(text)
        if not text or len(text) > MEMORY_TEXT_MAX:
            return None
        key = text_key(text)
        conn = self._connect()
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                if conn.execute("SELECT 1 FROM memory_proposals WHERE text_key = ?", (key,)).fetchone():
                    return None
                if any(text_key(r[0]) == key for r in conn.execute("SELECT text FROM memory_items")):
                    return None
                if project_id and not self._project_exists(conn, project_id):
                    project_id = None
                proposal_id = "mp_" + secrets.token_hex(8)
                conn.execute(
                    "INSERT INTO memory_proposals (proposal_id, text_key, text, project_id, origin, status,"
                    " created_at) VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                    (proposal_id, key, text, project_id, origin, self._now()))
                conn.execute(
                    "DELETE FROM memory_proposals WHERE status = 'pending' AND proposal_id NOT IN (SELECT proposal_id"
                    " FROM memory_proposals WHERE status = 'pending' ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                    (MEMORY_PROPOSALS_MAX,))
        finally:
            conn.close()
        with self._connect() as conn:
            row = conn.execute(self._PROPOSAL_SELECT + " WHERE q.proposal_id = ?", (proposal_id,)).fetchone()
        return dict(row) if row else None

    def list_proposals(self) -> list[dict]:
        """The proposals waiting for an answer, newest first."""
        with self._connect() as conn:
            rows = conn.execute(self._PROPOSAL_SELECT + " WHERE q.status = 'pending'"
                                " ORDER BY q.created_at DESC, q.rowid DESC").fetchall()
        return [dict(r) for r in rows]

    def accept_proposal(self, proposal_id: str, *, scope: Optional[str] = None) -> Optional[dict]:
        """Save a pending proposal as an item: in its project (the default for a proposal made in a project chat)
        or for every chat (`scope="all"`). None if there is no such pending proposal. MemoryFull past the cap."""
        conn = self._connect()
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT text, project_id, origin FROM memory_proposals WHERE proposal_id = ?"
                                   " AND status = 'pending'", (proposal_id,)).fetchone()
                if row is None:
                    return None
                project_id = row["project_id"] if scope != "all" else None
                if project_id and not self._project_exists(conn, project_id):
                    project_id = None
                memory_id = self._insert_item(conn, row["text"], project_id, row["origin"])
                conn.execute("DELETE FROM memory_proposals WHERE proposal_id = ?", (proposal_id,))
        finally:
            conn.close()
        return self.get_item(memory_id)

    def dismiss_proposal(self, proposal_id: str) -> bool:
        """"No": the proposal's words are dropped, the hash of its text stays so it is never asked again."""
        with self._connect() as conn:
            return conn.execute(
                "UPDATE memory_proposals SET status = 'dismissed', text = '', origin = '' WHERE proposal_id = ?"
                " AND status = 'pending'", (proposal_id,)).rowcount > 0
