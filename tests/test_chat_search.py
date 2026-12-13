"""Chat search, paginated list, rename / pin / archive (issues #138, #139): an FTS5 index over every chat's
messages and title kept in sync with every write, keyset pages with pinned chats first, and an additive
migration that opens and backfills an old database."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.storage.db import MARK_CLOSE, MARK_OPEN, SessionStore


def _store(tmp_path: Path) -> SessionStore:
    return SessionStore(tmp_path / "db.sqlite")


def _fill(store: SessionStore, count: int, *, special_at: int | None = None) -> None:
    """`count` chats, chat-000 the oldest; the one at `special_at` talks about a zebra."""
    for i in range(count):
        sid = f"chat-{i:03d}"
        body = "We discussed the striped zebra of the savanna today" if i == special_at else f"plain message {i}"
        store.save_turn(sid, f"question {i}", body, title=f"Chat number {i}")
    with sqlite3.connect(store.db_path) as conn:  # distinct, ordered timestamps (save_turn has 1 s resolution)
        for i in range(count):
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z", f"chat-{i:03d}"),
            )


def test_search_finds_a_word_in_an_old_chat_beyond_the_first_page(tmp_path) -> None:
    store = _store(tmp_path)
    _fill(store, 80, special_at=3)
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path))

    first = client.get("/api/sessions").json()
    assert len(first["sessions"]) == 50
    assert "chat-003" not in {s["session_id"] for s in first["sessions"]}

    res = client.get("/api/sessions/search", params={"q": "zebra"}).json()["results"]
    assert [r["session_id"] for r in res] == ["chat-003"]
    hit = res[0]
    assert f"{MARK_OPEN}zebra{MARK_CLOSE}" in hit["snippet"]
    assert hit["message_index"] == 1  # the assistant answer, after the question
    assert hit["title"] == "Chat number 3" and hit["updated_at"]
    # the matching message is the one at that position in the chat
    msgs = client.get("/api/sessions/chat-003").json()["messages"]
    assert "zebra" in msgs[hit["message_index"]]["content"]

    # the last word is a prefix (search as you type); operators and quotes in user text are literal
    assert [r["session_id"] for r in client.get("/api/sessions/search", params={"q": "striped zeb"}).json()["results"]] == ["chat-003"]
    for q in ['zebra"', "zebra OR", "-zebra", "zebra*", "NEAR(zebra", "(", '"']:
        assert client.get("/api/sessions/search", params={"q": q}).status_code == 200
    assert client.get("/api/sessions/search", params={"q": ""}).json()["results"] == []


def test_search_matches_titles_and_folds_accents(tmp_path) -> None:
    store = _store(tmp_path)
    store.save_turn("a", "ciao", "risposta", title="Viaggio a Città del Messico")
    res = store.search_sessions("citta")
    assert [r["session_id"] for r in res] == ["a"]
    assert res[0]["message_id"] is None and res[0]["message_index"] is None
    assert MARK_OPEN in res[0]["title_marked"]


def test_pagination_cursor_returns_the_next_page_without_duplicates(tmp_path) -> None:
    store = _store(tmp_path)
    _fill(store, 120)
    with sqlite3.connect(store.db_path) as conn:  # ties on updated_at must not lose or repeat chats
        conn.execute("UPDATE sessions SET updated_at = '2026-01-01T00:00:30Z' WHERE session_id < 'chat-010'")
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path))

    seen: list[str] = []
    cursor = None
    pages = 0
    while True:
        params = {"limit": 50} if cursor is None else {"limit": 50, "before": cursor}
        data = client.get("/api/sessions", params=params).json()
        seen += [s["session_id"] for s in data["sessions"]]
        cursor = data["next_cursor"]
        pages += 1
        if not cursor:
            break
    assert pages == 3
    assert len(seen) == len(set(seen)) == 120
    assert seen[0] == "chat-119"  # newest first

    assert len(client.get("/api/sessions", params={"limit": 1000}).json()["sessions"]) == 120  # capped at 200
    assert len(client.get("/api/sessions", params={"limit": 0}).json()["sessions"]) == 1


def test_rename_pin_archive_via_patch(tmp_path) -> None:
    store = _store(tmp_path)
    _fill(store, 5)
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path))

    r = client.patch("/api/sessions/chat-000", json={"title": "  Holiday   plans  "})
    assert r.status_code == 200 and r.json()["session"]["title"] == "Holiday plans"
    assert client.patch("/api/sessions/chat-000", json={"title": "   "}).status_code == 422
    assert client.patch("/api/sessions/nope", json={"pinned": True}).status_code == 404

    # pinned chats come first, then the most recent
    assert client.patch("/api/sessions/chat-001", json={"pinned": True}).json()["session"]["pinned"] == 1
    order = [s["session_id"] for s in client.get("/api/sessions").json()["sessions"]]
    assert order[0] == "chat-001" and order[1:] == ["chat-004", "chat-003", "chat-002", "chat-000"]

    # archived chats are hidden from the default list and shown with archived=1
    client.patch("/api/sessions/chat-003", json={"archived": True})
    default = {s["session_id"] for s in client.get("/api/sessions").json()["sessions"]}
    archived = client.get("/api/sessions", params={"archived": 1}).json()["sessions"]
    assert "chat-003" not in default
    assert [s["session_id"] for s in archived] == ["chat-003"] and archived[0]["archived"] == 1
    # still found by search, flagged as archived
    hit = client.get("/api/sessions/search", params={"q": "plain message 3"}).json()["results"]
    assert hit and hit[0]["session_id"] == "chat-003" and hit[0]["archived"] == 1

    client.patch("/api/sessions/chat-003", json={"archived": False})
    assert "chat-003" in {s["session_id"] for s in client.get("/api/sessions").json()["sessions"]}
    # a PATCH does not reorder the list by itself
    assert client.get("/api/sessions").json()["sessions"][1]["session_id"] == "chat-004"


def test_fts_stays_in_sync_after_delete_regenerate_and_rename(tmp_path) -> None:
    store = _store(tmp_path)
    store.save_turn("s1", "tell me about walruses", "Walruses live in the Arctic", title="Walrus chat")
    store.save_turn("s2", "and octopus?", "An octopus has three hearts", title="Sea life")
    ids = lambda q: [r["session_id"] for r in store.search_sessions(q)]  # noqa: E731

    assert ids("arctic") == ["s1"]
    # regenerate: the old answer leaves the index, the new one enters it
    assert store.save_turn("s1", "tell me about walruses", "They are big marine mammals", title="x", replace_last=True)
    assert ids("arctic") == []
    assert ids("mammals") == ["s1"]
    # remove_last_exchange
    store.remove_last_exchange("s1")
    assert ids("mammals") == []
    # rename: the new title is found, the old one is not
    store.update_session("s2", title="Cephalopods")
    assert ids("cephalopods") == ["s2"]
    assert ids("sea life") == []
    # delete: nothing of the chat is left in either index
    store.delete_session("s2")
    assert ids("octopus") == [] and ids("cephalopods") == []
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions_fts WHERE session_id = 's2'").fetchone()[0] == 0
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES ('integrity-check')")


def test_an_old_schema_database_opens_and_is_backfilled(tmp_path) -> None:
    db = tmp_path / "db.sqlite"
    with sqlite3.connect(db) as conn:  # the 0.6 schema: sessions and messages only, user_version 0
        conn.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY, title TEXT NOT NULL, profile TEXT NOT NULL DEFAULT 'general',
                compacted_turns INTEGER NOT NULL DEFAULT 0, compacted_summary TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, telemetry_json TEXT NOT NULL DEFAULT '{}',
                artifacts_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );
            INSERT INTO sessions VALUES ('old', 'Recipes from grandma', 'general', 0, '', '2025-01-01T00:00:00Z',
                                         '2025-01-01T00:00:00Z');
            INSERT INTO messages (session_id, role, content, created_at) VALUES
                ('old', 'user', 'How do I make tiramisu?', '2025-01-01T00:00:00Z'),
                ('old', 'assistant', 'Mascarpone, savoiardi and coffee.', '2025-01-01T00:00:00Z');
            """
        )
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0

    store = SessionStore(db)
    assert store.fts_enabled
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] >= 1
        cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
    assert {"pinned", "archived"} <= cols
    hit = store.search_sessions("mascarpone")
    assert [r["session_id"] for r in hit] == ["old"] and hit[0]["message_index"] == 1
    assert [r["session_id"] for r in store.search_sessions("grandma")] == ["old"]
    rows = store.list_sessions(10)
    assert rows[0]["pinned"] == 0 and rows[0]["archived"] == 0 and rows[0]["message_count"] == 2

    # opening again does not backfill twice (no duplicate rows in the title index), new writes are indexed
    store2 = SessionStore(db)
    store2.save_turn("new", "tiramisu again", "With cocoa on top", title="Dessert")
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions_fts").fetchone()[0] == 2
    assert {r["session_id"] for r in store2.search_sessions("tiramisu")} == {"old", "new"}
    # the API serves it
    client = TestClient(create_app(mock=True, db_path=db, models_dir=tmp_path, bin_dir=tmp_path))
    assert {s["session_id"] for s in client.get("/api/sessions").json()["sessions"]} == {"old", "new"}


# ---- review fixes (PR #169) ----

_OLD_SCHEMA = """
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY, title TEXT NOT NULL, profile TEXT NOT NULL DEFAULT 'general',
    compacted_turns INTEGER NOT NULL DEFAULT 0, compacted_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
    content TEXT NOT NULL, telemetry_json TEXT NOT NULL DEFAULT '{}',
    artifacts_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL
);
INSERT INTO sessions VALUES ('old', 'Old chat', 'general', 0, '', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z');
INSERT INTO messages (session_id, role, content, created_at) VALUES ('old', 'user', 'kiwi fruit', '2025-01-01T00:00:00Z');
"""


def test_one_chat_with_many_matches_does_not_hide_the_others(tmp_path) -> None:
    store = _store(tmp_path)
    for i in range(60):  # 120 matching messages in one chat, each matching better than the others' single one
        store.save_turn("big", f"pelican pelican pelican {i}", f"pelican pelican pelican answer {i}", title="Birds")
    for i in range(10):
        store.save_turn(f"small-{i}", f"a long question that mentions a pelican once, number {i}", "ok", title=f"Other {i}")
    res = store.search_sessions("pelican", limit=20)
    ids = [r["session_id"] for r in res]
    assert len(ids) == len(set(ids)) == 11
    assert ids[0] == "big" and all(r["snippet"] for r in res)
    # the old way (top limit*10 messages, then one per chat) saw only the big chat with limit=10
    assert len({r["session_id"] for r in store.search_sessions("pelican", limit=10)}) == 10


def test_two_processes_opening_an_old_database_at_once_do_not_crash(tmp_path) -> None:
    import threading

    for round_ in range(5):
        db = tmp_path / f"race-{round_}.sqlite"
        with sqlite3.connect(db) as conn:
            conn.executescript(_OLD_SCHEMA)
        barrier = threading.Barrier(6)
        errors: list[BaseException] = []

        def open_it(db: Path = db, barrier: threading.Barrier = barrier, errors: list = errors) -> None:
            barrier.wait()
            try:
                SessionStore(db)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=open_it) for _ in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors, errors
        with sqlite3.connect(db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM sessions_fts").fetchone()[0] == 1  # backfilled once


def test_a_concurrent_duplicate_column_is_tolerated(tmp_path) -> None:
    """An older opener (no lock) added the column between our read and our ALTER."""
    db = tmp_path / "db.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript(_OLD_SCHEMA)
    real_connect = sqlite3.connect

    class Racing:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            if sql.startswith("ALTER TABLE sessions ADD COLUMN pinned"):
                self._conn.execute(sql, *args)  # someone else got there first
            return self._conn.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    import localmesh.storage.db as dbmod

    calls = {"n": 0}

    def fake_connect(*a, **kw):
        conn = real_connect(*a, **kw)
        if kw.get("isolation_level", "x") is None:
            calls["n"] += 1
            return Racing(conn)
        return conn

    dbmod.sqlite3.connect = fake_connect  # type: ignore[assignment]
    try:
        store = SessionStore(db)
    finally:
        dbmod.sqlite3.connect = real_connect  # type: ignore[assignment]
    assert calls["n"] == 1
    assert store.list_sessions(5)[0]["pinned"] == 0


def test_only_a_missing_fts5_module_means_no_fts5() -> None:
    class Conn:
        def __init__(self, message):
            self.message = message

        def execute(self, *_a):
            raise sqlite3.OperationalError(self.message)

    assert SessionStore._fts5_available(Conn("no such module: fts5")) is False
    for message in ("database is locked", "database or disk is full"):
        try:
            SessionStore._fts5_available(Conn(message))
        except sqlite3.OperationalError as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"{message!r} was taken for a missing FTS5")


def test_a_migrated_database_opened_without_fts5_can_still_save(tmp_path, monkeypatch) -> None:
    store = _store(tmp_path)
    store.save_turn("s1", "hello", "first answer", title="First")
    monkeypatch.setattr(SessionStore, "_fts5_available", staticmethod(lambda conn: False))
    plain = _store(tmp_path)
    assert plain.fts_enabled is False
    with sqlite3.connect(plain.db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger'").fetchone()[0] == 0
    # writes no longer go through FTS triggers (they would fail without the module)
    plain.save_turn("s2", "goodbye", "second answer about llamas", title="Second")
    plain.update_session("s2", title="Renamed")
    plain.delete_session("s1")
    assert [r["session_id"] for r in plain.search_sessions("llamas")] == ["s2"]
    # back on a SQLite with FTS5: the index is rebuilt (it missed the writes above)
    monkeypatch.undo()
    again = _store(tmp_path)
    assert again.fts_enabled
    assert [r["session_id"] for r in again.search_sessions("llamas")] == ["s2"]
    assert again.search_sessions("first") == [] and [r["session_id"] for r in again.search_sessions("renamed")] == ["s2"]


def test_fallback_snippet_does_not_drift_when_lowercase_changes_length(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(SessionStore, "_fts5_available", staticmethod(lambda conn: False))
    store = _store(tmp_path)
    store.save_turn("s1", "q", "İİİİİİİİ İstanbul and the zebra", title="Trip")
    hit = store.search_sessions("zebra")[0]
    assert f"{MARK_OPEN}zebra{MARK_CLOSE}" in hit["snippet"]
    hit = store.search_sessions("ZEBRA")[0]
    assert f"{MARK_OPEN}zebra{MARK_CLOSE}" in hit["snippet"]


def test_patch_title_of_only_zero_width_characters_is_empty(tmp_path) -> None:
    store = _store(tmp_path)
    store.save_turn("s1", "q", "a", title="Start")
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path))
    assert client.patch("/api/sessions/s1", json={"title": "​‌‍﻿ "}).status_code == 422
    r = client.patch("/api/sessions/s1", json={"title": "Wo​rk﻿ plan"})
    assert r.status_code == 200 and r.json()["session"]["title"] == "Work plan"
