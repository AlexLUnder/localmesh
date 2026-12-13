"""Projects, step 1 (#152, 0.10.0): schema v2 in sessions.db (the projects table and sessions.project_id), the
project store, its API, the ?project= filter, moving a chat, and the project on search results."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.devices import DeviceTokens
from localmesh.storage.db import ProjectNotFound, SessionStore

# a sessions.db as 0.9.0 left it: schema version 1 (pinned, archived, model_pref, FTS5 indexes), no projects
_V1_SCHEMA = """
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY, title TEXT NOT NULL, profile TEXT NOT NULL DEFAULT 'general',
    compacted_turns INTEGER NOT NULL DEFAULT 0, compacted_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL DEFAULT 0, model_pref TEXT
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
    content TEXT NOT NULL, telemetry_json TEXT NOT NULL DEFAULT '{}',
    artifacts_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);
CREATE INDEX idx_sessions_list ON sessions (archived, pinned, updated_at, session_id);
CREATE INDEX idx_messages_session ON messages (session_id, id);
CREATE VIRTUAL TABLE messages_fts USING fts5(content, content='messages', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE sessions_fts USING fts5(session_id UNINDEXED, title, tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER messages_fts_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER sessions_fts_ai AFTER INSERT ON sessions BEGIN
    INSERT INTO sessions_fts(session_id, title) VALUES (new.session_id, new.title);
END;
INSERT INTO sessions VALUES ('c1', 'Pasta night', 'general', 0, '', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z',
                             1, 0, NULL);
INSERT INTO sessions VALUES ('c2', 'Old taxes', 'general', 0, '', '2025-01-02T00:00:00Z', '2025-01-02T00:00:00Z',
                             0, 1, 'alt-model');
INSERT INTO sessions VALUES ('c3', 'Garden plan', 'general', 0, '', '2025-01-03T00:00:00Z', '2025-01-03T00:00:00Z',
                             0, 0, NULL);
INSERT INTO messages (session_id, role, content, created_at) VALUES
    ('c1', 'user', 'carbonara with guanciale', '2025-01-01T00:00:00Z'),
    ('c1', 'assistant', 'Eggs, pecorino, pepper.', '2025-01-01T00:00:00Z'),
    ('c2', 'user', 'receipts for the accountant', '2025-01-02T00:00:00Z'),
    ('c3', 'user', 'tomatoes next to basil', '2025-01-03T00:00:00Z');
PRAGMA user_version = 1;
"""


def _v1_db(path: Path) -> Path:
    with sqlite3.connect(path) as conn:
        conn.executescript(_V1_SCHEMA)
    return path


def _snapshot(db: Path) -> dict:
    """Every row of the chats and their messages, and the shape of the schema."""
    with sqlite3.connect(db) as conn:
        return {
            "sessions": conn.execute("SELECT * FROM sessions ORDER BY session_id").fetchall(),
            "messages": conn.execute("SELECT * FROM messages ORDER BY id").fetchall(),
            "columns": [r[1] for r in conn.execute("PRAGMA table_info(sessions)")],
            "projects": conn.execute("SELECT * FROM projects ORDER BY project_id").fetchall(),
            "objects": sorted(conn.execute(
                "SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' AND name NOT LIKE '%fts_%'"
            ).fetchall()),
        }


def _client(tmp_path: Path, db: Path) -> TestClient:
    return TestClient(create_app(mock=True, db_path=db, models_dir=tmp_path, bin_dir=tmp_path))


def test_a_v1_database_opens_with_every_chat_and_no_project(tmp_path) -> None:
    db = _v1_db(tmp_path / "db.sqlite")
    with sqlite3.connect(db) as conn:
        # a marker row a rebuild of the title index would drop: 1 -> 2 must not backfill again
        conn.execute("INSERT INTO sessions_fts(session_id, title) VALUES ('marker', 'marker')")
        before = conn.execute("SELECT * FROM sessions ORDER BY session_id").fetchall()
        messages = conn.execute("SELECT * FROM messages ORDER BY id").fetchall()

    store = SessionStore(db)
    assert store.fts_enabled
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)")]
        assert cols[-2:] == ["variant_of", "project_id"] and cols.count("project_id") == 1
        after = conn.execute("SELECT * FROM sessions ORDER BY session_id").fetchall()
        assert [row[:-2] for row in after] == before  # every old value untouched
        assert all(row[-1] is None and row[-2] is None for row in after)
        assert conn.execute("SELECT * FROM messages ORDER BY id").fetchall() == messages
        assert conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM sessions_fts WHERE session_id = 'marker'").fetchone()[0] == 1
        # step 1's tables, step 3's message_context, step 4's project_items and step 5's project_sources (empty:
        # nothing was given, filed or linked yet); step 8's personal memory tables are empty (memory is off)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"memory_items", "memory_proposals", "memory_settings"} <= tables
        assert conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM memory_settings").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM project_sources").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM message_context").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM project_items").fetchone()[0] == 0

    assert {r["session_id"] for r in store.list_sessions(10)} == {"c1", "c3"}
    assert {r["session_id"] for r in store.list_sessions(10, archived=True)} == {"c2"}
    assert all(r["project_id"] is None for r in store.list_sessions(10))
    assert store.get_session("c2")["model_pref"] == "alt-model"
    hit = store.search_sessions("guanciale")
    assert [r["session_id"] for r in hit] == ["c1"] and hit[0]["project_id"] is None
    assert hit[0]["project_name"] is None

    client = _client(tmp_path, db)
    assert {s["session_id"] for s in client.get("/api/sessions").json()["sessions"]} == {"c1", "c3"}
    assert {s["session_id"] for s in client.get("/api/sessions", params={"project": "none"}).json()["sessions"]} == {
        "c1", "c3"}


def test_the_migration_run_again_changes_nothing_with_or_without_fts5(tmp_path, monkeypatch) -> None:
    db = _v1_db(tmp_path / "db.sqlite")
    store = SessionStore(db)
    pid = store.create_project("Kitchen")["project_id"]
    store.update_session("c1", project_id=pid)
    first = _snapshot(db)

    SessionStore(db)
    assert _snapshot(db) == first

    # a SQLite without FTS5 sets user_version back to 0: the v2 step runs again and must find its work done
    monkeypatch.setattr(SessionStore, "_fts5_available", staticmethod(lambda conn: False))
    plain = SessionStore(db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    assert _snapshot(db)["sessions"] == first["sessions"]
    assert _snapshot(db)["projects"] == first["projects"]
    assert [c for c in _snapshot(db)["columns"]] == first["columns"]
    assert [r["session_id"] for r in plain.search_sessions("guanciale")] == ["c1"]
    assert plain.search_sessions("guanciale")[0]["project_name"] == "Kitchen"
    SessionStore(db)  # and again, still at version 0
    assert _snapshot(db)["columns"] == first["columns"]

    # back on FTS5: version 2 again, the index rebuilt, nothing lost
    monkeypatch.undo()
    again = SessionStore(db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    snap = _snapshot(db)
    assert snap["sessions"] == first["sessions"] and snap["projects"] == first["projects"]
    assert snap["columns"] == first["columns"]
    hit = again.search_sessions("guanciale")
    assert [r["session_id"] for r in hit] == ["c1"] and hit[0]["project_id"] == pid


def test_two_openers_racing_add_the_column_once(tmp_path) -> None:
    for round_ in range(5):
        db = _v1_db(tmp_path / f"race-{round_}.sqlite")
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
            cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)")]
            assert cols.count("project_id") == 1
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 3
            assert conn.execute("SELECT COUNT(*) FROM sessions_fts").fetchone()[0] == 3


def test_a_column_added_meanwhile_by_an_unlocked_opener_is_tolerated(tmp_path) -> None:
    db = _v1_db(tmp_path / "db.sqlite")
    real_connect = sqlite3.connect

    class Racing:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            if sql.startswith("ALTER TABLE sessions ADD COLUMN project_id"):
                self._conn.execute(sql, *args)  # someone else got there first
            return self._conn.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    import localmesh.storage.db as dbmod

    def fake_connect(*a, **kw):
        conn = real_connect(*a, **kw)
        return Racing(conn) if kw.get("isolation_level", "x") is None else conn

    dbmod.sqlite3.connect = fake_connect  # type: ignore[assignment]
    try:
        store = SessionStore(db)
    finally:
        dbmod.sqlite3.connect = real_connect  # type: ignore[assignment]
    assert store.list_sessions(5)[0]["project_id"] is None


def test_project_crud_and_moving_chats(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    store.save_turn("a", "q", "answer", title="A")
    store.save_turn("b", "q", "answer", title="B")
    p = store.create_project("Cucina nuova", color="am", instructions="Rispondi in breve.")
    assert p["project_id"].startswith("p_") and len(p["project_id"]) == 18
    assert (p["name"], p["color"], p["instructions"], p["pinned"], p["archived"], p["chat_count"]) == (
        "Cucina nuova", "am", "Rispondi in breve.", 0, 0, 0)

    row = store.update_session("a", project_id=p["project_id"])
    assert row is not None and row["project_id"] == p["project_id"]
    assert store.get_project(p["project_id"])["chat_count"] == 1
    assert [r["session_id"] for r in store.list_sessions(10, project=p["project_id"])] == ["a"]
    assert [r["session_id"] for r in store.list_sessions(10, project=None)] == ["b"]
    assert {r["session_id"] for r in store.list_sessions(10)} == {"a", "b"}  # every chat still in the full list

    with pytest.raises(ProjectNotFound):
        store.update_session("b", project_id="p_0000000000000000")
    assert store.get_session("b")["project_id"] is None
    assert store.update_session("missing", project_id=None) is None

    renamed = store.update_project(p["project_id"], name="Cucina", pinned=True)
    assert renamed["name"] == "Cucina" and renamed["pinned"] == 1
    store.update_project(p["project_id"], archived=True)
    assert store.list_projects() == []
    assert [x["project_id"] for x in store.list_projects(archived=True)] == [p["project_id"]]
    other = store.create_project("Giardino 100%")
    assert [x["name"] for x in store.list_projects(q="100%")] == ["Giardino 100%"]
    assert store.list_projects(q="_") == []
    assert store.update_project("p_missing", name="x") is None

    # out of the project
    assert store.update_session("a", project_id=None)["project_id"] is None
    assert store.get_project(p["project_id"])["chat_count"] == 0
    assert store.delete_project(other["project_id"]) == []


def test_deleting_a_project_keeps_its_chats(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    for sid in ("a", "b", "c"):
        store.save_turn(sid, f"question {sid}", f"answer about zucchini {sid}", title=f"Chat {sid}")
    store.save_session_file("a", "notes.txt", "hello")
    pid = store.create_project("Orto")["project_id"]
    store.update_session("a", project_id=pid)
    store.update_session("b", project_id=pid)

    assert store.delete_project(pid) == []
    assert store.get_project(pid) is None
    for sid in ("a", "b", "c"):
        chat = store.get_session(sid)
        assert chat is not None and chat["project_id"] is None and len(chat["messages"]) == 2
    assert store.load_session_files("a") == {"notes.txt": "hello"}
    assert {r["session_id"] for r in store.search_sessions("zucchini")} == {"a", "b", "c"}
    assert store.delete_project(pid) is None

    # chats=delete takes them along, and only them
    pid2 = store.create_project("Via")["project_id"]
    store.update_session("a", project_id=pid2)
    assert store.delete_project(pid2, delete_chats=True) == ["a"]
    assert store.get_session("a") is None and store.load_session_files("a") == {}
    assert store.get_session("b") is not None and store.get_session("c") is not None
    assert {r["session_id"] for r in store.search_sessions("zucchini")} == {"b", "c"}


def test_search_returns_project_chats_with_their_project(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    store.save_turn("in", "how to prune roses", "in late winter", title="Roses")
    store.save_turn("out", "roses for a wedding", "white ones", title="Wedding")
    pid = store.create_project("Giardino")["project_id"]
    store.update_session("in", project_id=pid)
    store.update_project(pid, archived=True)  # an archived project's chats are still found

    client = _client(tmp_path, tmp_path / "db.sqlite")
    res = client.get("/api/sessions/search", params={"q": "roses"}).json()["results"]
    by_id = {r["session_id"]: r for r in res}
    assert set(by_id) == {"in", "out"}
    assert (by_id["in"]["project_id"], by_id["in"]["project_name"]) == (pid, "Giardino")
    assert (by_id["out"]["project_id"], by_id["out"]["project_name"]) == (None, None)
    # a title-only match carries it too
    title_hit = store.search_sessions("Roses")
    assert {r["session_id"]: r["project_name"] for r in title_hit}["in"] == "Giardino"


def test_project_api_and_validation(tmp_path) -> None:
    db = tmp_path / "db.sqlite"
    SessionStore(db).save_turn("s1", "q", "a", title="One")
    c = _client(tmp_path, db)

    r = c.post("/api/projects", json={"name": "  Cucina   nuova ", "color": "VI"})
    assert r.status_code == 200
    p = r.json()["project"]
    assert p["name"] == "Cucina nuova" and p["color"] == "vi" and p["chat_count"] == 0
    pid = p["project_id"]

    for bad in ({"name": ""}, {"name": "   "}, {"name": "​"}, {"name": "x" * 81}, {"name": "ok", "color": "red"},
                {"name": "ok", "instructions": "x" * 8001}, {}):
        assert c.post("/api/projects", json=bad).status_code == 422, bad
    assert c.post("/api/projects", json={"name": "x" * 80, "instructions": "y" * 8000}).status_code == 200
    assert c.patch(f"/api/projects/{pid}", json={"name": ""}).status_code == 422
    assert c.patch(f"/api/projects/{pid}", json={"name": "x" * 81}).status_code == 422
    assert c.patch(f"/api/projects/{pid}", json={"color": "blu"}).status_code == 422

    unknown = "p_ffffffffffffffff"
    assert c.get(f"/api/projects/{unknown}").status_code == 404
    assert c.patch(f"/api/projects/{unknown}", json={"name": "x"}).status_code == 404
    assert c.delete(f"/api/projects/{unknown}").status_code == 404
    assert c.get("/api/sessions", params={"project": unknown}).status_code == 404
    assert c.patch("/api/sessions/s1", json={"project_id": unknown}).status_code == 404
    assert c.patch("/api/sessions/missing", json={"project_id": pid}).status_code == 404
    assert c.delete(f"/api/projects/{pid}", params={"chats": "maybe"}).status_code == 422

    r = c.patch(f"/api/projects/{pid}", json={"name": "Cucina", "pinned": True, "instructions": "Breve."})
    assert r.status_code == 200 and r.json()["project"]["pinned"] == 1
    assert r.json()["project"]["instructions"] == "Breve."
    assert c.get(f"/api/projects/{pid}").json()["project"]["name"] == "Cucina"
    listed = c.get("/api/projects").json()["projects"]
    assert listed[0]["project_id"] == pid  # pinned first
    assert [x["project_id"] for x in c.get("/api/projects", params={"q": "cuc"}).json()["projects"]] == [pid]

    # move a chat in, list by project, move it out (null), other fields untouched
    r = c.patch("/api/sessions/s1", json={"project_id": pid})
    assert r.status_code == 200 and r.json()["session"]["project_id"] == pid
    assert r.json()["session"]["title"] == "One"
    assert [s["session_id"] for s in c.get("/api/sessions", params={"project": pid}).json()["sessions"]] == ["s1"]
    assert c.get("/api/sessions", params={"project": "none"}).json()["sessions"] == []
    assert c.get(f"/api/projects/{pid}").json()["project"]["chat_count"] == 1
    assert c.get("/api/sessions/s1").json()["project_id"] == pid
    assert c.patch("/api/sessions/s1", json={"title": "Renamed"}).json()["session"]["project_id"] == pid
    assert c.patch("/api/sessions/s1", json={"project_id": None}).json()["session"]["project_id"] is None

    # delete keeps the chats by default
    c.patch("/api/sessions/s1", json={"project_id": pid})
    r = c.delete(f"/api/projects/{pid}")
    assert r.status_code == 200 and r.json()["deleted_sessions"] == []
    assert c.get("/api/sessions/s1").json()["project_id"] is None
    assert [s["session_id"] for s in c.get("/api/sessions", params={"project": "none"}).json()["sessions"]] == ["s1"]


def test_only_owner_or_full_tokens_reach_the_project_routes(tmp_path) -> None:
    devices = DeviceTokens(tmp_path / "devices.json")
    _, phone = devices.add("Phone")  # full
    _, game = devices.add("Game", "api")
    _, peer = devices.add("peer box", "peer")
    c = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m",
                              bin_dir=tmp_path / "b", auth_token="owner-secret", devices_path=tmp_path / "devices.json"))

    def h(t: str) -> dict:
        return {"Authorization": f"Bearer {t}"}

    assert c.get("/api/projects").status_code == 401
    pid = c.post("/api/projects", json={"name": "Owner's"}, headers=h("owner-secret")).json()["project"]["project_id"]
    assert c.post("/api/projects", json={"name": "Phone's"}, headers=h(phone)).status_code == 200
    assert c.get("/api/projects", headers=h(phone)).status_code == 200
    calls = (
        ("get", "/api/projects", None), ("post", "/api/projects", {"name": "x"}),
        ("get", f"/api/projects/{pid}", None), ("patch", f"/api/projects/{pid}", {"name": "y"}),
        ("delete", f"/api/projects/{pid}", None), ("get", f"/api/sessions?project={pid}", None),
        ("patch", "/api/sessions/s1", {"project_id": pid}),
    )
    for token in (game, peer):
        for method, path, body in calls:
            kw = {"json": body} if body is not None else {}
            assert getattr(c, method)(path, headers=h(token), **kw).status_code == 403, (token, method, path)
    assert c.get(f"/api/projects/{pid}", headers=h("owner-secret")).json()["project"]["name"] == "Owner's"


def test_a_move_racing_a_project_delete_never_links_a_dead_project(tmp_path) -> None:
    """The project check and the move are one write transaction; a dead link still lists under "no project"."""
    import sqlite3
    import threading

    from localmesh.storage.db import ProjectNotFound, SessionStore

    store = SessionStore(tmp_path / "sessions.db")
    store.save_turn("c1", "hello", "hi", title="Hello")
    pid = store.create_project(name="Kitchen")["project_id"]
    # hold the write lock as a concurrent delete would: the move must wait for it, then see the project gone
    blocker = sqlite3.connect(str(store.db_path), timeout=10)
    blocker.execute("BEGIN IMMEDIATE")
    blocker.execute("DELETE FROM projects WHERE project_id = ?", (pid,))
    result: dict = {}

    def move() -> None:
        try:
            store.update_session("c1", project_id=pid)
            result["moved"] = True
        except ProjectNotFound:
            result["refused"] = True

    t = threading.Thread(target=move)
    t.start()
    t.join(0.5)
    blocker.commit()
    blocker.close()
    t.join(10)
    assert result == {"refused": True}
    assert store.get_session("c1")["project_id"] is None
    # an old dead link (written by hand) shows under "no project"
    conn = sqlite3.connect(str(store.db_path))
    conn.execute("UPDATE sessions SET project_id = 'p_gone' WHERE session_id = 'c1'")
    conn.commit()
    conn.close()
    assert [s["session_id"] for s in store.list_sessions(project=None)] == ["c1"]


def test_a_new_chat_is_born_in_the_project_of_its_first_turn(tmp_path) -> None:
    """The composer's project chip (#152, step 2): the first turn creates the chat inside the project; a chat that
    exists keeps its project, and an unknown or deleted project gives a chat with no project (no dead link)."""
    db = tmp_path / "db.sqlite"
    store = SessionStore(db)
    pid = store.create_project("Cucina")["project_id"]
    other = store.create_project("Altro")["project_id"]

    store.save_turn("s1", "q", "a", title="One", project_id=pid)
    assert store.get_session("s1")["project_id"] == pid
    store.save_turn("s1", "q2", "a2", title="One", project_id=other)  # an existing chat is not moved by a turn
    assert store.get_session("s1")["project_id"] == pid
    store.save_turn("s2", "q", "a", title="Two")
    assert store.get_session("s2")["project_id"] is None
    store.save_turn("s3", "q", "a", title="Three", project_id="p_ffffffffffffffff")
    assert store.get_session("s3")["project_id"] is None

    c = _client(tmp_path, db)
    r = c.post("/api/run/stream", json={"prompt": "ciao", "session_id": "s4", "project_id": pid})
    assert r.status_code == 200
    assert c.get("/api/sessions/s4").json()["project_id"] == pid
    assert "s4" in [s["session_id"] for s in c.get("/api/sessions", params={"project": pid}).json()["sessions"]]
    r = c.post("/api/run/stream", json={"prompt": "ciao", "session_id": "s5"})
    assert r.status_code == 200 and c.get("/api/sessions/s5").json()["project_id"] is None
