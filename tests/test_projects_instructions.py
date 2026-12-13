"""Projects, step 3 (#152, 0.10.0): a project's instructions go into the prompt of its chats, before the
work-mode guidance, and each answer saves them as a `message_context` row (deleted with its message)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh import chat_context
from localmesh.api import create_app, project_instructions_context
from localmesh.orchestrator.profiles import get_work_profile
from localmesh.storage.db import SessionStore


def _app(tmp_path: Path):
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path)
    ctx = app.state.ctx
    prompts: list[str] = []
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def spy(prompt, *a, **k):
        prompts.append(prompt)
        return real_run(prompt, *a, **k)

    pipeline.run = spy
    return TestClient(app), ctx, prompts


def _events(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for block in text.split("\n\n"):
        lines = block.splitlines()
        ev = next((ln[7:] for ln in lines if ln.startswith("event: ")), None)
        data = next((ln[6:] for ln in lines if ln.startswith("data: ")), None)
        if ev and data:
            out[ev] = json.loads(data)
    return out


def _turn(client, prompt="Che colore per le ante?", sid="s1", **extra) -> dict[str, dict]:
    r = client.post("/api/run/stream", json={"prompt": prompt, "session_id": sid, **extra})
    assert r.status_code == 200, r.text
    ev = _events(r.text)
    assert ev["done"]["saved"] is True, ev
    return ev


def _project(client, instructions="Rispondi sempre in metri, budget 8000 euro.") -> str:
    r = client.post("/api/projects", json={"name": "Cucina nuova", "instructions": instructions})
    assert r.status_code == 200, r.text
    return r.json()["project"]["project_id"]


def _context_rows(db: Path) -> list[dict]:
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT c.*, m.session_id FROM message_context c LEFT JOIN messages m ON m.id = c.message_id"
            " ORDER BY c.message_id, c.ord")]


def test_only_project_chats_get_the_instructions_and_they_are_recorded(tmp_path: Path) -> None:
    client, ctx, prompts = _app(tmp_path)
    pid = _project(client)
    _turn(client, sid="free")
    assert "budget 8000 euro" not in prompts[-1]
    _turn(client, sid="inproj", project_id=pid)  # a new chat born in the project
    assert "budget 8000 euro" in prompts[-1]
    assert client.get("/api/sessions/inproj").json()["project_id"] == pid
    _turn(client, prompt="E il piano?", sid="inproj")  # its next turn: from the chat's own project
    assert "budget 8000 euro" in prompts[-1]

    rows = _context_rows(tmp_path / "db.sqlite")
    assert [(r["session_id"], r["kind"], r["ord"]) for r in rows] == [("inproj", "instructions", 0)] * 2
    row = rows[0]
    assert row["status"] == "ok" and row["ref"] == pid and row["label"] == "Cucina nuova"
    assert row["excerpt"] == "Rispondi sempre in metri, budget 8000 euro." and row["tokens"] > 0
    assert len(row["content_hash"]) == 64
    with sqlite3.connect(tmp_path / "db.sqlite") as conn:  # the row belongs to the answer, not the question
        roles = {conn.execute("SELECT role FROM messages WHERE id = ?", (r["message_id"],)).fetchone()[0] for r in rows}
    assert roles == {"assistant"}
    assert ctx.store.get_message_context(rows[0]["message_id"])[0]["kind"] == "instructions"


def test_an_existing_chat_keeps_its_own_project_whatever_the_request_says(tmp_path: Path) -> None:
    client, _ctx, prompts = _app(tmp_path)
    pid = _project(client)
    _turn(client, sid="free")
    _turn(client, prompt="ancora", sid="free", project_id=pid)  # only a chat this turn creates is placed
    assert "budget 8000 euro" not in prompts[-1]
    assert client.get("/api/sessions/free").json()["project_id"] is None
    _turn(client, sid="ghost", project_id="p_doesnotexist0000")
    assert client.get("/api/sessions/ghost").json()["project_id"] is None


def test_a_chat_moved_out_stops_getting_them_on_the_next_turn(tmp_path: Path) -> None:
    client, _ctx, prompts = _app(tmp_path)
    pid = _project(client)
    _turn(client, sid="c1")
    assert client.patch("/api/sessions/c1", json={"project_id": pid}).status_code == 200
    _turn(client, prompt="dentro", sid="c1")
    assert "budget 8000 euro" in prompts[-1]
    assert client.patch("/api/sessions/c1", json={"project_id": None}).status_code == 200
    _turn(client, prompt="fuori", sid="c1")
    assert "budget 8000 euro" not in prompts[-1]
    # a project deleted with its chats kept: they stop getting them too
    assert client.patch("/api/sessions/c1", json={"project_id": pid}).status_code == 200
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    _turn(client, prompt="dopo", sid="c1")
    assert "budget 8000 euro" not in prompts[-1]
    rows = _context_rows(tmp_path / "db.sqlite")
    assert len(rows) == 1  # only the answer that saw them has a row


def test_the_order_is_voice_guidance_then_instructions_then_work_mode(tmp_path: Path) -> None:
    from localmesh.api import StreamRunRequest, iter_pipeline_sse

    seen: list[str] = []

    class Pipeline:
        def run(self, prompt, **kw):
            seen.append(prompt)
            raise RuntimeError("stop here")

    req = StreamRunRequest(prompt="la domanda", profile="developer")
    work = get_work_profile("developer").guidance
    assert work
    project = {"project_id": "p_1", "name": "Cucina", "instructions": "ISTRUZIONI DEL PROGETTO"}
    list(iter_pipeline_sse(Pipeline(), req, guidance="VOICE GUIDANCE", project=project))  # type: ignore[arg-type]
    prompt = seen[-1]
    assert prompt.index("VOICE GUIDANCE") < prompt.index("ISTRUZIONI DEL PROGETTO") < prompt.index(work) \
        < prompt.index("la domanda")
    assert prompt.startswith("VOICE GUIDANCE")  # the voice guidance is still the first thing the model reads
    list(iter_pipeline_sse(Pipeline(), req, guidance="VOICE GUIDANCE"))  # type: ignore[arg-type]
    assert seen[-1] == f"VOICE GUIDANCE\n\n{work}\n\nla domanda"  # no project: exactly as before


def test_a_voice_turn_in_a_project_chat_gets_them_after_the_voice_guidance(tmp_path: Path) -> None:
    from localmesh.routes_voice import _guidance

    client, _ctx, prompts = _app(tmp_path)
    pid = _project(client)
    _turn(client, sid="v1")
    client.patch("/api/sessions/v1", json={"project_id": pid})
    with client.stream("POST", "/api/voice/turn", json={"text": "Ciao", "lang": "it", "session_id": "v1"}) as r:
        assert r.status_code == 200
        r.read()
    voice = _guidance("it", False)
    assert prompts[-1].index(voice[:40]) < prompts[-1].index("budget 8000 euro") < prompts[-1].index("Ciao")


def test_regenerate_uses_the_instructions_current_at_that_time_and_replaces_the_row(tmp_path: Path) -> None:
    client, _ctx, prompts = _app(tmp_path)
    pid = _project(client, instructions="VERSIONE UNO")
    _turn(client, sid="r1", project_id=pid)
    assert "VERSIONE UNO" in prompts[-1]
    first = _context_rows(tmp_path / "db.sqlite")
    assert [r["excerpt"] for r in first] == ["VERSIONE UNO"]
    assert client.patch(f"/api/projects/{pid}", json={"instructions": "VERSIONE DUE"}).status_code == 200
    _turn(client, sid="r1", regenerate=True)
    assert "VERSIONE DUE" in prompts[-1] and "VERSIONE UNO" not in prompts[-1]
    rows = _context_rows(tmp_path / "db.sqlite")
    assert [r["excerpt"] for r in rows] == ["VERSIONE DUE"]  # the replaced answer's row went with it
    assert rows[0]["message_id"] != first[0]["message_id"] and rows[0]["session_id"] == "r1"


def test_rows_are_deleted_with_the_chat_with_the_project_and_on_rewind(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    client, ctx, _prompts = _app(tmp_path)
    pid = _project(client)
    _turn(client, sid="a", project_id=pid)
    _turn(client, sid="b", project_id=pid)
    _turn(client, sid="c", project_id=pid)
    _turn(client, prompt="secondo", sid="c")
    assert sorted(r["session_id"] for r in _context_rows(db)) == ["a", "b", "c", "c"]

    assert client.delete("/api/sessions/a").status_code == 200
    assert sorted(r["session_id"] for r in _context_rows(db)) == ["b", "c", "c"]

    assert ctx.store.remove_last_exchange("c") == 2  # rewind
    assert sorted(r["session_id"] for r in _context_rows(db)) == ["b", "c"]

    other = _project(client, instructions="altro")
    _turn(client, sid="d", project_id=other)
    assert client.delete(f"/api/projects/{pid}?chats=delete").status_code == 200
    rows = _context_rows(db)
    assert [r["session_id"] for r in rows] == ["d"]  # another project's chat keeps its rows
    assert all(r["session_id"] is not None for r in rows)  # no row is left without its message


def test_the_length_cap_cuts_on_a_word_and_says_truncated(monkeypatch) -> None:
    monkeypatch.setattr(chat_context, "PROJECT_INSTRUCTIONS_PROMPT_MAX", 50)
    text = "parola " * 20
    block, row = project_instructions_context({"project_id": "p_1", "name": "X", "instructions": text})
    assert row is not None and row["status"] == "truncated"
    assert len(row["excerpt"]) <= 50 and row["excerpt"].endswith("parola") and row["excerpt"] in block
    assert project_instructions_context({"project_id": "p_1", "name": "X", "instructions": "  "}) == ("", None)
    assert project_instructions_context(None) == ("", None)
    _b, ok = project_instructions_context({"project_id": "p_1", "name": "X", "instructions": "breve"})
    assert ok is not None and ok["status"] == "ok"


def test_the_message_context_migration_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "db.sqlite"
    store = SessionStore(db)
    store.save_turn("s", "q", "a", title="t", context=[{"kind": "instructions", "excerpt": "x", "tokens": 1}])

    def schema() -> list:
        with sqlite3.connect(db) as conn:
            return conn.execute("SELECT sql FROM sqlite_master WHERE name = 'message_context'").fetchall()

    before = schema()
    cols = [r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(message_context)")]
    assert cols == ["message_id", "ord", "kind", "status", "cite_n", "ref", "label", "chunk_index", "excerpt",
                    "content_hash", "detail", "tokens"]
    # the no-FTS5 path puts user_version back to 0: the next open runs every step again
    monkeypatch.setattr(SessionStore, "_fts5_available", staticmethod(lambda conn: False))
    SessionStore(db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    SessionStore(db)
    monkeypatch.undo()
    again = SessionStore(db)
    assert schema() == before
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT kind, excerpt FROM message_context").fetchall() == [("instructions", "x")]
    assert again.get_session("s") is not None


def test_a_failed_context_write_saves_nothing(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    try:
        store.save_turn("s", "q", "a", title="t", context=[{"excerpt": "no kind"}])
    except KeyError:
        pass
    assert store.get_session("s") is None  # the turn and its context commit together


def test_the_stored_excerpt_is_capped_but_the_hash_covers_all() -> None:
    import hashlib

    from localmesh.api import CONTEXT_EXCERPT_MAX, project_instructions_context

    text = ("parola " * 1000).strip()
    block, row = project_instructions_context({"project_id": "p1", "name": "P", "instructions": text})
    assert row is not None and len(row["excerpt"]) == CONTEXT_EXCERPT_MAX
    assert text in block and row["content_hash"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
