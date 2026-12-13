"""Projects, step 8 (#152, 0.10.0): personal memory. Off by default: when off nothing is injected and nothing is
proposed. When on, the items a chat may see (every chat's, plus its own project's) go into the prompt after the
project instructions and before the work-mode guidance, and each answer saves them as `message_context` rows."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.orchestrator.profiles import get_work_profile
from localmesh.storage.db import SessionStore
from localmesh.storage.memory import (
    MEMORY_PROMPT_MAX,
    MEMORY_TEXT_MAX,
    PROPOSAL_GUIDANCE,
    MemoryStore,
    extract_proposal,
    text_key,
)


def _app(tmp_path: Path, *, propose: str = ""):
    """A mock app whose pipeline records each prompt; `propose`: a `[[ricorda: …]]` line the model appends."""
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path)
    ctx = app.state.ctx
    prompts: list[str] = []
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run
    extra = {"line": propose}

    def spy(prompt, *a, **k):
        prompts.append(prompt)
        res = real_run(prompt, *a, **k)
        if extra["line"]:
            res.final_answer = f"{res.final_answer}\n\n{extra['line']}"
        return res

    pipeline.run = spy
    return TestClient(app), ctx, prompts, extra


def _events(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for block in text.split("\n\n"):
        lines = block.splitlines()
        ev = next((ln[7:] for ln in lines if ln.startswith("event: ")), None)
        data = next((ln[6:] for ln in lines if ln.startswith("data: ")), None)
        if ev and data:
            out[ev] = json.loads(data)
    return out


def _turn(client, prompt="Cosa cucino stasera?", sid="s1", **extra) -> dict:
    r = client.post("/api/run/stream", json={"prompt": prompt, "session_id": sid, **extra})
    assert r.status_code == 200, r.text
    ev = _events(r.text)
    assert ev["done"]["saved"] is True, ev
    return ev["done"]


def _memory_rows(db: Path) -> list[dict]:
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT c.*, m.session_id FROM message_context c JOIN messages m ON m.id = c.message_id"
            " WHERE c.kind = 'memory' ORDER BY c.message_id, c.ord")]


def _on(client) -> None:
    r = client.put("/api/memory/settings", json={"enabled": True})
    assert r.status_code == 200 and r.json()["enabled"] is True


def _add(client, text: str, project_id=None) -> str:
    r = client.post("/api/memory", json={"text": text, "project_id": project_id})
    assert r.status_code == 200, r.text
    return r.json()["item"]["memory_id"]


def test_off_by_default_nothing_injected_and_no_proposals(tmp_path: Path) -> None:
    client, ctx, prompts, _extra = _app(tmp_path, propose="[[ricorda: Sono vegetariano.]]")
    got = client.get("/api/memory").json()
    assert got["enabled"] is False and got["items"] == [] and got["proposals"] == []
    _add(client, "Sono vegetariano.")  # an item can be written while off: it is still not used
    done = _turn(client)
    assert "Sono vegetariano" not in prompts[-1] and "[[ricorda" not in prompts[-1]
    assert PROPOSAL_GUIDANCE not in prompts[-1]
    assert done["memory_proposal"] is None
    assert client.get("/api/memory").json()["proposals"] == []
    assert _memory_rows(tmp_path / "db.sqlite") == []
    # off means off: the model's line is not even looked at (it is the model's text, shown as is)
    assert "[[ricorda: Sono vegetariano.]]" in done["final_answer"]

    # off is also what an existing install finds (no settings row at all)
    with sqlite3.connect(tmp_path / "db.sqlite") as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_settings").fetchone()[0] == 0
    assert MemoryStore(tmp_path / "db.sqlite").enabled() is False


def test_on_the_items_are_injected_in_order_and_recorded(tmp_path: Path) -> None:
    client, ctx, prompts, _extra = _app(tmp_path)
    pid = client.post("/api/projects", json={"name": "Cucina nuova", "instructions": "ISTRUZIONI DEL PROGETTO"}
                      ).json()["project"]["project_id"]
    _on(client)
    a = _add(client, "Sono vegetariano.")
    b = _add(client, "Budget massimo per la cucina: 15.000 euro.", pid)
    _turn(client, sid="inproj", project_id=pid, profile="developer")
    prompt = prompts[-1]
    work = get_work_profile("developer").guidance
    assert prompt.index("ISTRUZIONI DEL PROGETTO") < prompt.index("Sono vegetariano") < prompt.index(work) \
        < prompt.index("Cosa cucino stasera?")
    assert prompt.index("Budget massimo") < prompt.index("Sono vegetariano")  # the project's first

    rows = _memory_rows(tmp_path / "db.sqlite")
    assert [(r["ref"], r["status"]) for r in rows] == [(b, "ok"), (a, "ok")]
    assert rows[0]["label"] == "Cucina nuova" and json.loads(rows[0]["detail"]) == {"scope": "project",
                                                                                  "project_id": pid}
    assert rows[1]["label"] == "" and json.loads(rows[1]["detail"]) == {"scope": "all"}
    assert rows[1]["excerpt"] == "Sono vegetariano." and rows[1]["tokens"] > 0 and len(rows[1]["content_hash"]) == 64
    # the instructions row comes first, then the memory rows (the order the model read them)
    with sqlite3.connect(tmp_path / "db.sqlite") as conn:
        kinds = [r[0] for r in conn.execute("SELECT kind FROM message_context WHERE message_id = ? ORDER BY ord",
                                            (rows[0]["message_id"],))]
    assert kinds == ["instructions", "memory", "memory"]
    ctxt = client.get(f"/api/sessions/inproj/messages/{rows[0]['message_id']}/context").json()
    assert [r["kind"] for r in ctxt["rows"]] == kinds and ctxt["rows"][1]["detail"]["scope"] == "project"


def test_voice_guidance_order_is_unchanged(tmp_path: Path) -> None:
    from localmesh.api import StreamRunRequest, iter_pipeline_sse

    seen: list[str] = []

    class Pipeline:
        def run(self, prompt, **kw):
            seen.append(prompt)
            raise RuntimeError("stop here")

    SessionStore(tmp_path / "db.sqlite")
    mem = MemoryStore(tmp_path / "db.sqlite")
    mem.set_enabled(True)
    mem.add_item("MEMORIA UNO")
    req = StreamRunRequest(prompt="la domanda", profile="developer")
    work = get_work_profile("developer").guidance
    project = {"project_id": "p_1", "name": "Cucina", "instructions": "ISTRUZIONI"}
    list(iter_pipeline_sse(Pipeline(), req, guidance="VOICE GUIDANCE", project=project,  # type: ignore[arg-type]
                           personal_memory=mem, memory_proposals=False))
    prompt = seen[-1]
    assert prompt.startswith("VOICE GUIDANCE")
    assert prompt.index("ISTRUZIONI") < prompt.index("MEMORIA UNO") < prompt.index(work) < prompt.index("la domanda")
    assert PROPOSAL_GUIDANCE not in prompt  # voice mode: no proposal line to be spoken


def test_a_deleted_item_is_gone_from_the_next_prompt(tmp_path: Path) -> None:
    client, _ctx, prompts, _extra = _app(tmp_path)
    _on(client)
    keep = _add(client, "Preferisco risposte brevi.")
    gone = _add(client, "Abito a Torino.")
    _turn(client)
    assert "Abito a Torino" in prompts[-1]
    assert client.delete(f"/api/memory/{gone}").status_code == 200
    assert client.delete(f"/api/memory/{gone}").status_code == 404
    _turn(client, prompt="E domani?")
    assert "Abito a Torino" not in prompts[-1] and "Preferisco risposte brevi" in prompts[-1]
    # an edit is what the next prompt reads, too
    assert client.patch(f"/api/memory/{keep}", json={"text": "Preferisco risposte lunghe."}).status_code == 200
    _turn(client, prompt="E dopodomani?")
    assert "risposte lunghe" in prompts[-1] and "risposte brevi" not in prompts[-1]
    # turned off: nothing at all, items kept
    assert client.put("/api/memory/settings", json={"enabled": False}).json()["enabled"] is False
    _turn(client, prompt="Ancora?")
    assert "risposte lunghe" not in prompts[-1] and "Personal memory" not in prompts[-1]
    assert len(client.get("/api/memory").json()["items"]) == 1


def test_delete_all_needs_confirmation(tmp_path: Path) -> None:
    client, _ctx, prompts, _extra = _app(tmp_path)
    _on(client)
    _add(client, "Uno.")
    _add(client, "Due.")
    assert client.delete("/api/memory").status_code == 400
    assert client.delete("/api/memory", params={"confirm": "yes"}).status_code == 400
    assert len(client.get("/api/memory").json()["items"]) == 2
    r = client.delete("/api/memory", params={"confirm": "all"})
    assert r.status_code == 200 and r.json()["deleted"] == 2
    assert client.get("/api/memory").json()["items"] == []
    _turn(client)
    assert "Personal memory" not in prompts[-1]


def test_project_items_appear_only_in_that_project(tmp_path: Path) -> None:
    client, _ctx, prompts, _extra = _app(tmp_path)
    p1 = client.post("/api/projects", json={"name": "Cucina"}).json()["project"]["project_id"]
    p2 = client.post("/api/projects", json={"name": "Tesi"}).json()["project"]["project_id"]
    _on(client)
    _add(client, "SEGRETO CUCINA", p1)
    _add(client, "SEGRETO TESI", p2)
    _add(client, "PER TUTTE LE CHAT")
    _turn(client, sid="c1", project_id=p1)
    assert "SEGRETO CUCINA" in prompts[-1] and "SEGRETO TESI" not in prompts[-1] and "PER TUTTE" in prompts[-1]
    _turn(client, sid="c2", project_id=p2)
    assert "SEGRETO TESI" in prompts[-1] and "SEGRETO CUCINA" not in prompts[-1]
    _turn(client, sid="free")
    assert "SEGRETO" not in prompts[-1] and "PER TUTTE LE CHAT" in prompts[-1]
    # a chat moved out of the project stops seeing it on its next turn
    assert client.patch("/api/sessions/c1", json={"project_id": None}).status_code == 200
    _turn(client, prompt="fuori", sid="c1")
    assert "SEGRETO CUCINA" not in prompts[-1]
    # deleting the project deletes its items
    assert client.delete(f"/api/projects/{p1}").status_code == 200
    texts = {i["text"] for i in client.get("/api/memory").json()["items"]}
    assert texts == {"SEGRETO TESI", "PER TUTTE LE CHAT"}
    # an item for a project that does not exist is refused
    assert client.post("/api/memory", json={"text": "x y z", "project_id": "p_nope"}).status_code == 404


def test_proposals_are_saved_only_on_accept_and_no_is_never_asked_again(tmp_path: Path) -> None:
    client, _ctx, prompts, extra = _app(tmp_path, propose="[[ricorda: Sono vegetariano.]]")
    pid = client.post("/api/projects", json={"name": "Cucina"}).json()["project"]["project_id"]
    _on(client)
    done = _turn(client, sid="c1", project_id=pid)
    assert PROPOSAL_GUIDANCE in prompts[-1]
    assert "[[ricorda" not in done["final_answer"]  # stripped from what is shown and saved
    saved = client.get("/api/sessions/c1").json()
    assert all("[[ricorda" not in m["content"] for m in saved["messages"])
    prop = done["memory_proposal"]
    assert prop["text"] == "Sono vegetariano." and prop["project_id"] == pid
    assert client.get("/api/memory").json()["items"] == []  # nothing remembered without the tap
    listed = client.get("/api/memory").json()["proposals"]
    assert [p["proposal_id"] for p in listed] == [prop["proposal_id"]] and listed[0]["origin_title"]

    # asked again in the same words while waiting: not a second proposal
    assert _turn(client, prompt="altro", sid="c1")["memory_proposal"] is None

    r = client.post(f"/api/memory/proposals/{prop['proposal_id']}/accept", json={})
    assert r.status_code == 200
    item = r.json()["item"]
    assert item["text"] == "Sono vegetariano." and item["project_id"] == pid and item["origin"] == "c1"
    assert client.post(f"/api/memory/proposals/{prop['proposal_id']}/accept").status_code == 404
    # already remembered: not proposed again
    assert _turn(client, prompt="ancora", sid="c1")["memory_proposal"] is None

    # "No": the text is dropped and not asked again; "delete all" forgets the declined ones too (their hashes)
    extra["line"] = "[[remember: Abito a Torino]]"
    p2 = _turn(client, prompt="dove?", sid="c2")["memory_proposal"]
    assert p2["project_id"] is None
    assert client.post(f"/api/memory/proposals/{p2['proposal_id']}/dismiss").status_code == 200
    with sqlite3.connect(tmp_path / "db.sqlite") as conn:
        row = conn.execute("SELECT text, status, text_key FROM memory_proposals WHERE proposal_id = ?",
                           (p2["proposal_id"],)).fetchone()
    assert row == ("", "dismissed", text_key("abito a torino."))
    extra["line"] = "[[ricorda: abito a  Torino.]]"
    assert _turn(client, prompt="dove? 1", sid="c2")["memory_proposal"] is None  # declined: not asked again
    assert client.delete("/api/memory", params={"confirm": "all"}).status_code == 200
    assert _turn(client, prompt="dove? 2", sid="c2")["memory_proposal"] is not None  # everything forgotten

    # accept "in every chat" for a proposal made in a project
    extra["line"] = "[[ricorda: Ho un cane.]]"
    p3 = _turn(client, prompt="cane", sid="c1")["memory_proposal"]
    item = client.post(f"/api/memory/proposals/{p3['proposal_id']}/accept", json={"scope": "all"}).json()["item"]
    assert item["project_id"] is None


def test_proposal_parsing() -> None:
    assert extract_proposal("Ciao") == ("Ciao", None)
    assert extract_proposal("Ciao\n\n[[ricorda: Sono vegetariano.]]") == ("Ciao", "Sono vegetariano.")
    assert extract_proposal("Ciao\n[[ RICORDA :  a  b ]]") == ("Ciao", "a b")
    # only a line of its own at the very end: a marker in prose or code is left alone
    inline = "Usa la sintassi `[[remember: foo]]` qui.\nFine."
    assert extract_proposal(inline) == (inline, None)
    code = "a [[ricorda: x\n```bash\nif [[ -f y ]]; then\n```"
    assert extract_proposal(code) == (code, None)
    # an answer cut off in the middle of its proposal line: the half line is dropped
    assert extract_proposal("Ciao\n\n[[ricorda: Alex prefer") == ("Ciao", None)
    # a hostile answer stays fast
    import time
    t = time.monotonic()
    extract_proposal("[[ricorda:" * 40000)
    assert time.monotonic() - t < 1.0
    assert extract_proposal("Ciao\n[[ricorda: ]]") == ("Ciao", None)
    assert extract_proposal("Ciao\n[[ricorda: " + "x" * (MEMORY_TEXT_MAX + 1) + "]]") == ("Ciao", None)


def test_the_prompt_is_capped_and_says_what_was_left_out(tmp_path: Path) -> None:
    client, _ctx, prompts, _extra = _app(tmp_path)
    _on(client)
    n = MEMORY_PROMPT_MAX // 400 + 2
    for i in range(n):
        _add(client, f"VOCE{i:02d} " + "x" * 390)
    _turn(client)
    included = sum(1 for i in range(n) if f"VOCE{i:02d}" in prompts[-1])
    assert 0 < included < n
    rows = _memory_rows(tmp_path / "db.sqlite")
    assert sum(1 for r in rows if r["status"] == "ok") == included
    assert json.loads(rows[-1]["detail"]) == {"omitted": n - included} and rows[-1]["status"] == "truncated"


def test_validation_and_owner_only_writes(tmp_path: Path) -> None:
    client, _ctx, _prompts, _extra = _app(tmp_path)
    assert client.post("/api/memory", json={"text": "   "}).status_code == 422
    assert client.post("/api/memory", json={"text": "x" * (MEMORY_TEXT_MAX + 1)}).status_code == 422
    assert client.patch("/api/memory/m_nope", json={"text": "ciao"}).status_code == 404
    mid = _add(client, "  Sono​   vegetariano.  ")
    assert client.get("/api/memory").json()["items"][0]["text"] == "Sono vegetariano."
    assert client.patch(f"/api/memory/{mid}", json={"text": ""}).status_code == 422

    # with a token: a full-scope device token reads, only the owner writes
    app = create_app(mock=True, db_path=tmp_path / "tok.sqlite", models_dir=tmp_path, bin_dir=tmp_path,
                     auth_token="owner-token", devices_path=tmp_path / "devices.json")
    tok = TestClient(app)
    _device, dev = app.state.ctx.device_tokens.add("phone", scope="full")
    owner = {"Authorization": "Bearer owner-token"}
    device = {"Authorization": f"Bearer {dev}"}
    assert tok.get("/api/memory", headers=device).status_code == 200
    assert tok.put("/api/memory/settings", json={"enabled": True}, headers=device).status_code == 403
    assert tok.post("/api/memory", json={"text": "ciao"}, headers=device).status_code == 403
    assert tok.delete("/api/memory", params={"confirm": "all"}, headers=device).status_code == 403
    assert tok.put("/api/memory/settings", json={"enabled": True}, headers=owner).status_code == 200
    assert tok.get("/api/memory").status_code == 401


def test_the_migration_is_idempotent_and_matches_the_export_columns(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "db.sqlite"
    SessionStore(db)
    mem = MemoryStore(db)
    mem.set_enabled(True)
    mid = mem.add_item("Uno.")["memory_id"]
    SessionStore(db)
    monkeypatch.setattr(SessionStore, "_fts5_available", staticmethod(lambda conn: False))
    SessionStore(db)  # the no-FTS5 path resets user_version: the step runs again and finds its work done
    monkeypatch.undo()
    SessionStore(db)
    assert [i["memory_id"] for i in mem.list_items()] == [mid] and mem.enabled() is True
    with sqlite3.connect(db) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(memory_items)")]
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    # the columns of docs/design/0.10.0.md, which the export (step 9) reads
    assert cols == ["memory_id", "text", "project_id", "origin", "created_at", "updated_at"]


def test_deleting_a_chat_drops_its_pending_proposals_but_keeps_items(tmp_path: Path) -> None:
    client, _ctx, _prompts, extra = _app(tmp_path, propose="[[ricorda: Mi chiamo Ada.]]")
    _on(client)
    p = _turn(client, sid="c1")["memory_proposal"]
    extra["line"] = "[[ricorda: Ho due gatti.]]"
    p2 = _turn(client, prompt="gatti", sid="c1")["memory_proposal"]
    client.post(f"/api/memory/proposals/{p2['proposal_id']}/accept")
    assert client.delete("/api/sessions/c1").status_code == 200
    got = client.get("/api/memory").json()
    assert got["proposals"] == [] and p["proposal_id"]
    assert [(i["text"], i["origin_title"]) for i in got["items"]] == [("Ho due gatti.", None)]


def test_deleted_memory_words_leave_past_answers_and_exports(tmp_path: Path) -> None:
    """Context used keeps that an item was used, never the words of one deleted since; "delete all" clears every
    trace, declined hashes included."""
    client, ctx, _prompts, _extra = _app(tmp_path)
    _on(client)
    mid = _add(client, "SECRET-MEMORY-CANARY abito qui.")
    _add(client, "Altro fatto da tenere.")
    _turn(client)
    assert any("SECRET-MEMORY-CANARY" in (r["excerpt"] or "") for r in _memory_rows(tmp_path / "db.sqlite"))
    assert client.delete(f"/api/memory/{mid}").status_code == 200
    rows = _memory_rows(tmp_path / "db.sqlite")
    assert rows and not any("SECRET-MEMORY-CANARY" in (r["excerpt"] or "") for r in rows)
    assert any("Altro fatto" in (r["excerpt"] or "") for r in rows)
    assert client.request("DELETE", "/api/memory", params={"confirm": "all"}).status_code in (200, 204)
    assert not any((r["excerpt"] or "") for r in _memory_rows(tmp_path / "db.sqlite"))
    with sqlite3.connect(tmp_path / "db.sqlite") as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_proposals").fetchone()[0] == 0
