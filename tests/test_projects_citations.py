"""Projects, step 7 (#153, 0.10.0): what the citation UI reads. A chat's history says which answers have saved
context and which excerpts each one cited; the Context used endpoint says whether each saved excerpt still matches
its source (unchanged, changed, removed) and whether the web search was used. The demo backend cites the excerpts
it was given, plus a number that was never given."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.storage.knowledge import KnowledgeBase, public_source_ref


def _client(tmp_path: Path) -> tuple[TestClient, object]:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m", bin_dir=tmp_path / "b")
    return TestClient(app), app.state.ctx


def _done(client, prompt, sid, **extra) -> dict:
    r = client.post("/api/run/stream", json={"prompt": prompt, "session_id": sid, **extra})
    assert r.status_code == 200, r.text
    for block in r.text.split("\n\n"):
        if "event: done" in block:
            return json.loads(next(ln[6:] for ln in block.splitlines() if ln.startswith("data: ")))
    raise AssertionError(r.text)


def _project(client) -> str:
    return client.post("/api/projects", json={"name": "Cucina nuova"}).json()["project"]["project_id"]


def _upload(client, pid, name, data: bytes) -> dict:
    r = client.post(f"/api/projects/{pid}/sources", files=[("file", (name, data, "application/octet-stream"))])
    assert r.status_code == 200, r.text
    return r.json()["sources"][0]


def _excerpts(client, sid, mid) -> list[dict]:
    r = client.get(f"/api/sessions/{sid}/messages/{mid}/context")
    assert r.status_code == 200, r.text
    return [row for row in r.json()["rows"] if row["kind"] == "kb" and row["cite_n"] is not None]


def test_history_lists_each_answers_sources_like_the_done_event(tmp_path) -> None:
    client, _ctx = _client(tmp_path)
    pid = _project(client)
    _upload(client, pid, "preventivo.txt", b"Il piano in quarzo costa 2.340 euro, posa inclusa.")
    _upload(client, pid, "note.md", b"Voglio il bordo del piano in quarzo arrotondato.")
    done = _done(client, "quanto costa il piano in quarzo?", "c1", project_id=pid)
    assert done["has_context"] is True and done["context"]["excerpts"] == 2
    # the demo answer cites the given numbers and a stray [7] the web app must leave as text
    assert "[1]" in done["final_answer"] and "[2]" in done["final_answer"] and "[7]" in done["final_answer"]

    msgs = client.get("/api/sessions/c1").json()["messages"]
    user, answer = msgs
    assert user["has_context"] is False and user["context"] is None
    assert answer["id"] == done["message_id"] and answer["has_context"] is True
    assert answer["context"]["status"] == "ok" and answer["context"]["scope"] == "project"
    assert answer["context"]["citations"] == done["context"]["citations"]
    assert "2.340" not in json.dumps(answer)  # the excerpt text is read only when the excerpt is opened
    assert client.get("/api/run/status/c1").json()["has_context"] is True


def test_an_answer_with_no_context_says_so(tmp_path) -> None:
    client, _ctx = _client(tmp_path)
    done = _done(client, "ciao", "plain")
    assert done["has_context"] is False and done["context"] is None
    answer = client.get("/api/sessions/plain").json()["messages"][-1]
    assert answer["has_context"] is False and answer["context"] is None
    assert "[7]" not in done["final_answer"]  # no excerpts: the demo cites nothing


def test_unreadable_outcome_is_in_the_history(tmp_path) -> None:
    client, _ctx = _client(tmp_path)
    pid = _project(client)
    _upload(client, pid, "vuoto.txt", b"   ")  # no text: unreadable
    _done(client, "garanzia del forno?", "c1", project_id=pid)
    answer = client.get("/api/sessions/c1").json()["messages"][-1]
    assert answer["context"]["status"] == "unreadable" and answer["context"]["unreadable"] == ["vuoto.txt"]


def test_an_unchanged_upload_then_a_replaced_one_then_a_removed_one(tmp_path) -> None:
    client, _ctx = _client(tmp_path)
    pid = _project(client)
    first = _upload(client, pid, "preventivo.txt", b"Il piano in quarzo costa 2.340 euro.")
    done = _done(client, "quanto costa il piano in quarzo?", "c1", project_id=pid)
    mid = done["message_id"]
    assert [e["current"] for e in _excerpts(client, "c1", mid)] == ["unchanged"]

    # "Replace": a newer version with the same name, the old one removed
    second = _upload(client, pid, "preventivo.txt", b"Il piano in quarzo costa 2.900 euro.")
    client.delete(f"/api/projects/{pid}/sources/{first['source_ref']}")
    (row,) = _excerpts(client, "c1", mid)
    assert row["current"] == "changed"
    assert row["excerpt"] == "Il piano in quarzo costa 2.340 euro."  # the saved excerpt, never a fresh search

    client.delete(f"/api/projects/{pid}/sources/{second['source_ref']}")
    assert [e["current"] for e in _excerpts(client, "c1", mid)] == ["removed"]


def test_a_folder_file_that_changed_or_went_away(tmp_path) -> None:
    client, ctx = _client(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    f = docs / "manuale.txt"
    f.write_text("Per riavviare la caldaia tieni premuto reset.", encoding="utf-8")
    ctx.kb.index_folder(docs)
    done = _done(client, "come riavvio la caldaia?", "free", use_kb=True)
    mid = done["message_id"]
    assert [e["current"] for e in _excerpts(client, "free", mid)] == ["unchanged"]

    f.write_text("Per riavviare la caldaia spegni e riaccendi.", encoding="utf-8")
    ctx.kb.index_folder(docs)
    assert [e["current"] for e in _excerpts(client, "free", mid)] == ["changed"]

    f.unlink()
    ctx.kb.index_folder(docs)
    assert [e["current"] for e in _excerpts(client, "free", mid)] == ["removed"]


def test_excerpt_state_of_a_file_indexed_on_its_own_never_needs_its_path(tmp_path) -> None:
    kb = KnowledgeBase(db_path=tmp_path / "kb.db")
    f = tmp_path / "nota.txt"
    f.write_text("La nota sul forno a vapore.", encoding="utf-8")
    kb.index_file(f)
    e = kb.format_context("forno vapore").excerpts[0]
    assert e.ref == public_source_ref(str(f.resolve()))
    assert kb.excerpt_state(e.ref, e.chunk_index, e.content_hash) == "unchanged"
    assert kb.excerpt_state(e.ref, e.chunk_index, "0" * 64) == "changed"
    assert kb.excerpt_state("file:0000000000000000", 0, e.content_hash) == "removed"


def test_the_web_search_is_recorded_with_the_answer(tmp_path, monkeypatch) -> None:
    import localmesh.chat_stream as chat_stream

    monkeypatch.setattr(chat_stream, "web_search_context", lambda *_a, **_k: "WEB SEARCH: no results.")
    client, _ctx = _client(tmp_path)
    done = _done(client, "meteo domani?", "w1", web_search=True)
    data = client.get(f"/api/sessions/w1/messages/{done['message_id']}/context").json()
    assert data["web_search"] is True and data["rows"] == []
    done = _done(client, "e dopodomani?", "w1")
    assert client.get(f"/api/sessions/w1/messages/{done['message_id']}/context").json()["web_search"] is False
