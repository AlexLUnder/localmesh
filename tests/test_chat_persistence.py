"""Chat persistence: a regeneration never loses the old answer, a turn is saved whole or not at all and a failed
save is reported, reading a chat does not change the live conversation, two devices cannot overwrite each other's
turn in one chat (issues #128, #129, #130, #133)."""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.storage.db import SessionStore

PNG = base64.b64encode(
    bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                  "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")
).decode()


def _app(tmp_path: Path):
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path)
    return TestClient(app), app.state.ctx


def _events(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for block in text.split("\n\n"):
        lines = block.splitlines()
        ev = next((ln[7:] for ln in lines if ln.startswith("event: ")), None)
        data = next((ln[6:] for ln in lines if ln.startswith("data: ")), None)
        if ev and data:
            out[ev] = json.loads(data)
    return out


def _turn(client, prompt="Ciao, come stai?", sid="s1", **extra) -> dict[str, dict]:
    r = client.post("/api/run/stream", json={"prompt": prompt, "session_id": sid, **extra})
    assert r.status_code == 200, r.text
    return _events(r.text)


def _messages(client, sid="s1") -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in client.get(f"/api/sessions/{sid}").json()["messages"]]


def test_a_failed_regeneration_keeps_the_old_answer_and_a_good_one_replaces_it(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    first = _turn(client)["done"]
    assert first["saved"] is True
    old = _messages(client)
    assert [r for r, _ in old] == ["user", "assistant"]

    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def broken(*a, **k):
        raise RuntimeError("model server went away")

    pipeline.run = broken
    ev = _turn(client, regenerate=True)
    assert "error" in ev and "done" not in ev
    assert _messages(client) == old  # nothing was deleted before a new answer existed
    assert len(ctx.memory._sessions["s1"].turns) == 1  # and the old turn is back in the context

    pipeline.run = real_run
    done = _turn(client, regenerate=True)["done"]
    assert done["saved"] is True
    session = client.get("/api/sessions/s1").json()
    assert [m["role"] for m in session["messages"]] == ["user", "assistant"]  # replaced, not appended
    assert session["messages"][1]["telemetry"]["previous_answers"] == [old[1][1]]  # the old one can come back
    assert len(ctx.memory._sessions["s1"].turns) == 1


def test_a_stopped_regeneration_keeps_the_old_answer(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    _turn(client)
    old = _messages(client)
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def cancelled(*a, cancel_event=None, **k):
        cancel_event.set()
        return real_run(*a, cancel_event=cancel_event, **k)

    pipeline.run = cancelled
    assert "cancelled" in _turn(client, regenerate=True)
    assert _messages(client) == old
    assert len(ctx.memory._sessions["s1"].turns) == 1


def test_a_failed_save_is_reported_and_leaves_no_half_turn(tmp_path) -> None:
    client, ctx = _app(tmp_path)

    def failing(*a, **k):
        raise OSError("disk full")

    ctx.store.save_turn = failing
    done = _turn(client)["done"]
    assert done["saved"] is False and "disk full" in done["save_error"]
    assert done["final_answer"]  # the answer still reaches the person
    # the question was kept when the run started (zero lost turns): it stays, its answer marked as not completed
    msgs = client.get("/api/sessions/s1").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["telemetry"]["interrupted"]["reason"] == "error"
    assert "disk full" in msgs[1]["telemetry"]["interrupted"]["error"]
    assert client.get("/api/run/status/s1").json()["saved"] is False


def test_save_turn_is_one_transaction(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    store.save_turn("s", "q1", "a1", title="q1")
    with pytest.raises(TypeError):  # fails after the old exchange was deleted inside the transaction
        store.save_turn("s", "q1", "a2", title="q1", artifacts=[{"x": object()}], replace_last=True)
    assert [(m["role"], m["content"]) for m in store.get_session("s")["messages"]] == [("user", "q1"), ("assistant", "a1")]
    store.save_turn("s", "q1", "a2", title="q1", replace_last=True)
    store.save_turn("s", "q1", "a3", title="q1", replace_last=True)
    msgs = store.get_session("s")["messages"]
    assert [m["content"] for m in msgs] == ["q1", "a3"]
    assert msgs[1]["telemetry"]["previous_answers"] == ["a1", "a2"]


def test_reading_a_chat_does_not_change_the_live_conversation(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    _turn(client)
    r = client.post("/api/upload/binary", json={"session_id": "s1", "filename": "foto.png", "content_base64": PNG})
    assert r.status_code == 200
    client.post("/api/upload", json={"session_id": "s1", "filename": "note.txt", "content": "appunti"})
    before = ctx.memory._sessions["s1"].model_copy(deep=True)
    for _ in range(2):  # e.g. the phone opens the chat while the PC is using it
        data = client.get("/api/sessions/s1").json()
    state = ctx.memory._sessions["s1"]
    assert ctx.memory.get_images("s1") == list(before.images.values()) and len(state.images) == 1
    assert len(state.turns) == len(before.turns) == 1
    assert [d["name"] for d in data["attached_files"]] == ["note.txt"]


def test_after_a_restart_reading_a_chat_restores_its_context(tmp_path) -> None:
    client, _ = _app(tmp_path)
    _turn(client)
    client.post("/api/upload", json={"session_id": "s1", "filename": "note.txt", "content": "appunti"})
    client2, ctx2 = _app(tmp_path)  # same database, empty memory
    data = client2.get("/api/sessions/s1").json()
    assert len(ctx2.memory._sessions["s1"].turns) == 1
    assert [d["name"] for d in data["attached_files"]] == ["note.txt"]


def test_one_generating_turn_per_chat_and_stop_targets_its_turn(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    running = threading.Event()
    ctx.active_runs["s1"] = {"session_id": "s1", "status": "running", "request_id": "turn-a",
                             "worker_started": True, "started_at": time.time()}
    ctx.active_cancels["s1"] = running
    r = client.post("/api/run/stream", json={"prompt": "seconda domanda", "session_id": "s1"})
    assert r.status_code == 409 and "already being generated" in r.json()["detail"]
    assert client.post("/api/run/stream", json={"prompt": "x", "session_id": "s1", "regenerate": True}).status_code == 409
    # a Stop for an older turn does not stop the one running now
    assert client.post("/api/run/cancel", json={"session_id": "s1", "request_id": "old"}).json()["cancelled"] is False
    assert not running.is_set()
    assert client.post("/api/run/cancel", json={"session_id": "s1", "request_id": "turn-a"}).json()["cancelled"] is True
    assert running.is_set()
    ctx.active_runs["s1"]["status"] = "cancelled"
    # once it is over (or stopping), the chat takes a new turn, with its own id
    r = client.post("/api/run/stream", json={"prompt": "seconda domanda", "session_id": "s1"})
    assert r.status_code == 200 and r.headers["x-request-id"]
    assert client.get("/api/run/status/s1").json()["request_id"] == r.headers["x-request-id"]
    # other chats are never blocked
    assert client.post("/api/run/stream", json={"prompt": "altro", "session_id": "s2"}).status_code == 200


def test_regenerate_never_replaces_a_media_result_or_a_newer_turn(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    _turn(client, "prima domanda")
    # a song's result arrived after the answer the person sees as last
    ctx.store.save_turn("s1", "una canzone", "🎵 Estate", title="x", telemetry={"media": {"kind": "music"}})
    before = _messages(client)
    r = client.post("/api/run/stream", json={"prompt": "prima domanda", "session_id": "s1", "regenerate": True})
    assert r.status_code == 409 and "changed" in r.json()["detail"]
    r = client.post("/api/run/stream", json={"prompt": "una canzone", "session_id": "s1", "regenerate": True})
    assert r.status_code == 409  # a media result is never regenerated as a chat answer
    assert _messages(client) == before
    assert len(ctx.memory._sessions["s1"].turns) == 1


def test_a_result_arriving_during_a_regeneration_is_kept(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    _turn(client, "prima domanda")
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def with_media_result(*a, **k):
        ctx.store.save_turn("s1", "una canzone", "🎵 Estate", title="x", telemetry={"media": {"kind": "music"}})
        return real_run(*a, **k)

    pipeline.run = with_media_result
    done = _turn(client, "prima domanda", regenerate=True)["done"]
    assert done["saved"] is True and done["replaced"] is False
    roles = [r for r, _ in _messages(client)]
    assert roles == ["user", "assistant", "user", "assistant", "user", "assistant"]  # nothing deleted


def test_reading_a_chat_with_a_lone_request_keeps_the_later_turns(tmp_path) -> None:
    client, _ = _app(tmp_path)
    store = SessionStore(tmp_path / "db.sqlite")
    store.save_turn("s1", "q1", "a1", title="q1")
    store.append_message("s1", "user", "un video che non è mai arrivato")
    store.save_turn("s1", "q2", "a2", title="q1")
    store.save_turn("s1", "q3", "a3", title="q1")
    client2, ctx2 = _app(tmp_path)
    client2.get("/api/sessions/s1")
    assert [t.user_full for t in ctx2.memory._sessions["s1"].turns] == ["q1", "q2", "q3"]


def test_a_run_whose_response_never_started_does_not_block_the_chat(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    ctx.active_runs["s1"] = {"session_id": "s1", "status": "running", "request_id": "gone",
                             "started_at": time.time() - 60}
    ctx.active_cancels["s1"] = threading.Event()
    assert client.post("/api/run/stream", json={"prompt": "ciao", "session_id": "s1"}).status_code == 200


def test_an_attachment_can_be_removed_before_sending(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    client.post("/api/upload", json={"session_id": "s1", "filename": "note.txt", "content": "appunti"})
    up = client.post("/api/upload/binary", json={"session_id": "s1", "filename": "foto.png", "content_base64": PNG})
    assert up.json()["stored_name"] == "foto.png"
    assert (tmp_path / "uploads" / "s1" / "note.txt").exists()
    assert client.post("/api/upload/remove", json={"session_id": "s1", "filename": "note.txt"}).json()["removed"] is True
    assert client.post("/api/upload/remove", json={"session_id": "s1", "filename": "foto.png"}).json()["removed"] is True
    assert ctx.memory.document_names("s1") == [] and ctx.memory.get_images("s1") == []
    # gone from disk too: after a restart the chat does not bring it back
    assert not (tmp_path / "uploads" / "s1" / "note.txt").exists()
    # a name that is not attached (or tries to leave the folder) removes nothing
    r = client.post("/api/upload/remove", json={"session_id": "s1", "filename": "../db.sqlite"})
    assert r.status_code == 200 and r.json()["removed"] is False
    assert (tmp_path / "db.sqlite").exists()
    assert client.post("/api/upload/remove", json={"session_id": "nope", "filename": "x.txt"}).json()["removed"] is False
    assert "nope" not in ctx.memory._sessions
