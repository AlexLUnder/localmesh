"""Integrity, zero lost turns: a question is kept from the moment its run starts. A run cut by a restart, a crash,
Stop or an error leaves the question and an answer marked as interrupted (with the text written so far when the
server still had it); a completed run leaves exactly one question and one answer, as before; sending the same
question again replaces the interrupted exchange, never duplicating it."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.storage.db import SessionStore, is_interrupted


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


def _turn(client, prompt="Quanto fa 2+2?", sid="s1", **extra) -> dict[str, dict]:
    r = client.post("/api/run/stream", json={"prompt": prompt, "session_id": sid, **extra})
    assert r.status_code == 200, r.text
    return _events(r.text)


def _messages(client, sid="s1") -> list[dict]:
    return client.get(f"/api/sessions/{sid}").json()["messages"]


def _hold_run(ctx, text="Half an ans"):
    """The pipeline writes some text, then waits until released (a long answer the server is still writing)."""
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run
    started, release = threading.Event(), threading.Event()

    def held(*a, on_token=None, cancel_event=None, **k):
        from localmesh.registry.catalog import SpecialistRole

        for piece in (text[:4], text[4:]):
            on_token(0, 1, SpecialistRole.WRITER, piece)
        started.set()
        while not release.is_set() and not (cancel_event is not None and cancel_event.is_set()):
            time.sleep(0.02)
        return real_run(*a, on_token=on_token, cancel_event=cancel_event, **k)

    pipeline.run = held
    return started, release, real_run


def test_a_run_cut_by_a_restart_keeps_the_question_and_an_interrupted_mark(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    started, release, real_run = _hold_run(ctx)
    th = threading.Thread(target=lambda: client.post("/api/run/stream", json={"prompt": "Long question",
                                                                              "session_id": "s1"}), daemon=True)
    th.start()
    assert started.wait(10)

    # while it is written: the chat already holds the question, and its answer is the live one (not interrupted)
    live = _messages(client)
    assert [(m["role"], m["content"]) for m in live] == [("user", "Long question"), ("assistant", "")]
    assert live[1]["in_progress"] is True and live[0]["in_progress"] is False

    # a hard kill: the process is gone, nothing more is written. Another LocalMesh opening the same data sees the
    # question and the mark (written when the run started), and the startup sweep shows the job as interrupted.
    ctx.job_log.close()  # the killed process's instance lock is gone
    client2, _ctx2 = _app(tmp_path)
    after = _messages(client2)
    assert [(m["role"], m["content"]) for m in after] == [("user", "Long question"), ("assistant", "")]
    assert after[1]["telemetry"]["interrupted"]["reason"] == "restart" and after[1]["in_progress"] is False
    run_id = ctx.active_runs["s1"]["id"]
    assert _ctx2.job_log.get(run_id)["state"] == "interrupted"
    # an interrupted exchange is not context for the next answer: the model never answered it
    assert not _ctx2.memory.has_history("s1")

    # a normal stop: LocalMesh keeps the text written so far before it exits
    ctx.active_runs["s1"]["interrupt_turn"]("restart")
    kept = _messages(client2)
    assert kept[1]["content"] == "Half an ans" and kept[1]["telemetry"]["interrupted"]["reason"] == "restart"

    # the cut run cannot overwrite the mark later on (its answer would be saved as a new turn, never lost)
    release.set()
    th.join(10)
    ctx.state["pipeline"].run = real_run


def test_shutting_down_marks_the_answers_being_written(tmp_path) -> None:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path)
    ctx = app.state.ctx
    started, release, _real = _hold_run(ctx, "Written so far")
    with TestClient(app) as client:  # the lifespan runs: leaving the block is LocalMesh stopping
        th = threading.Thread(target=lambda: client.post("/api/run/stream", json={"prompt": "Q", "session_id": "s1"}),
                              daemon=True)
        th.start()
        assert started.wait(10)
    msgs = SessionStore(tmp_path / "db.sqlite").get_session("s1")["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "Q"), ("assistant", "Written so far")]
    assert msgs[1]["telemetry"]["interrupted"]["reason"] == "restart"
    release.set()
    th.join(10)


def test_a_completed_run_stores_exactly_one_question_and_one_answer(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    done = _turn(client)["done"]
    assert done["saved"] is True
    msgs = _messages(client)
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "Quanto fa 2+2?"), ("assistant", done["final_answer"])]
    assert done["message_id"] == msgs[1]["id"]
    assert not is_interrupted(msgs[1]["telemetry"]) and "run_id" not in msgs[1]["telemetry"]
    assert msgs[0]["telemetry"] == {}
    # the same rows as a turn saved whole at its end (what every earlier version stored)
    ref = SessionStore(tmp_path / "ref.sqlite")
    ref.save_turn("r", "Quanto fa 2+2?", done["final_answer"], title="Quanto fa 2+2?",
                  telemetry=msgs[1]["telemetry"], artifacts=msgs[1]["artifacts"])
    ref_msgs = ref.get_session("r")["messages"]
    assert [(m["role"], m["content"], m["telemetry"], m["artifacts"]) for m in ref_msgs] == \
        [(m["role"], m["content"], m["telemetry"], m["artifacts"]) for m in msgs]
    session = client.get("/api/sessions/s1").json()
    assert session["title"] == "Quanto fa 2+2?"
    assert len(ctx.memory._sessions["s1"].turns) == 1
    _turn(client, "E 3+3?")
    assert [m["role"] for m in _messages(client)] == ["user", "assistant", "user", "assistant"]


def test_a_retry_replaces_the_interrupted_exchange(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    _turn(client, "Prima domanda")
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def broken(*a, **k):
        raise RuntimeError("model server went away")

    pipeline.run = broken
    ev = _turn(client, "Seconda domanda")
    assert "error" in ev
    msgs = _messages(client)
    assert [(m["role"], m["content"]) for m in msgs][2:] == [("user", "Seconda domanda"), ("assistant", "")]
    assert msgs[3]["telemetry"]["interrupted"] == {"reason": "error", "error": "model server went away"}

    pipeline.run = real_run
    done = _turn(client, "Seconda domanda")["done"]  # Retry / Resend / Enter: the same question again
    msgs = _messages(client)
    assert [m["content"] for m in msgs if m["role"] == "user"] == ["Prima domanda", "Seconda domanda"]
    assert msgs[-1]["content"] == done["final_answer"] and not is_interrupted(msgs[-1]["telemetry"])
    assert len(msgs) == 4

    # a different question after an interruption keeps the interrupted exchange (it is the chat's history)
    pipeline.run = broken
    _turn(client, "Terza domanda")
    pipeline.run = real_run
    _turn(client, "Altra cosa")
    assert [m["content"] for m in _messages(client) if m["role"] == "user"] == [
        "Prima domanda", "Seconda domanda", "Terza domanda", "Altra cosa"]


def test_stop_keeps_the_question_and_the_text_written_so_far(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def stopped(*a, on_token=None, cancel_event=None, **k):
        from localmesh.registry.catalog import SpecialistRole

        on_token(0, 1, SpecialistRole.WRITER, "Fin qui")
        cancel_event.set()
        return real_run(*a, on_token=lambda *x: None, cancel_event=cancel_event, **k)

    pipeline.run = stopped
    assert "cancelled" in _turn(client, "Domanda fermata")
    msgs = _messages(client)
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "Domanda fermata"), ("assistant", "Fin qui")]
    assert msgs[1]["telemetry"]["interrupted"] == {"reason": "cancelled"}
    assert not ctx.memory.has_history("s1")  # a stopped answer is not context

    pipeline.run = real_run
    _turn(client, "Domanda fermata")  # Retry
    msgs = _messages(client)
    assert [m["role"] for m in msgs] == ["user", "assistant"] and not is_interrupted(msgs[1]["telemetry"])


def test_regenerate_writes_nothing_before_its_answer(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    _turn(client)
    old = [(m["role"], m["content"]) for m in _messages(client)]
    pipeline = ctx.state["pipeline"]

    def broken(*a, **k):
        raise RuntimeError("boom")

    real_run, pipeline.run = pipeline.run, broken
    assert "error" in _turn(client, regenerate=True)
    assert [(m["role"], m["content"]) for m in _messages(client)] == old  # no second question, no mark
    pipeline.run = real_run


def test_regenerating_an_interrupted_answer_does_not_keep_it_as_a_previous_answer(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    pending = store.begin_turn("s", "q", run_id="r1", title="q")
    store.mark_interrupted(pending, "cancelled", partial="mezza")
    store.save_turn("s", "q", "intera", title="q", replace_last=True)
    msgs = store.get_session("s")["messages"]
    assert [m["content"] for m in msgs] == ["q", "intera"] and "previous_answers" not in msgs[1]["telemetry"]


def test_a_mark_is_only_changed_by_its_own_run(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    first = store.begin_turn("s", "q", run_id="r1", title="q")
    second = store.begin_turn("s", "q", run_id="r2", title="q")  # a retry took the first one's place
    assert store.mark_interrupted(first, "cancelled", partial="late") is False
    # the first run finishing late is saved as a turn of its own (never lost), the retry's mark is untouched
    store.save_turn("s", "q", "late answer", title="q", pending=first)
    msgs = store.get_session("s")["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "q"), ("assistant", ""), ("user", "q"),
                                                         ("assistant", "late answer")]
    assert msgs[1]["telemetry"]["run_id"] == "r2"
    assert store.mark_interrupted(second, "error", error="x") is True


def test_a_project_chat_is_created_in_its_project_when_the_run_starts(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    pid = ctx.store.create_project("Casa")["project_id"]
    pending = ctx.store.begin_turn("p1", "q", run_id="r", title="q", project_id=pid)
    assert pending["created"] is True
    assert ctx.store.session_project("p1") == pid
    ctx.store.save_turn("p1", "q", "a", title="q", pending=pending, model_pref=None)
    msgs = ctx.store.get_session("p1")["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "q"), ("assistant", "a")]


def test_the_text_kept_with_a_stopped_answer_is_cleaned_as_a_saved_answer(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    ctx.personal_memory.set_enabled(True)
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def stopped(*a, on_token=None, cancel_event=None, **k):
        from localmesh.registry.catalog import SpecialistRole

        on_token(0, 1, SpecialistRole.WRITER, "Risposta parziale\n[[ricorda: il mio ca")
        cancel_event.set()
        return real_run(*a, on_token=lambda *x: None, cancel_event=cancel_event, **k)

    pipeline.run = stopped
    assert "cancelled" in _turn(client, "Domanda")
    assert _messages(client)[1]["content"] == "Risposta parziale"  # the proposal marker is never saved


def test_an_answer_completing_as_localmesh_stops_lands_in_its_mark(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    pending = store.begin_turn("s", "q", run_id="r1", title="q")
    assert store.mark_interrupted(pending, "restart", partial="so far") is True  # the stop marked it first
    store.save_turn("s", "q", "the whole answer", title="q", pending=pending)
    msgs = store.get_session("s")["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "q"), ("assistant", "the whole answer")]
    assert not is_interrupted(msgs[1]["telemetry"])


def _drain(events) -> dict[str, dict]:
    return _events("".join(events))


def test_a_voice_early_answer_dropped_mid_sentence_leaves_nothing_in_the_chat(tmp_path) -> None:
    """The voice mode starts an answer at a pause (provisional) and drops it when the person goes on talking: the
    half sentence must not stay in the chat as a question with a stopped answer before the real turn."""
    from localmesh.api_models import StreamRunRequest

    client, ctx = _app(tmp_path)
    started, release, real_run = _hold_run(ctx)
    req = StreamRunRequest(prompt="what is the", session_id="v1", roles=["writer"])
    events, cancel = ctx._run_stream(req, provisional=True)
    out: dict = {}
    th = threading.Thread(target=lambda: out.update(_drain(events)), daemon=True)
    th.start()
    assert started.wait(10)
    s = ctx.store.get_session("v1")
    assert not (s and s["messages"])  # nothing is written while the early answer runs
    cancel.set()  # the person went on talking: drop_answer -> abort -> cancel
    th.join(10)
    assert "cancelled" in out
    s = ctx.store.get_session("v1")
    assert not (s and s["messages"])
    ctx.state["pipeline"].run = real_run
    # the real turn, on the whole sentence: the chat holds exactly that exchange
    done = _drain(ctx._run_stream(StreamRunRequest(prompt="what is the capital of Italy", session_id="v1",
                                                   roles=["writer"]))[0])["done"]
    msgs = _messages(client, "v1")
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "what is the capital of Italy"),
                                                         ("assistant", done["final_answer"])]


def test_a_voice_early_answer_adopted_as_the_answer_is_saved_once(tmp_path) -> None:
    from localmesh.api_models import StreamRunRequest

    client, ctx = _app(tmp_path)
    req = StreamRunRequest(prompt="ciao come stai", session_id="v2", roles=["writer"])
    done = _drain(ctx._run_stream(req, provisional=True)[0])["done"]
    assert done["saved"] is True
    msgs = _messages(client, "v2")
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "ciao come stai"), ("assistant", done["final_answer"])]
    assert not is_interrupted(msgs[1]["telemetry"])


def test_begin_turn_keeps_the_model_choice_of_the_chat_it_creates(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    pending = store.begin_turn("s", "q", run_id="r1", title="q", model_pref="some-model")
    store.mark_interrupted(pending, "error", error="boom")
    assert store.get_model_pref("s") == "some-model"  # the first run never completed: the choice stays
    store.begin_turn("s", "q", run_id="r2", title="q", model_pref="other")  # an existing chat: PATCH changes it
    assert store.get_model_pref("s") == "some-model"
    pending = store.begin_turn("t", "q", run_id="r3", title="q")  # not given: Auto, and save_turn may still set it
    store.save_turn("t", "q", "a", title="q", pending=pending, model_pref="m")
    assert store.get_model_pref("t") == "m"


def test_a_variant_made_while_an_answer_is_written_leaves_its_mark_out(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    store.save_turn("s", "first", "answer", title="first")
    pending = store.begin_turn("s", "second", run_id="live", title="second")
    out = store.create_variant("s")
    msgs = store.get_session(out["session_id"])["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "first"), ("assistant", "answer"),
                                                         ("user", "second")]
    # once the run is over (here: stopped), a mark is an interrupted answer, and a variant copies it as such
    store.mark_interrupted(pending, "cancelled", partial="mez")
    msgs = store.get_session(store.create_variant("s")["session_id"])["messages"]
    assert msgs[-1]["content"] == "mez" and msgs[-1]["telemetry"]["interrupted"]["reason"] == "cancelled"


def test_an_export_made_while_an_answer_is_written_leaves_its_mark_out(tmp_path) -> None:
    from localmesh.storage.export import Exporter, ExportOptions, Scope

    store = SessionStore(tmp_path / "db.sqlite")
    store.save_turn("s", "first", "answer", title="first")
    pending = store.begin_turn("s", "second", run_id="live", title="second")
    exporter = Exporter(store, projects_root=tmp_path / "projects", out_dir=tmp_path / "exports")
    rows = exporter._collect(Scope("all"), ExportOptions())["messages"]
    assert [(m["role"], m["content"]) for m in rows] == [("user", "first"), ("assistant", "answer"), ("user", "second")]
    store.save_turn("s", "second", "done", title="second", pending=pending)
    rows = exporter._collect(Scope("all"), ExportOptions())["messages"]
    assert [m["content"] for m in rows] == ["first", "answer", "second", "done"]


def test_a_retry_keeps_the_text_the_interrupted_answer_had_written(tmp_path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    first = store.begin_turn("s", "q", run_id="r1", title="q")
    store.mark_interrupted(first, "cancelled", partial="Fin qui")
    second = store.begin_turn("s", "q", run_id="r2", title="q")  # Retry
    store.mark_interrupted(second, "error", partial="", error="x")  # interrupted again: the kept text stays
    third = store.begin_turn("s", "q", run_id="r3", title="q")
    store.save_turn("s", "q", "intera", title="q", pending=third)
    msgs = store.get_session("s")["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "q"), ("assistant", "intera")]
    assert msgs[1]["telemetry"]["previous_answers"] == ["Fin qui"]  # an empty attempt adds nothing
    # through the route: a stopped answer's words, then Retry
    client, ctx = _app(tmp_path / "app")
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def stopped(*a, on_token=None, cancel_event=None, **k):
        from localmesh.registry.catalog import SpecialistRole

        on_token(0, 1, SpecialistRole.WRITER, "Parziale")
        cancel_event.set()
        return real_run(*a, on_token=lambda *x: None, cancel_event=cancel_event, **k)

    pipeline.run = stopped
    _turn(client, "Domanda")
    pipeline.run = real_run
    done = _turn(client, "Domanda")["done"]
    msgs = _messages(client)
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["content"] == done["final_answer"]
    assert msgs[1]["telemetry"]["previous_answers"] == ["Parziale"]


def test_rewinding_an_interrupted_exchange_keeps_the_previous_turn_as_context(tmp_path) -> None:
    client, ctx = _app(tmp_path)
    _turn(client, "Prima domanda")
    assert len(ctx.memory._sessions["s1"].turns) == 1

    def broken(*a, **k):
        raise RuntimeError("boom")

    real_run, ctx.state["pipeline"].run = ctx.state["pipeline"].run, broken
    _turn(client, "Seconda domanda")
    ctx.state["pipeline"].run = real_run
    assert len(ctx.memory._sessions["s1"].turns) == 1  # the failed answer was never context
    r = client.post("/api/session/rewind", json={"session_id": "s1"})
    assert r.status_code == 200 and r.json()["removed_messages"] == 2
    # read before any GET of the chat (which refills an empty context from the store)
    assert len(ctx.memory._sessions["s1"].turns) == 1  # the complete turn before it is still context
    assert [m["role"] for m in _messages(client)] == ["user", "assistant"]
    # a complete last exchange is rewound as before: from the chat and from the context
    client.post("/api/session/rewind", json={"session_id": "s1"})
    assert _messages(client) == [] and not ctx.memory.has_history("s1")
