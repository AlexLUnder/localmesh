"""The chat's own model (#149): stored per chat, used for that chat's requests only (through the GPU governor tenant
of the chosen model), never the node default; Auto always available; a model that is gone or cannot load falls
back to Auto with a notice in the answer. Fake GPU tenants and the mock backend: no real GPU."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.runtime.external import parse_external_specs
from localmesh.runtime.gpu_governor import GpuGovernor
from localmesh.storage.db import SessionStore

from test_gpu_governor import FakeTenant


class BrokenTenant(FakeTenant):
    """An alternate model whose server never comes up."""

    def prepare(self) -> None:
        self.log.append(f"prepare {self.name}")
        raise RuntimeError("the server did not start")


def _events(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for block in text.split("\n\n"):
        lines = block.splitlines()
        ev = next((ln[7:] for ln in lines if ln.startswith("event: ")), None)
        data = next((ln[6:] for ln in lines if ln.startswith("data: ")), None)
        if ev and data:
            out[ev] = json.loads(data)
    return out


def _gov_app(tmp_path: Path, *, broken_alt: bool = False, realistic: bool = False):
    """A node with a main chat model and two alternates sharing the GPU slot (llm, llm-alt, llm-alt-2).

    `realistic`: the governor's real turn rules (the main model keeps the card 120 s after a switch back while chats
    keep coming, 45 s of quiet), on a node idle for a while: a needless switch back to the main model would show up
    in the log and as a wait of tens of seconds."""
    log: list[str] = []
    alt_cls = BrokenTenant if broken_alt else FakeTenant
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "llm-alt": alt_cls("llm-alt", log),
               "llm-alt-2": FakeTenant("llm-alt-2", log)}
    timing = {"min_default_s": 120.0, "quiet_s": 45.0} if realistic else {"min_default_s": 0, "quiet_s": 0}
    gov = GpuGovernor(tenants, "llm", log=lambda m: None, background=False, **timing)
    if realistic:
        gov.turn_started -= 1000  # the node has been idle: the first switch may happen at once
        gov.last_used = {n: t - 1000 for n, t in gov.last_used.items()}
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path, governor=gov)
    client, ctx = TestClient(app), app.state.ctx
    ctx.external_map.update(parse_external_specs(
        ["qwen4-35b-a3b=http://127.0.0.1:9", "qwen4-abliterated=http://127.0.0.1:8", "qwen4-cyber=http://127.0.0.1:7"],
        ctx.registry))
    for model_id, tenant in (("qwen4-abliterated", "llm-alt"), ("qwen4-cyber", "llm-alt-2")):
        fname = ctx.registry.get(model_id).filename
        ctx.alt_filenames.add(fname)
        ctx.alt_tenant_of[fname] = tenant
    used: list[str] = []
    pool = ctx.state["pool"]
    real_generate = pool.backend.generate

    def recording_generate(model, *a, **k):
        used.append(model.id)
        return real_generate(model, *a, **k)

    pool.backend.generate = recording_generate
    ctx.test_gov = gov
    return client, ctx, log, used


def _switches(log: list[str]) -> list[str]:
    return [e for e in log if e.startswith("prepare ")]


def _turn(client, sid: str, prompt: str = "ciao, come stai?", **extra) -> dict[str, dict]:
    r = client.post("/api/run/stream", json={"prompt": prompt, "session_id": sid, **extra})
    assert r.status_code == 200, r.text
    return _events(r.text)


def test_migration_adds_model_pref_to_an_old_database(tmp_path) -> None:
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE sessions (session_id TEXT PRIMARY KEY, title TEXT NOT NULL, profile TEXT NOT NULL DEFAULT 'general',
            compacted_turns INTEGER NOT NULL DEFAULT 0, compacted_summary TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, telemetry_json TEXT NOT NULL DEFAULT '{}', artifacts_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL);
        INSERT INTO sessions VALUES ('old', 'Old chat', 'general', 0, '', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO messages (session_id, role, content, created_at) VALUES ('old', 'user', 'hi', '2026-01-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()
    store = SessionStore(db)
    assert store.get_session("old")["model_pref"] is None  # an old chat is on Auto
    assert store.list_sessions()[0]["model_pref"] is None
    assert store.update_session("old", model_pref="some-model")["model_pref"] == "some-model"
    SessionStore(db)  # opening it again is harmless
    assert store.get_model_pref("old") == "some-model"
    assert store.update_session("old", title="Renamed")["model_pref"] == "some-model"  # left alone when not given
    assert store.update_session("old", model_pref=None)["model_pref"] is None


def test_chat_models_list_every_variant_and_auto_is_not_the_node_default(tmp_path) -> None:
    client, ctx, _log, _used = _gov_app(tmp_path)
    models = client.get("/api/system").json()["chat_models"]
    assert [m["id"] for m in models] == ["qwen4-35b-a3b", "qwen4-abliterated", "qwen4-cyber"]
    assert [m["tenant"] for m in models] == ["llm", "llm-alt", "llm-alt-2"]
    assert all(m["node"] for m in models) and [m["default"] for m in models] == [True, False, False]


def test_patch_validates_the_model_pref(tmp_path) -> None:
    client, _ctx, _log, _used = _gov_app(tmp_path)
    _turn(client, "s1")
    assert client.get("/api/sessions/s1").json()["model_pref"] is None  # a new chat starts on Auto
    r = client.patch("/api/sessions/s1", json={"model_pref": "qwen4-cyber"})
    assert r.status_code == 200 and r.json()["session"]["model_pref"] == "qwen4-cyber"
    assert client.get("/api/sessions/s1").json()["model_pref"] == "qwen4-cyber"
    assert next(s for s in client.get("/api/sessions").json()["sessions"] if s["session_id"] == "s1")["model_pref"] == "qwen4-cyber"
    assert client.patch("/api/sessions/s1", json={"model_pref": "not-a-model"}).status_code == 422
    assert client.patch("/api/sessions/s1", json={"title": "Renamed"}).json()["session"]["model_pref"] == "qwen4-cyber"
    assert client.patch("/api/sessions/s1", json={"model_pref": None}).json()["session"]["model_pref"] is None
    assert client.patch("/api/sessions/s1", json={"model_pref": "auto"}).json()["session"]["model_pref"] is None
    assert client.patch("/api/sessions/nope", json={"model_pref": "qwen4-cyber"}).status_code == 404


def test_a_chat_uses_its_model_without_changing_the_node_default(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path)
    ev = _turn(client, "a", model_pref="qwen4-abliterated")
    assert set(used) == {"qwen4-abliterated"} and "prepare llm-alt" in log  # through the alternate's GPU tenant
    assert ev["done"]["model"]["pref"] == "qwen4-abliterated" and ev["done"]["model"]["fallback"] is False
    assert ev["done"]["model"]["notice"] == ""
    assert client.get("/api/sessions/a").json()["model_pref"] == "qwen4-abliterated"  # stored with the first turn
    # the node default did not move: the API and Settings still say "main"
    assert ctx.alt_default["on"] is False and client.get("/api/gpu").json()["variant"]["default"] == "main"
    main = ctx.registry.get("qwen4-35b-a3b-coder")
    assert ctx._resolve_direct_model("qwen4-35b-a3b", False).filename == main.filename  # what /v1 gets
    assert ctx.state["pool"].substitute(main, False) is main  # outside a chat run nothing is substituted
    # another chat on Auto gets the node default
    used.clear()
    ev = _turn(client, "b", prompt="un'altra domanda")
    assert used and "qwen4-abliterated" not in used and ev["done"]["model"] is None
    # a second chat may pick another alternate: each request swaps to its own tenant
    used.clear()
    _turn(client, "c", prompt="terza domanda", model_pref="qwen4-cyber")
    assert set(used) == {"qwen4-cyber"} and log[-1] == "prepare llm-alt-2"


def test_the_chat_without_model_pref_in_the_request_uses_the_saved_one(tmp_path) -> None:
    client, _ctx, log, used = _gov_app(tmp_path)
    _turn(client, "a")
    assert client.patch("/api/sessions/a", json={"model_pref": "qwen4-cyber"}).status_code == 200
    used.clear()
    _turn(client, "a", prompt="seconda domanda")  # e.g. the voice mode: the request names no model
    assert set(used) == {"qwen4-cyber"}


def test_regenerate_keeps_the_chat_model(tmp_path) -> None:
    client, _ctx, log, used = _gov_app(tmp_path)
    _turn(client, "a", prompt="prima domanda", model_pref="qwen4-abliterated")
    used.clear()
    ev = _turn(client, "a", prompt="prima domanda", regenerate=True)  # no model_pref: the saved one
    assert set(used) == {"qwen4-abliterated"} and ev["done"]["replaced"] is True
    assert ev["done"]["model"]["pref"] == "qwen4-abliterated"
    used.clear()
    _turn(client, "a", prompt="prima domanda", regenerate=True, model_pref="qwen4-abliterated")  # as the web app sends it
    assert set(used) == {"qwen4-abliterated"}
    assert client.get("/api/sessions/a").json()["model_pref"] == "qwen4-abliterated"


def test_a_model_that_is_gone_falls_back_to_auto_with_a_notice(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path)
    _turn(client, "a", model_pref="qwen4-cyber")
    cyber = ctx.registry.get("qwen4-cyber").filename
    ctx.alt_filenames.discard(cyber)  # the owner removed it from the node's configuration
    ctx.alt_tenant_of.pop(cyber, None)
    used.clear()
    ev = _turn(client, "a", prompt="seconda domanda")
    info = ev["done"]["model"]
    assert info["fallback"] is True and "not available" in info["notice"] and "qwen4-cyber" not in used
    saved = client.get("/api/sessions/a").json()["messages"][-1]["telemetry"]
    assert saved["model"]["fallback"] is True and info["notice"] in saved["notices"]  # visible when reopened too
    assert client.get("/api/sessions/a").json()["model_pref"] == "qwen4-cyber"  # the choice is kept for when it is back


def test_a_model_that_cannot_load_falls_back_to_auto_with_a_notice(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path, broken_alt=True)
    ev = _turn(client, "a", model_pref="qwen4-abliterated")
    info = ev["done"]["model"]
    assert "prepare llm-alt" in log and "qwen4-abliterated" not in used and used  # tried, then Auto answered
    assert info["fallback"] is True and "could not be loaded" in info["notice"] and "did not start" in info["notice"]
    assert ctx.alt_default["on"] is False


def test_an_unknown_model_in_the_request_is_not_stored(tmp_path) -> None:
    client, _ctx, _log, used = _gov_app(tmp_path)
    ev = _turn(client, "a", model_pref="bogus-model")
    assert ev["done"]["model"]["fallback"] is True and "bogus-model" not in used
    assert client.get("/api/sessions/a").json()["model_pref"] is None


def test_a_node_without_alternates_offers_its_one_model(tmp_path) -> None:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path)
    client = TestClient(app)
    models = client.get("/api/system").json()["chat_models"]
    assert len(models) == 1 and models[0]["default"] is True and models[0]["tenant"] is None
    ev = _turn(client, "a", model_pref=models[0]["id"])
    assert ev["done"]["model"]["fallback"] is False
    assert client.get("/api/sessions/a").json()["model_pref"] == models[0]["id"]


def test_one_gpu_switch_per_message_with_real_turn_rules(tmp_path) -> None:
    """The chosen model's tenant is taken once and kept for the whole run: no llm-alt -> llm -> llm-alt between
    steps or messages (each would restart a server on a real GPU)."""
    import time

    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    for i in range(3):
        t0 = time.time()
        _turn(client, "a", prompt=f"domanda {i}", model_pref="qwen4-abliterated")
        assert time.time() - t0 < 10, "a message waited for the main model's turn"
        assert set(used) == {"qwen4-abliterated"}
        assert _switches(log) == (["prepare llm-alt"] if i == 0 else []), log
        log.clear()
        used.clear()
    # several steps and the router model in one message: still one switch at most, the router never swapped
    client.patch("/api/sessions/a", json={"model_pref": "qwen4-cyber"})
    ev = _turn(client, "a", prompt="scrivi una funzione python e poi spiegala", use_router_model=True)
    assert _switches(log) == ["prepare llm-alt-2"], log
    assert any("router" in m for m in used) and {m for m in used if "router" not in m} == {"qwen4-cyber"}
    assert len(ev["done"]["plan_steps"]) >= 1
    gov = ctx.test_gov
    assert all(v == 0 for v in gov.active.values())  # the run's lease is given back


def test_the_node_default_alternate_switches_once_per_message(tmp_path) -> None:
    """With the alternate model as the node default, steps on the main chat model go to it without bringing the
    main model back before each step."""
    import time

    from localmesh.registry.catalog import SpecialistRole

    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    main = ctx.registry.get("qwen4-35b-a3b-writer")
    pick = ctx.registry.select_best_model
    ctx.registry.select_best_model = lambda role, *a, **k: main if role != SpecialistRole.ROUTER else pick(role, *a, **k)
    ctx.alt_default["on"] = True
    for i in range(3):
        t0 = time.time()
        _turn(client, "a", prompt=f"scrivi una funzione python e poi spiegala {i}", use_router_model=True)
        assert time.time() - t0 < 10
        assert {m for m in used if "router" not in m} == {"qwen4-abliterated"}
        assert _switches(log) == (["prepare llm-alt"] if i == 0 else []), log
        log.clear()
        used.clear()


def test_steps_name_the_model_that_really_answered(tmp_path) -> None:
    client, _ctx, _log, used = _gov_app(tmp_path)
    r = client.post("/api/run/stream", json={"prompt": "ciao, come stai?", "session_id": "a",
                                              "model_pref": "qwen4-abliterated"})
    starts = [json.loads(b.split("data: ", 1)[1]) for b in r.text.split("\n\n") if "event: step_start" in b]
    assert starts and starts[-1]["model_id"] == "qwen4-abliterated"
    ev = _events(r.text)
    assert ev["step_done"]["model_id"] == "qwen4-abliterated"
    assert ev["done"]["model"]["used"] == ["qwen4-abliterated"] == list(dict.fromkeys(used))


def test_a_failed_load_cools_down_instead_of_retrying_every_message(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path, broken_alt=True)
    ev = _turn(client, "a", model_pref="qwen4-abliterated")
    assert log.count("prepare llm-alt") == 1 and ev["done"]["model"]["fallback"] is True
    log.clear()
    for i in range(2):
        ev = _turn(client, "a", prompt=f"ancora {i}", model_pref="qwen4-abliterated")
        assert log == [], "the main model was stopped again for a model that just failed"
        assert ev["done"]["model"]["fallback"] is True and "could not be loaded" in ev["done"]["model"]["notice"]
        assert "qwen4-abliterated" not in used
    assert client.get("/api/sessions/a").json()["model_pref"] == "qwen4-abliterated"  # kept for when it works


def test_the_fallback_notice_reaches_a_failed_answer(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path, broken_alt=True)

    def failing(model, *a, **k):
        raise RuntimeError("the model server crashed")

    ctx.state["pool"].backend.generate = failing
    ev = _turn(client, "a", model_pref="qwen4-abliterated")
    assert "error" in ev and "could not be loaded" in ev["error"]["model"]["notice"]


def test_the_stream_never_overwrites_an_existing_chats_model(tmp_path) -> None:
    client, _ctx, _log, used = _gov_app(tmp_path)
    _turn(client, "a")
    client.patch("/api/sessions/a", json={"model_pref": "qwen4-cyber"})
    used.clear()
    _turn(client, "a", prompt="da un dispositivo rimasto indietro", model_pref=None)  # a stale device on Auto
    assert client.get("/api/sessions/a").json()["model_pref"] == "qwen4-cyber"
    assert "qwen4-cyber" not in used  # that request itself ran as its device asked


def test_patch_ids_are_trimmed_and_case_insensitive(tmp_path) -> None:
    client, _ctx, _log, _used = _gov_app(tmp_path)
    _turn(client, "a")
    r = client.patch("/api/sessions/a", json={"model_pref": " Qwen4-Cyber "})
    assert r.status_code == 200 and r.json()["session"]["model_pref"] == "qwen4-cyber"
    assert client.patch("/api/sessions/a", json={"model_pref": " AUTO "}).json()["session"]["model_pref"] is None


# ---- the run-long lease never deadlocks (re-check of the review): images, a drain, two chats, Stop, a time limit ----

def _main_answers_every_role(ctx) -> None:
    """As on a real GPU node: the main Qwen4 server answers every role (the router stays the small local one)."""
    reg = ctx.registry
    orig = reg.select_best_model

    def pick(role, profile, prefer_available=True):
        if role.value in ("reasoner", "coder", "writer", "vision"):
            return reg.get(f"qwen4-35b-a3b-{role.value}")
        return orig(role, profile, prefer_available=prefer_available)

    reg.select_best_model = pick


def _turn_bounded(client, sid: str, limit_s: float = 15.0, **kw) -> dict:
    """A turn in a thread: it must end (answer, error or cancelled) within `limit_s`."""
    import threading

    out: dict = {}

    def go():
        r = client.post("/api/run/stream", json={"session_id": sid, "prompt": kw.pop("prompt", "ciao"), **kw})
        out["status"] = r.status_code
        out["ev"] = _events(r.text)

    th = threading.Thread(target=go, daemon=True)
    th.start()
    th.join(limit_s)
    assert not th.is_alive(), f"the turn in {sid} did not end within {limit_s} s"
    return out


IMG = "data:image/png;base64,iVBORw0KGgo="


def test_an_alt_chat_with_an_image_never_deadlocks_the_gpu(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    _main_answers_every_role(ctx)
    ctx.memory.add_image("img", "cat.png", IMG)
    for i in range(2):
        out = _turn_bounded(client, "img", prompt=f"cosa vedi {i}?", model_pref="qwen4-abliterated",
                            roles=["vision", "writer"])
        assert "done" in out["ev"], out
        # one model for the whole message (no switch back and forth inside it), said in the answer
        assert {m for m in used if "router" not in m} <= {"qwen4-35b-a3b-vision", "qwen4-35b-a3b-writer"}
        assert _switches(log) == [], log
        info = out["ev"]["done"]["model"]
        assert info["fallback"] is True and "cannot read images" in info["notice"]
        used.clear()
    # a text message in the same chat without a vision step uses the chosen model again
    out = _turn_bounded(client, "img", prompt="e adesso?", model_pref="qwen4-abliterated", roles=["writer"])
    assert set(used) == {"qwen4-abliterated"} and out["ev"]["done"]["model"]["fallback"] is False
    used.clear()
    gov = ctx.test_gov
    assert all(v == 0 for v in gov.active.values()) and all(v == 0 for v in gov.waiting.values())
    assert "done" in _turn_bounded(client, "other", prompt="ciao")["ev"]  # the rest of the node goes on


def test_the_run_lease_is_not_drained_by_its_own_steps(tmp_path) -> None:
    """After max_turn_s with another tenant waiting, the run's own steps do not queue behind its own lease."""
    import threading
    import time

    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    _main_answers_every_role(ctx)
    gov = ctx.test_gov
    _turn(client, "a", prompt="primo", model_pref="qwen4-abliterated")
    gov.turn_started -= 400  # the alternate has had the card for longer than max_turn_s
    pool = ctx.state["pool"]
    inner = pool.backend.generate
    first = threading.Event()

    def slow(model, *a, **k):
        if not first.is_set():
            first.set()
            time.sleep(1.0)
        return inner(model, *a, **k)

    pool.backend.generate = slow
    other: dict = {}

    def waiter():  # e.g. an IDE request, FLUX, a video
        first.wait()
        gov.acquire("llm", timeout_s=10)
        other["ok"] = True
        gov.release("llm")

    threading.Thread(target=waiter, daemon=True).start()
    out = _turn_bounded(client, "a", limit_s=8, prompt="secondo", model_pref="qwen4-abliterated",
                        roles=["reasoner", "coder", "writer"])
    assert "done" in out["ev"] and {m for m in used if "router" not in m} == {"qwen4-abliterated"}
    time.sleep(1.0)
    assert other.get("ok"), "the other tenant never got the card"


def test_two_chats_on_different_models_both_finish(tmp_path) -> None:
    import threading
    import time

    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    _main_answers_every_role(ctx)
    pool = ctx.state["pool"]
    inner = pool.backend.generate

    def slow(model, *a, **k):
        time.sleep(0.3)
        return inner(model, *a, **k)

    pool.backend.generate = slow
    res: dict = {}
    a = threading.Thread(target=lambda: res.setdefault("alt", _turn_bounded(
        client, "A", limit_s=20, prompt="x", model_pref="qwen4-abliterated", roles=["reasoner", "coder", "writer"])))
    b = threading.Thread(target=lambda: (time.sleep(0.2), res.setdefault("auto", _turn_bounded(
        client, "B", limit_s=20, prompt="y", roles=["reasoner", "coder", "writer"]))))
    a.start()
    b.start()
    a.join(25)
    b.join(25)
    assert "done" in res["alt"]["ev"] and "done" in res["auto"]["ev"]
    assert len(_switches(log)) <= 2  # to the alternate once, back to the main model once


def test_stop_ends_a_chat_waiting_for_the_gpu(tmp_path) -> None:
    import threading
    import time

    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    _main_answers_every_role(ctx)
    gov = ctx.test_gov
    gov.acquire("llm")  # another job keeps the main model working
    try:
        res: dict = {}
        th = threading.Thread(target=lambda: res.setdefault("out", _turn_bounded(
            client, "a", limit_s=20, prompt="ciao", model_pref="qwen4-abliterated")), daemon=True)
        th.start()
        time.sleep(1.5)
        assert "out" not in res  # waiting for its turn
        client.post("/api/run/cancel", json={"session_id": "a"})
        th.join(8)
        assert not th.is_alive() and "cancelled" in res["out"]["ev"], res
        assert gov.waiting["llm-alt"] == 0 and ctx._load_failures == {}
    finally:
        gov.release("llm")


def test_a_chat_waits_for_the_gpu_only_up_to_a_limit(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    _main_answers_every_role(ctx)
    gov = ctx.test_gov
    ctx._chat_gpu_wait["s"] = 1.0
    gov.acquire("llm")
    try:
        out = _turn_bounded(client, "a", limit_s=10, prompt="ciao", model_pref="qwen4-abliterated")
        assert "did not become free" in out["ev"]["error"]["message"], out
        assert ctx._load_failures == {}  # a busy GPU is not the model's fault
    finally:
        gov.release("llm")


def test_a_previous_holder_that_does_not_stop_is_not_blamed_on_the_chosen_model(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    _main_answers_every_role(ctx)
    llm = ctx.test_gov.tenants["llm"]
    real_release = llm.release
    calls = {"n": 0}

    def flaky_release():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("the main model did not stop within 90 s")
        real_release()

    llm.release = flaky_release
    ev = _turn(client, "a", prompt="q0", model_pref="qwen4-abliterated")
    notice = ev["done"]["model"]["notice"]
    assert ev["done"]["model"]["fallback"] is True and "did not stop" in notice and "Abliterated" not in notice
    assert ctx._load_failures == {}
    used.clear()
    ev = _turn(client, "a", prompt="q1", model_pref="qwen4-abliterated")  # no cool-down: tried again, works
    assert ev["done"]["model"]["fallback"] is False and set(used) == {"qwen4-abliterated"}


def test_the_cool_down_ends_when_the_model_loads(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path)
    alt = ctx.test_gov.tenants["llm-alt"]
    real_prepare = alt.prepare
    calls = {"n": 0}

    def once_broken():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("the server did not start")
        real_prepare()

    alt.prepare = once_broken
    assert _turn(client, "a", model_pref="qwen4-abliterated")["done"]["model"]["fallback"] is True
    assert ctx._load_failures
    gate = ctx._GovernorGate()
    abl = ctx.registry.get("qwen4-abliterated")
    assert gate.acquire(abl)  # e.g. an API client names it, and it starts fine now
    gate.release(abl.id)
    assert ctx._load_failures == {}
    used.clear()
    assert _turn(client, "a", prompt="di nuovo", model_pref="qwen4-abliterated")["done"]["model"]["fallback"] is False
    assert set(used) == {"qwen4-abliterated"}


def test_node_default_alternate_with_an_image_brings_the_model_that_runs_the_step(tmp_path) -> None:
    import time

    client, ctx, log, used = _gov_app(tmp_path, realistic=True)
    _main_answers_every_role(ctx)
    ctx.alt_default["on"] = True
    ctx.memory.add_image("img", "cat.png", IMG)
    for i in range(2):
        t0 = time.time()
        out = _turn_bounded(client, "img", prompt=f"cosa vedi {i}?", roles=["vision"])
        assert "done" in out["ev"] and time.time() - t0 < 10
        assert _switches(log) == [] and used == ["qwen4-35b-a3b-vision"], (log, used)
        used.clear()


def test_an_api_image_request_keeps_the_main_model_with_the_alternate_as_node_default(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path)
    ctx.alt_default["on"] = True
    gov = ctx.test_gov
    assert ctx._gpu_turn("qwen4-35b-a3b", True) is None
    assert gov.holder == "llm" and _switches(log) == []  # no switch to the alternate (no vision) and back
    with gov.lease("llm-alt"):  # the alternate answered someone meanwhile
        pass
    log.clear()
    assert ctx._gpu_turn("qwen4-35b-a3b", True) is None
    assert gov.holder == "llm" and _switches(log) == ["prepare llm"]  # one switch, to the model that reads it


def test_a_model_whose_weights_do_not_load_falls_back_to_auto_and_cools_down(tmp_path) -> None:
    client, ctx, log, used = _gov_app(tmp_path)
    pool = ctx.state["pool"]
    real_load = pool.backend.load
    tried: list[str] = []

    def load(model, profile):
        if model.id.startswith("qwen4-abliterated"):
            tried.append(model.id)
            raise RuntimeError("alt server not reachable after start")
        return real_load(model, profile)

    pool.backend.load = load
    ev = _turn(client, "a", prompt="ciao", model_pref="qwen4-abliterated")
    info = ev["done"]["model"]
    assert info["fallback"] is True and "could not be loaded" in info["notice"] and "not reachable" in info["notice"]
    assert used and "qwen4-abliterated" not in used and ctx._load_failures
    assert all(v == 0 for v in ctx.test_gov.active.values())
    tried.clear()
    ev = _turn(client, "a", prompt="ancora", model_pref="qwen4-abliterated")  # cool-down: not tried again
    assert tried == [] and ev["done"]["model"]["fallback"] is True


def test_the_run_lease_ends_after_the_last_generation(tmp_path) -> None:
    """Tests of a generated app, fixes and tools run without keeping the GPU from others."""
    client, ctx, log, used = _gov_app(tmp_path)
    gov = ctx.test_gov
    seen: list[dict] = []

    def smoke(html: str):
        seen.append(dict(gov.active))
        return None

    ctx.state["pipeline"].html_smoke_test = smoke
    ev = _turn(client, "a", prompt="Crea un gioco snake in HTML", model_pref="qwen4-abliterated", roles=["coder"])
    assert "done" in ev and set(used) == {"qwen4-abliterated"}
    assert seen and seen[0]["llm-alt"] == 0, seen


def test_a_new_chats_model_choice_stays_when_its_first_answer_does_not_complete(tmp_path) -> None:
    client, ctx, _log, _used = _gov_app(tmp_path)

    def broken(*a, **k):
        raise RuntimeError("model server went away")

    real_run, ctx.state["pipeline"].run = ctx.state["pipeline"].run, broken
    assert "error" in _turn(client, "n1", model_pref="qwen4-cyber")
    ctx.state["pipeline"].run = real_run
    assert client.get("/api/sessions/n1").json()["model_pref"] == "qwen4-cyber"  # the chip shows it after a reload
    assert "done" in _turn(client, "n1")  # Retry: the chat's model is used and kept
    assert client.get("/api/sessions/n1").json()["model_pref"] == "qwen4-cyber"
