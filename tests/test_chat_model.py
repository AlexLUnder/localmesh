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


def _gov_app(tmp_path: Path, *, broken_alt: bool = False):
    """A node with a main chat model and two alternates sharing the GPU slot (llm, llm-alt, llm-alt-2)."""
    log: list[str] = []
    alt_cls = BrokenTenant if broken_alt else FakeTenant
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "llm-alt": alt_cls("llm-alt", log),
               "llm-alt-2": FakeTenant("llm-alt-2", log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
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
    return client, ctx, log, used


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
