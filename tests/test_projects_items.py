"""Items and variants of a project (#152, step 4): media and Canvas made in a project chat are derived (they follow
the chat), anything else is filed with "Add to project", agent results are kept in sessions.db (they survive a
restart), and a variant links to its original without depending on it."""

from __future__ import annotations

import threading
import time
from datetime import timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.devices import DeviceTokens
from localmesh.runtime.gpu_governor import GpuGovernor
from localmesh.storage.db import SessionStore


class _Tenant:
    def __init__(self, name: str, loaded: bool = False) -> None:
        self.name, self.loaded = name, loaded

    def is_loaded(self) -> bool:
        return self.loaded

    def busy(self) -> bool:
        return False

    def release(self) -> None:
        self.loaded = False

    def prepare(self) -> None:
        self.loaded = True


class _Music(_Tenant):
    model = "acestep-v15-xl-turbo"

    def __init__(self) -> None:
        super().__init__("music")

    def generate_song(self, body):
        return b"ID3\x04fake-mp3", "audio/mpeg"

    def cancel(self):
        pass


def _music_app(tmp_path: Path):
    gov = GpuGovernor({"llm": _Tenant("llm", loaded=True), "music": _Music()}, "llm", min_default_s=0, quiet_s=0,
                      log=lambda m: None, background=False)
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov)
    app.state.ctx.music_writer = lambda p: {"title": "Estate", "caption": "pop", "lyrics": "[Instrumental]"}
    return app


def _until(cond, timeout: float = 8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = cond()
        if v:
            return v
        time.sleep(0.02)
    return cond()


def _media_refs(client: TestClient, pid: str) -> list[str]:
    r = client.get(f"/api/projects/{pid}/items", params={"kind": "media"})
    assert r.status_code == 200, r.text
    return [i["ref"] for i in r.json()["items"]]


def test_media_made_in_a_project_chat_appears_in_it_and_follows_the_chat(tmp_path: Path) -> None:
    client = TestClient(_music_app(tmp_path))
    pid = client.post("/api/projects", json={"name": "Canzoni"}).json()["project"]["project_id"]
    other = client.post("/api/projects", json={"name": "Altro"}).json()["project"]["project_id"]
    r = client.post("/api/music", json={"prompt": "una canzone", "session_id": "song1", "project_id": pid})
    assert r.status_code == 200, r.text
    mid = r.json()["id"]
    assert _until(lambda: client.get(f"/api/music/{mid}").json()["status"] == "completed")
    lib = client.get(f"/api/library/{mid}").json()
    assert lib["session_id"] == "song1" and lib["project_id"] == pid and lib["projects"] == []
    # derived: no row was written, the library item is found through its chat
    assert client.app.state.ctx.store.list_project_items(pid) == []
    items = client.get(f"/api/projects/{pid}/items", params={"kind": "media"}).json()
    assert items["total"] == 1 and items["items"][0]["derived"] is True and items["items"][0]["item"]["kind"] == "music"
    assert _media_refs(client, other) == []
    # moving the chat moves its media
    assert client.patch("/api/sessions/song1", json={"project_id": other}).status_code == 200
    assert _media_refs(client, pid) == [] and _media_refs(client, other) == [mid]
    client.patch("/api/sessions/song1", json={"project_id": None})
    assert _media_refs(client, other) == []


def test_add_to_project_files_an_item_made_elsewhere_and_delete_unfiles_it(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    ctx = client.app.state.ctx
    item = ctx.library.add("image", "a red boat", {"image.png": b"\x89PNG fake"})
    pid = client.post("/api/projects", json={"name": "Barche"}).json()["project"]["project_id"]
    assert _media_refs(client, pid) == []
    r = client.post(f"/api/projects/{pid}/items", json={"kind": "media", "ref": item["id"]})
    assert r.status_code == 200, r.text
    again = client.post(f"/api/projects/{pid}/items", json={"kind": "media", "ref": item["id"]})
    assert again.json()["item"]["item_ref"] == r.json()["item"]["item_ref"]  # filing twice is one filing
    listed = client.get(f"/api/projects/{pid}/items", params={"kind": "media"}).json()["items"]
    assert [(i["ref"], i["derived"]) for i in listed] == [(item["id"], False)]
    assert client.get(f"/api/library/{item['id']}").json()["projects"] == [pid]
    # unknown items, kinds and projects
    assert client.post(f"/api/projects/{pid}/items", json={"kind": "media", "ref": "image_nope1234"}).status_code == 404
    assert client.post(f"/api/projects/{pid}/items", json={"kind": "x", "ref": item["id"]}).status_code == 422
    assert client.post("/api/projects/p_ffffffffffffffff/items",
                       json={"kind": "media", "ref": item["id"]}).status_code == 404
    assert client.get(f"/api/projects/{pid}/items", params={"kind": "nope"}).status_code == 422
    # unfile
    ref = listed[0]["item_ref"]
    assert client.delete(f"/api/projects/{pid}/items/{ref}").status_code == 200
    assert _media_refs(client, pid) == [] and ctx.library.get(item["id"]) is not None
    # deleting the library item removes its filings (foreign keys are off: by hand)
    client.post(f"/api/projects/{pid}/items", json={"kind": "media", "ref": item["id"]})
    assert client.delete(f"/api/library/{item['id']}").status_code == 200
    assert ctx.store.list_project_items(pid) == []
    # deleting the project removes its filings
    item2 = ctx.library.add("image", "a blue boat", {"image.png": b"\x89PNG fake"})
    client.post(f"/api/projects/{pid}/items", json={"kind": "media", "ref": item2["id"]})
    client.delete(f"/api/projects/{pid}")
    with ctx.store._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM project_items").fetchone()[0] == 0


def test_canvas_work_is_derived_from_the_project_chats(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    pid = store.create_project("Tabelle")["project_id"]
    art = [{"id": "a1", "title": "Tabella costi", "kind": "csv", "content": "a,b", "filename": "costi.csv"}]
    store.save_turn("c1", "fai una tabella", "ecco", title="Costi", artifacts=art, project_id=pid)
    store.save_turn("c2", "altro", "ecco", title="Fuori", artifacts=[{**art[0], "title": "Fuori"}])
    entries = store.project_canvas(pid)
    assert [(e["title"], e["session_id"]) for e in entries] == [("Tabella costi", "c1")]
    # a Canvas made outside, filed explicitly; regenerate (message delete) unfiles it
    outside = store.list_sessions(10)
    assert outside
    with store._connect() as conn:
        mid = conn.execute("SELECT id FROM messages WHERE session_id = 'c2' AND role = 'assistant'").fetchone()[0]
    store.add_project_item(pid, "canvas", f"{mid}:0", title="Fuori")
    assert store.canvas_by_refs([f"{mid}:0"])[f"{mid}:0"]["title"] == "Fuori"
    store.remove_last_exchange("c2")
    assert store.list_project_items(pid, "canvas") == []
    # deleting the chat drops its filed Canvas items too
    store.save_turn("c3", "x", "y", title="T", artifacts=art)
    with store._connect() as conn:
        mid3 = conn.execute("SELECT id FROM messages WHERE session_id = 'c3' AND role = 'assistant'").fetchone()[0]
    store.add_project_item(pid, "canvas", f"{mid3}:0")
    store.delete_session("c3")
    assert store.list_project_items(pid, "canvas") == []


def test_the_canvas_api_lists_derived_and_filed_work(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    store = client.app.state.ctx.store
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["project_id"]
    art = [{"id": "a1", "title": "Grafico", "kind": "svg", "content": "<svg/>", "filename": "g.svg"}]
    store.save_turn("k1", "q", "a", title="K", artifacts=art, project_id=pid)
    store.save_turn("k2", "q", "a", title="Fuori", artifacts=art)
    with store._connect() as conn:
        mid = conn.execute("SELECT id FROM messages WHERE session_id = 'k2' AND role = 'assistant'").fetchone()[0]
    assert client.post(f"/api/projects/{pid}/items", json={"kind": "canvas", "ref": f"{mid}:0"}).status_code == 200
    assert client.post(f"/api/projects/{pid}/items", json={"kind": "canvas", "ref": f"{mid}:5"}).status_code == 404
    items = client.get(f"/api/projects/{pid}/items", params={"kind": "canvas"}).json()["items"]
    assert sorted((i["session_id"], i["derived"]) for i in items) == [("k1", True), ("k2", False)]


# -- agent results ------------------------------------------------------------------------------------------
def _agent_chat():
    calls = iter([
        [{"id": "1", "type": "function", "function": {"name": "write_file",
                                                       "arguments": '{"path": "a.py", "content": "a = agent\\n"}'}}],
        [{"id": "2", "type": "function", "function": {"name": "finish", "arguments": '{"summary": "changed a"}'}}],
    ])

    def chat(messages, tools):
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": next(calls)}}]}
    return chat


def _project_folder(tmp_path: Path) -> Path:
    proj = tmp_path / "code"
    proj.mkdir()
    (proj / "a.py").write_text("a = 1\n")
    return proj


def test_an_agent_result_is_filed_in_its_project_and_survives_a_restart(tmp_path: Path) -> None:
    folder = _project_folder(tmp_path)
    kw = dict(mock=True, db_path=tmp_path / "db.sqlite", workspaces_dir=tmp_path / "ws")
    client = TestClient(create_app(agent_chat=_agent_chat(), **kw))
    pid = client.post("/api/projects", json={"name": "Script"}).json()["project"]["project_id"]
    r = client.post("/api/agent/runs", json={"folder": str(folder), "task": "change a", "project_id": pid})
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]
    assert r.json()["project_id"] == pid

    def filed():
        items = client.get(f"/api/projects/{pid}/items", params={"kind": "agent"}).json()["items"]
        return items if items else None

    items = _until(filed)
    assert items and items[0]["ref"] == run_id and items[0]["data"]["summary"] == "changed a"
    assert items[0]["data"]["changed"] == [{"path": "a.py", "kind": "modified"}]
    assert "a = agent" in items[0]["data"]["diff"]
    assert client.post(f"/api/agent/runs/{run_id}/apply").status_code == 200
    # a restart: the run itself is gone (it lived in memory), the result filed in the project is not
    client2 = TestClient(create_app(agent_chat=_agent_chat(), **kw))
    assert client2.get(f"/api/agent/runs/{run_id}").status_code == 404
    kept = client2.get(f"/api/projects/{pid}/items", params={"kind": "agent"}).json()["items"]
    assert [i["ref"] for i in kept] == [run_id]
    assert kept[0]["data"]["status"] == "applied" and "a = agent" in kept[0]["data"]["diff"]


def test_a_run_started_elsewhere_can_be_filed_once_it_stops(tmp_path: Path) -> None:
    folder = _project_folder(tmp_path)
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", workspaces_dir=tmp_path / "ws",
                                   agent_chat=_agent_chat()))
    pid = client.post("/api/projects", json={"name": "Script"}).json()["project"]["project_id"]
    run_id = client.post("/api/agent/runs", json={"folder": str(folder), "task": "x"}).json()["id"]
    assert _until(lambda: client.get(f"/api/agent/runs/{run_id}").json()["status"] == "done")
    assert client.get(f"/api/projects/{pid}/items", params={"kind": "agent"}).json()["items"] == []
    r = client.post(f"/api/projects/{pid}/items", json={"kind": "agent", "ref": run_id})
    assert r.status_code == 200, r.text
    assert client.post(f"/api/projects/{pid}/items", json={"kind": "agent", "ref": "nope"}).status_code == 404
    # an unknown or archived project is refused at the start
    assert client.post("/api/agent/runs", json={"folder": str(folder), "task": "x",
                                                "project_id": "p_ffffffffffffffff"}).status_code == 404


# -- variants -----------------------------------------------------------------------------------------------
def test_a_variant_links_to_its_original_and_outlives_it(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    store = client.app.state.ctx.store
    pid = client.post("/api/projects", json={"name": "Cucina"}).json()["project"]["project_id"]
    store.save_session_file("orig", "note.txt", "misure")
    store.save_turn("orig", "prima", "uno", title="Piano", project_id=pid,
                    context=[{"kind": "instructions", "excerpt": "Sii breve."}])
    store.save_turn("orig", "seconda", "due", title="Piano")
    msgs = client.get("/api/sessions/orig").json()["messages"]
    assert all(isinstance(m["id"], int) for m in msgs)
    # up to the first answer
    r = client.post("/api/sessions/orig/variant", json={"up_to_message_id": msgs[1]["id"]})
    assert r.status_code == 200, r.text
    v = r.json()["session"]
    assert v["variant_of"] == "orig" and v["project_id"] == pid and v["title"] == "Piano (variant)"
    data = client.get(f"/api/sessions/{v['session_id']}").json()
    assert [m["content"] for m in data["messages"]] == ["prima", "uno"]
    assert data["variant_of"] == "orig" and data["variant_of_title"] == "Piano"
    assert store.get_message_context(data["messages"][1]["id"])[0]["excerpt"] == "Sii breve."
    assert store.load_session_files(v["session_id"]) == {"note.txt": "misure"}
    listed = client.get("/api/sessions", params={"project": pid}).json()["sessions"]
    assert {s["session_id"]: s["variant_of"] for s in listed}[v["session_id"]] == "orig"
    # the whole chat, with a title from the page
    full = client.post("/api/sessions/orig/variant", json={"title": "Piano (variante)"}).json()["session"]
    assert full["title"] == "Piano (variante)" and full["message_count"] == 4
    # bad requests
    assert client.post("/api/sessions/nope/variant", json={}).status_code == 404
    other = client.get(f"/api/sessions/{full['session_id']}").json()["messages"][0]["id"]
    assert client.post("/api/sessions/orig/variant", json={"up_to_message_id": other}).status_code == 422
    # deleting the original keeps the variant, which says the original is gone
    assert client.delete("/api/sessions/orig").status_code == 200
    data = client.get(f"/api/sessions/{v['session_id']}").json()
    assert [m["content"] for m in data["messages"]] == ["prima", "uno"]
    assert data["variant_of"] == "orig" and data["variant_of_title"] is None
    assert store.get_message_context(data["messages"][1]["id"])  # its own copy of the context


def test_the_items_schema_is_additive_and_idempotent(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "db.sqlite"
    store = SessionStore(db)
    pid = store.create_project("P")["project_id"]
    store.add_project_item(pid, "agent", "r1", title="t", data={"summary": "s"})
    # the no-FTS5 path sets user_version back to 0: the next opens must find the work done and change nothing
    monkeypatch.setattr(SessionStore, "_fts5_available", staticmethod(lambda conn: False))
    SessionStore(db)
    monkeypatch.undo()
    again = SessionStore(db)
    assert [i["ref"] for i in again.list_project_items(pid)] == ["r1"]
    with again._connect() as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()]
    assert cols.count("variant_of") == 1


def test_two_openers_racing_add_the_items_schema_once(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    errors: list = []

    def open_it() -> None:
        try:
            SessionStore(db)
        except Exception as exc:  # pragma: no cover - the failure being guarded against
            errors.append(exc)

    threads = [threading.Thread(target=open_it) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


# -- access -------------------------------------------------------------------------------------------------
def test_peer_and_api_tokens_are_refused_on_the_new_routes(tmp_path: Path) -> None:
    devices = DeviceTokens(tmp_path / "devices.json")
    _, phone = devices.add("Phone")
    _, game = devices.add("Game", "api")
    _, peer = devices.add("peer box", "peer")
    c = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m",
                              bin_dir=tmp_path / "b", auth_token="owner-secret", devices_path=tmp_path / "devices.json"))

    def h(t: str) -> dict:
        return {"Authorization": f"Bearer {t}"}

    pid = c.post("/api/projects", json={"name": "P"}, headers=h("owner-secret")).json()["project"]["project_id"]
    c.app.state.ctx.store.save_turn("s1", "q", "a", title="t")
    item = c.app.state.ctx.library.add("image", "boat", {"image.png": b"x"})
    calls = (
        ("get", f"/api/projects/{pid}/items?kind=media", None),
        ("get", f"/api/projects/{pid}/items?kind=agent", None),
        ("post", f"/api/projects/{pid}/items", {"kind": "media", "ref": item["id"]}),
        ("delete", f"/api/projects/{pid}/items/pi_0000000000000000", None),
        ("post", "/api/sessions/s1/variant", {}),
    )
    for token in (game, peer):
        for method, path, body in calls:
            kw = {"json": body} if body is not None else {}
            assert getattr(c, method)(path, headers=h(token), **kw).status_code == 403, (token, method, path)
    # a full-scope device sees the media, the owner files and makes variants
    assert c.get(f"/api/projects/{pid}/items?kind=media", headers=h(phone)).status_code == 200
    assert c.post(f"/api/projects/{pid}/items", json={"kind": "media", "ref": item["id"]},
                  headers=h("owner-secret")).status_code == 200
    assert c.post("/api/sessions/s1/variant", json={}, headers=h("owner-secret")).status_code == 200


@pytest.mark.parametrize("kind", ["media", "canvas", "agent"])
def test_an_empty_project_lists_nothing(tmp_path: Path, kind: str) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    pid = client.post("/api/projects", json={"name": "Vuoto"}).json()["project"]["project_id"]
    body = client.get(f"/api/projects/{pid}/items", params={"kind": kind}).json()
    assert body == {"items": [], "total": 0, "next_offset": None}


# -- review of #189 ------------------------------------------------------------------------------------------
def _variant_rows(store: SessionStore, original: str) -> list[str]:
    with store._connect() as conn:
        return [r[0] for r in conn.execute("SELECT session_id FROM sessions WHERE variant_of = ?", (original,))]


def _upload_dirs(store: SessionStore) -> set[str]:
    return {d.name for d in store.uploads_dir.iterdir()} if store.uploads_dir.is_dir() else set()


def test_a_variant_whose_copy_fails_leaves_nothing_and_a_retry_makes_one(tmp_path: Path, monkeypatch) -> None:
    import errno
    import shutil

    import localmesh.storage.db as db_mod

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    store = client.app.state.ctx.store
    store.save_session_file("s1", "a.txt", "x")
    store.save_session_file("s1", "b.txt", "y")
    store.save_turn("s1", "hi", "hello", title="T")
    before = _upload_dirs(store)
    calls = {"n": 0}
    real_copy = shutil.copy2

    def full_disk(src, dst, *a, **kw):  # the first file goes, the second finds the disk full
        calls["n"] += 1
        if calls["n"] > 1:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_copy(src, dst, *a, **kw)

    monkeypatch.setattr(db_mod.shutil, "copy2", full_disk)
    r = client.post("/api/sessions/s1/variant", json={})
    assert r.status_code == 507, r.text
    assert _variant_rows(store, "s1") == [] and _upload_dirs(store) == before
    # the rows failing after the copy: the copied files go too
    monkeypatch.setattr(db_mod.shutil, "copy2", real_copy)

    def broken_insert(*a, **kw):
        raise OSError(errno.EIO, "disk I/O error")

    monkeypatch.setattr(store, "_insert_variant", broken_insert)
    assert client.post("/api/sessions/s1/variant", json={}).status_code == 500  # not a full disk: no 507
    assert _variant_rows(store, "s1") == [] and _upload_dirs(store) == before
    monkeypatch.undo()
    # the rename failing after the rows: the rows go too
    real_replace = Path.replace

    def broken_replace(self, target):
        if self.name.startswith(".variant-tmp-"):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", broken_replace)
    assert client.post("/api/sessions/s1/variant", json={}).status_code == 507
    assert _variant_rows(store, "s1") == [] and _upload_dirs(store) == before
    monkeypatch.undo()
    # a retry makes exactly one variant, with every file
    r = client.post("/api/sessions/s1/variant", json={})
    assert r.status_code == 200, r.text
    vid = r.json()["session"]["session_id"]
    assert _variant_rows(store, "s1") == [vid]
    assert store.load_session_files(vid) == {"a.txt": "x", "b.txt": "y"}
    assert not [d for d in _upload_dirs(store) if d.startswith(".variant-tmp-")]


def test_a_variant_refuses_attachments_over_the_limit(tmp_path: Path, monkeypatch) -> None:
    import localmesh.storage.db as db_mod

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    store = client.app.state.ctx.store
    store.save_session_file("s1", "big.txt", "x" * 2000)
    store.save_turn("s1", "hi", "hello", title="T")
    before = _upload_dirs(store)
    assert db_mod.VARIANT_MAX_BYTES == 200 * 1024 * 1024
    monkeypatch.setattr(db_mod, "VARIANT_MAX_BYTES", 1000)
    r = client.post("/api/sessions/s1/variant", json={})
    assert r.status_code == 413 and "too large" in r.json()["detail"]
    assert _variant_rows(store, "s1") == [] and _upload_dirs(store) == before
    monkeypatch.setattr(db_mod, "VARIANT_MAX_BYTES", 5000)
    assert client.post("/api/sessions/s1/variant", json={}).status_code == 200


def test_a_cut_variant_copies_only_what_was_attached_up_to_the_cut(tmp_path: Path) -> None:
    import os
    from datetime import datetime

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    store = client.app.state.ctx.store
    store.save_turn("s1", "prima", "uno", title="T")
    store.save_turn("s1", "seconda", "due", title="T")
    msgs = client.get("/api/sessions/s1").json()["messages"]
    cut = datetime.strptime(msgs[1]["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    early = store.save_session_file("s1", "early.txt", "a")
    late = store.save_session_file("s1", "late.txt", "b")
    os.utime(early, (cut - 30, cut - 30))
    os.utime(late, (cut + 30, cut + 30))
    v = client.post("/api/sessions/s1/variant", json={"up_to_message_id": msgs[1]["id"]}).json()["session"]
    assert store.load_session_files(v["session_id"]) == {"early.txt": "a"}
    whole = client.post("/api/sessions/s1/variant", json={}).json()["session"]
    assert set(store.load_session_files(whole["session_id"])) == {"early.txt", "late.txt"}


def test_a_variant_of_a_chat_in_an_archived_project_gets_no_project(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    store = client.app.state.ctx.store
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["project_id"]
    store.save_turn("s1", "hi", "hello", title="T", project_id=pid)
    assert client.get("/api/sessions/s1").json()["project_id"] == pid
    assert client.patch(f"/api/projects/{pid}", json={"archived": True}).status_code == 200
    v = client.post("/api/sessions/s1/variant", json={}).json()["session"]
    assert v["project_id"] is None
    client.patch(f"/api/projects/{pid}", json={"archived": False})
    assert client.post("/api/sessions/s1/variant", json={}).json()["session"]["project_id"] == pid


def test_library_rotation_unfiles_what_it_removes(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    ctx = client.app.state.ctx
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["project_id"]
    ctx.library.max_items = 1
    m1 = ctx.library.add("image", "one", {"a.png": b"\x89PNG"})
    assert client.post(f"/api/projects/{pid}/items", json={"kind": "media", "ref": m1["id"]}).status_code == 200
    m2 = ctx.library.add("image", "two", {"b.png": b"\x89PNG"})
    assert ctx.library.get(m1["id"]) is None and ctx.library.get(m2["id"]) is not None
    assert ctx.store.list_project_items(pid) == []


def test_the_startup_sweep_unfiles_rows_rotation_left_behind(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    store = SessionStore(db)
    pid = store.create_project("P")["project_id"]
    store.add_project_item(pid, "media", "image_gone00000000")
    store.add_project_item(pid, "media", "image_kept00000000")
    with store._connect() as conn:  # filed earlier (the sweep keeps what is filed while it runs)
        conn.execute("UPDATE project_items SET created_at = '2026-01-01T00:00:00Z'")
    (tmp_path / "library" / "image_kept00000000").mkdir(parents=True)
    client = TestClient(create_app(mock=True, db_path=db))
    st = client.app.state.ctx.store
    assert _until(lambda: [i["ref"] for i in st.list_project_items(pid)] == ["image_kept00000000"])
    # rows filed from the sweep's start on are kept even when their item is not listed yet
    st.add_project_item(pid, "media", "image_new000000000")
    assert st.unfile_missing("media", set(), before="2026-01-01T00:00:00Z") == 0


def test_apply_waits_for_a_filing_in_progress(tmp_path: Path, monkeypatch) -> None:
    from localmesh.agent.runner import AgentRun

    folder = _project_folder(tmp_path)
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", workspaces_dir=tmp_path / "ws",
                                   agent_chat=_agent_chat()))
    pid = client.post("/api/projects", json={"name": "Script"}).json()["project"]["project_id"]
    in_filing, release = threading.Event(), threading.Event()
    real_snapshot = AgentRun.snapshot

    def slow_snapshot(self, *, with_diff: bool = False):
        if with_diff and threading.current_thread().name.startswith("agent-") and not in_filing.is_set():
            in_filing.set()  # the run's own filing, building its diff
            release.wait(10)
        return real_snapshot(self, with_diff=with_diff)

    monkeypatch.setattr(AgentRun, "snapshot", slow_snapshot)
    run_id = client.post("/api/agent/runs", json={"folder": str(folder), "task": "change a",
                                                  "project_id": pid}).json()["id"]
    assert in_filing.wait(10)
    applied: dict = {}
    t = threading.Thread(target=lambda: applied.update(r=client.post(f"/api/agent/runs/{run_id}/apply")))
    t.start()
    time.sleep(0.3)
    assert "r" not in applied  # Apply waits: the workspace stays while the filed result is built from it
    release.set()
    t.join(10)
    assert applied["r"].status_code == 200, applied["r"].text
    kept = client.get(f"/api/projects/{pid}/items", params={"kind": "agent"}).json()["items"]
    assert len(kept) == 1 and "a = agent" in kept[0]["data"]["diff"] and kept[0]["data"]["status"] == "applied"


def test_discard_after_apply_never_rewrites_the_filed_result(tmp_path: Path) -> None:
    folder = _project_folder(tmp_path)
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", workspaces_dir=tmp_path / "ws",
                                   agent_chat=_agent_chat()))
    pid = client.post("/api/projects", json={"name": "Script"}).json()["project"]["project_id"]
    run_id = client.post("/api/agent/runs", json={"folder": str(folder), "task": "change a", "project_id": pid}).json()["id"]
    _until(lambda: client.get(f"/api/projects/{pid}/items", params={"kind": "agent"}).json()["items"] or None)
    assert client.post(f"/api/agent/runs/{run_id}/apply").status_code == 200
    assert client.post(f"/api/agent/runs/{run_id}/discard").status_code == 409
    kept = client.get(f"/api/projects/{pid}/items", params={"kind": "agent"}).json()["items"]
    assert kept[0]["data"]["status"] == "applied"


def test_a_cut_variant_keeps_a_file_rewritten_later_that_its_turns_mention(tmp_path: Path) -> None:
    import os
    import time

    from localmesh.storage.db import SessionStore

    store = SessionStore(tmp_path / "sessions.db")
    store.save_turn("s", "Guarda report.csv", "Visto.", title="t")
    first = store.get_session("s")
    cut = [m for m in first["messages"] if m["role"] == "assistant"][-1]["id"]
    up = store.uploads_dir / store._safe_session_key("s")
    up.mkdir(parents=True, exist_ok=True)
    (up / "report.csv").write_text("v2", encoding="utf-8")
    (up / "later.csv").write_text("x", encoding="utf-8")
    future = time.time() + 120  # both written after the cut
    for f in ("report.csv", "later.csv"):
        os.utime(up / f, (future, future))
    row = store.create_variant("s", up_to_message_id=cut)
    got = sorted(p.name for p in (store.uploads_dir / store._safe_session_key(row["session_id"])).iterdir())
    assert got == ["report.csv"]
