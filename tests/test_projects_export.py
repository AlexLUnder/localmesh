"""Export (#154, 0.10.0, step 9): one project, or everything, as a checked .zip made by an allowlisted writer.

The regression tests of the design's step 9: canaries planted in the files an export must never open do not appear
in the archive bytes; every hash verifies; a project export holds no row of another project; no absolute home path;
a failure leaves no partial file; agent results are out unless chosen."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.storage import export as export_mod
from localmesh.storage.export import Exporter, ExportOptions, Scope, scan_keys

TOKEN = "CANARY-owner-token-7f3a9c1d2e4b"
CANARIES = {
    "token": TOKEN,
    "devices.json": "CANARY-device-token-5b8e0a",
    "mesh_state.json": "CANARY-mesh-peer-key-c41d77",
    "mcp.yaml": "CANARY-mcp-env-secret-90ab12",
    "custom_models.yaml": "CANARY-custom-model-key-3e6f88",
}
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _setup(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    data = home / ".localmesh"
    data.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    app = create_app(mock=True, db_path=data / "sessions.db", models_dir=data / "models", bin_dir=data / "bin",
                     auth_token=TOKEN, devices_path=data / "devices.json", workspaces_dir=data / "ws")
    # the files an export must never open, each with its own canary (written after start: only the export reads)
    (data / "token").write_text(TOKEN + "\n")
    (data / "devices.json").write_text(json.dumps({"devices": [{"id": "d1", "token": CANARIES["devices.json"]}]}))
    (data / "mesh_state.json").write_text(json.dumps({"peers": [{"token": CANARIES["mesh_state.json"]}]}))
    (data / "mcp.yaml").write_text(f"servers:\n  - name: x\n    command: echo\n    env:\n      KEY: {CANARIES['mcp.yaml']}\n")
    (data / "custom_models.yaml").write_text(f"models:\n  - id: m\n    api_key: {CANARIES['custom_models.yaml']}\n")
    client = TestClient(app, headers=AUTH)
    return client, app.state.ctx, home


def _project(client, name: str) -> str:
    r = client.post("/api/projects", json={"name": name})
    assert r.status_code == 200, r.text
    return r.json()["project"]["project_id"]


def _chat(ctx, sid: str, pid, text: str) -> None:
    ctx.store.upsert_session(sid, title=f"chat {sid}", project_id=pid)
    ctx.store.append_message(sid, "user", text)
    ctx.store.append_message(sid, "assistant", f"answer to {text}", telemetry={"node": "n"},
                             artifacts=[{"kind": "code", "title": "a.py", "content": "print(1)"}])


def _fill(client, ctx, home: Path) -> dict:
    a = _project(client, "Cucina nuova")
    b = _project(client, "Altro progetto")
    client.patch(f"/api/projects/{a}", json={"instructions": "Rispondi in italiano."})
    client.patch(f"/api/projects/{b}", json={"instructions": "SECRET-OF-B instructions"})
    _chat(ctx, "chat_a1", a, "preventivo falegname")
    _chat(ctx, "chat_b1", b, "ROW-OF-B message")
    _chat(ctx, "chat_free", None, "FREE-CHAT message")
    # an attachment of chat_a1
    ctx.store.save_session_file("chat_a1", "lista.txt", "lavori da fare")
    # an uploaded source in each project
    r = client.post(f"/api/projects/{a}/sources", files=[("file", ("note.md", b"# note\nforno e piano", "text/markdown"))])
    assert r.status_code == 200, r.text
    r = client.post(f"/api/projects/{b}/sources", files=[("file", ("b.md", b"# B\nUPLOAD-OF-B text", "text/markdown"))])
    assert r.status_code == 200, r.text
    # a linked folder under home (its absolute path must never be in the archive)
    folder = home / "Documenti" / "Cucina"
    folder.mkdir(parents=True)
    (folder / "misure.txt").write_text("parete 3,20 m")
    r = client.post(f"/api/projects/{a}/sources", json={"path": str(folder)})
    assert r.status_code == 200, r.text
    # media made in a chat of A, and one in B
    img_a = ctx.library.add("image", "una cucina", {"image.png": b"\x89PNG-A"}, session_id="chat_a1")
    img_b = ctx.library.add("image", "MEDIA-OF-B", {"image.png": b"\x89PNG-B"}, session_id="chat_b1")
    # a code agent result filed in A: its workspace folder is an absolute home path, the diff names it too
    ws = home / "progetti" / "script"
    ctx.store.add_project_item(a, "agent", "run_abc123", title="change a", data={
        "task": "change a", "status": "applied", "summary": "AGENT-SUMMARY", "folder": str(ws),
        "diff": f"--- {ws}/a.py\n+++ {ws}/a.py\n+a = 1\n", "changed": [{"path": "a.py", "kind": "modified"}]})
    # message_context rows for A's answer and B's answer
    with sqlite3.connect(ctx.store.db_path) as conn:
        for sid in ("chat_a1", "chat_b1"):
            mid = conn.execute("SELECT MAX(id) FROM messages WHERE session_id = ?", (sid,)).fetchone()[0]
            conn.execute("INSERT INTO message_context (message_id, ord, kind, ref, label, excerpt) VALUES (?, 0, 'kb', ?, ?, ?)",
                         (mid, f"ref-{sid}", "note.md", f"excerpt of {sid}"))
    return {"a": a, "b": b, "img_a": img_a["id"], "img_b": img_b["id"], "folder": folder, "ws": ws}


def _export(client, scope: str, options: dict | None = None) -> tuple[dict, bytes]:
    r = client.post("/api/export", json={"scope": scope, "options": options or {}})
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    end = time.monotonic() + 20
    while time.monotonic() < end:
        st = client.get(f"/api/export/{job_id}").json()
        if st["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert st["status"] == "completed", st
    d = client.get(f"/api/export/{job_id}/download")
    assert d.status_code == 200, d.text
    assert d.headers["content-type"] == "application/zip"
    assert hashlib.sha256(d.content).hexdigest() == st["sha256"]
    return st, d.content


def _all_bytes(blob: bytes) -> bytes:
    """The archive and every file in it, uncompressed (a canary must not hide behind deflate)."""
    out = [blob]
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for n in zf.namelist():
            out.append(n.encode())
            out.append(zf.read(n))
    return b"\n".join(out)


def _jsonl(zf: zipfile.ZipFile, table: str) -> list[dict]:
    return [json.loads(x) for x in zf.read(f"data/{table}.jsonl").decode().splitlines() if x]


def test_canaries_never_appear_and_every_hash_verifies(tmp_path, monkeypatch) -> None:
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    everything = {"uploaded_files": True, "media": True, "results": True, "folder_copies": True, "memory": True}
    for scope in (f"project:{ids['a']}", "all"):
        st, blob = _export(client, scope, everything)
        raw = _all_bytes(blob)
        for name, canary in CANARIES.items():
            assert canary.encode() not in raw, f"{name} canary leaked into the {scope} archive"
        # no absolute home path, anywhere (rows, meta, file names)
        assert str(home).encode() not in raw
        assert str(tmp_path).encode() not in raw
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = set(zf.namelist())
            assert not any(n.endswith(tuple(CANARIES)) or n.startswith("/") or ".." in n for n in names)
            sums = zf.read("checksums.sha256").decode().splitlines()
            listed = {}
            for line in sums:
                digest, name = line.split("  ", 1)
                listed[name] = digest
                assert hashlib.sha256(zf.read(name)).hexdigest() == digest, name
            assert set(listed) == names - {"checksums.sha256"}
            manifest = json.loads(zf.read("manifest.json"))
            assert manifest["format"] == "localmesh-export" and manifest["format_version"] == 1
            assert manifest["app_version"] and manifest["scope"]["kind"] == scope.split(":")[0]
            for f in manifest["files"]:
                assert listed[f["path"]] == f["sha256"] and len(zf.read(f["path"])) == f["bytes"]
            assert {f["path"] for f in manifest["files"]} == names - {"checksums.sha256", "manifest.json"}
            assert "README.txt" in names and manifest["counts"]["messages"] >= 2
            # a linked folder is kept by display name and root identity; its file by relative path and hash
            src = [s for s in _jsonl(zf, "project_sources") if s["kind"] == "folder"]
            assert src and src[0]["display_name"] == "Cucina" and src[0]["files"][0]["path"] == "misure.txt"
            assert f"files/sources/{src[0]['files'][0]['sha256']}" in names
            # the agent row lost its folder (only its last name is kept)
            agent = [i for i in _jsonl(zf, "project_items") if i["kind"] == "agent"]
            data = json.loads(agent[0]["data_json"])
            assert "folder" not in data and data["folder_name"] == "script"
            assert f"files/agent/{agent[0]['ref']}.json" in names
        Exporter.verify(ctx.store.db_path.parent / "exports" / st["archive"])


def test_a_project_export_holds_no_row_of_another_project(tmp_path, monkeypatch) -> None:
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    _st, blob = _export(client, f"project:{ids['a']}", {"media": True, "uploaded_files": True, "results": True})
    raw = _all_bytes(blob)
    for marker in (b"ROW-OF-B", b"SECRET-OF-B", b"UPLOAD-OF-B", b"MEDIA-OF-B", b"FREE-CHAT", b"chat_b1",
                   b"chat_free", ids["b"].encode(), ids["img_b"].encode(), b"excerpt of chat_b1"):
        assert marker not in raw, marker
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        assert [p["project_id"] for p in _jsonl(zf, "projects")] == [ids["a"]]
        assert {s["session_id"] for s in _jsonl(zf, "sessions")} == {"chat_a1"}
        assert {m["session_id"] for m in _jsonl(zf, "messages")} == {"chat_a1"}
        assert {r["project_id"] for r in _jsonl(zf, "project_sources")} == {ids["a"]}
        assert {r["project_id"] for r in _jsonl(zf, "project_items")} == {ids["a"]}
        assert [c["ref"] for c in _jsonl(zf, "message_context")] == ["ref-chat_a1"]
        names = zf.namelist()
        assert f"files/media/{ids['img_a']}/image.png" in names and f"files/media/{ids['img_a']}/meta.json" in names
        assert zf.read("files/attachments/chat_a1/lista.txt") == b"lavori da fare"
        assert "data/memory_items.jsonl" not in names  # memory only if chosen
    # "all" holds everything, the chat with no project included
    _st, blob = _export(client, "all")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        assert {s["session_id"] for s in _jsonl(zf, "sessions")} == {"chat_a1", "chat_b1", "chat_free"}
        assert {p["project_id"] for p in _jsonl(zf, "projects")} == {ids["a"], ids["b"]}


def test_agent_results_are_out_by_default(tmp_path, monkeypatch) -> None:
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    _st, blob = _export(client, f"project:{ids['a']}")
    raw = _all_bytes(blob)
    assert b"AGENT-SUMMARY" not in raw and b"run_abc123" not in raw
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        assert not any(n.startswith("files/agent/") for n in zf.namelist())
        assert all(i["kind"] != "agent" for i in _jsonl(zf, "project_items"))
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["options"]["results"] is False and manifest["options"]["folder_copies"] is False
        # folder copies off: the linked folder's file is listed by name, size and hash, but not copied
        src = [s for s in _jsonl(zf, "project_sources") if s["kind"] == "folder"][0]
        assert src["files"][0]["copied"] is False
        assert f"files/sources/{src['files'][0]['sha256']}" not in zf.namelist()


def test_a_failure_mid_write_leaves_no_partial_file(tmp_path, monkeypatch) -> None:
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    out = ctx.store.db_path.parent / "exports"
    real = Exporter._with_folder_files

    def boom(self, *a, **k):
        real(self, *a, **k)
        raise OSError("disk full")

    monkeypatch.setattr(Exporter, "_with_folder_files", boom)
    r = client.post("/api/export", json={"scope": f"project:{ids['a']}", "options": {}})
    job_id = r.json()["job_id"]
    end = time.monotonic() + 10
    while time.monotonic() < end and client.get(f"/api/export/{job_id}").json()["status"] in ("queued", "running"):
        time.sleep(0.05)
    st = client.get(f"/api/export/{job_id}").json()
    assert st["status"] == "failed" and "disk full" in st["error"]
    assert list(out.iterdir()) == []  # neither the archive nor its temporary file
    assert client.get(f"/api/export/{job_id}/download").status_code == 409
    # the same in-process, with a failing verify (the last step before the rename)
    monkeypatch.setattr(Exporter, "_with_folder_files", real)
    ex = Exporter(ctx.store, projects_root=ctx.project_sources.root, out_dir=out, library=ctx.library, kb=ctx.kb)

    def bad_verify(path):
        raise export_mod.ExportError(500, "mismatch")

    monkeypatch.setattr(Exporter, "verify", staticmethod(bad_verify))
    with pytest.raises(export_mod.ExportError):
        ex.write(Scope.parse(f"project:{ids['a']}"), ExportOptions())
    assert list(out.iterdir()) == []


def test_a_stopped_export_leaves_nothing(tmp_path, monkeypatch) -> None:
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    out = ctx.store.db_path.parent / "exports"
    import threading

    ev = threading.Event()
    ex = Exporter(ctx.store, projects_root=ctx.project_sources.root, out_dir=out, library=ctx.library, kb=ctx.kb)
    phases = []

    def on_phase(p, _d):
        phases.append(p)
        if p == "write":
            ev.set()

    with pytest.raises(export_mod.ExportCancelled):
        ex.write(Scope.parse(f"project:{ids['a']}"), ExportOptions(), on_phase=on_phase, cancel=ev)
    assert phases == ["collect", "write"] and list(out.iterdir()) == []


def test_key_scan_warns_and_owner_token_is_redacted(tmp_path, monkeypatch) -> None:
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    key = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    ctx.store.upsert_session("chat_a2", title="Lista lavori idraulico", project_id=ids["a"])
    ctx.store.append_message("chat_a2", "user", f"la chiave è {key}")
    ctx.store.append_message("chat_a2", "user", f"il mio token LocalMesh: {TOKEN}")
    plan = client.get("/api/export/preview", params={"scope": f"project:{ids['a']}"}).json()
    hits = [f for f in plan["findings"] if f["where"] == "message"]
    assert any(f["session_id"] == "chat_a2" and f["hint"] == "sk-" and f["title"] == "Lista lavori idraulico" for f in hits)
    assert plan["chats"]["sessions"] == 2 and plan["uploaded_files"]["count"] == 1 and plan["media"]["count"] == 1
    # step 8's table exists (empty: memory is off by default)
    assert plan["results"]["agent"] == 1 and plan["memory"]["available"] is True and plan["memory"]["count"] == 0
    assert plan["folder_copies"]["files"] == 1 and plan["folder_copies"]["folders"][0]["name"] == "Cucina"
    assert str(home) not in json.dumps(plan)
    _st, blob = _export(client, f"project:{ids['a']}")
    raw = _all_bytes(blob)
    assert key.encode() in raw  # the user's own message is not changed: only flagged
    assert TOKEN.encode() not in raw  # LocalMesh's own token is never written, even inside a message
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        assert json.loads(zf.read("manifest.json"))["key_warnings"] >= 1
    assert scan_keys("nothing here") is None and scan_keys("-----BEGIN RSA PRIVATE KEY-----") == "private key"
    assert scan_keys("AKIAABCDEFGHIJKLMNOP") == "AKIA" and scan_keys("api_key = abcdefghijklmnop1234") == "key="


def test_memory_is_exported_only_when_chosen(tmp_path, monkeypatch) -> None:
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    with sqlite3.connect(ctx.store.db_path) as conn:  # step 8's table (created by the migration)
        conn.execute("""CREATE TABLE IF NOT EXISTS memory_items (memory_id TEXT PRIMARY KEY, text TEXT NOT NULL,
                        project_id TEXT, origin TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL)""")
        conn.execute("INSERT INTO memory_items VALUES ('m1', 'MEMORY-A', ?, '', 't', 't')", (ids["a"],))
        conn.execute("INSERT INTO memory_items VALUES ('m2', 'MEMORY-B', ?, '', 't', 't')", (ids["b"],))
    _st, blob = _export(client, f"project:{ids['a']}")
    assert b"MEMORY-A" not in _all_bytes(blob)
    _st, blob = _export(client, f"project:{ids['a']}", {"memory": True})
    raw = _all_bytes(blob)
    assert b"MEMORY-A" in raw and b"MEMORY-B" not in raw
    # a deleted item is gone from future exports (#152, step 8)
    assert client.delete("/api/memory/m1").status_code == 200
    _st, blob = _export(client, f"project:{ids['a']}", {"memory": True})
    assert b"MEMORY-A" not in _all_bytes(blob)


def test_memory_words_in_answers_follow_the_memory_option(tmp_path, monkeypatch) -> None:
    """An answer's Context used row of kind memory carries the item's words: they are in the archive only when
    the memory is chosen (and the item is still there)."""
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    assert client.put("/api/memory/settings", json={"enabled": True}).status_code == 200
    r = client.post("/api/memory", json={"text": "SECRET-MEMORY-CANARY", "project_id": None})
    assert r.status_code == 200, r.text
    resp = client.post("/api/run/stream", json={"prompt": "ciao", "session_id": "chat_a1"})
    assert resp.status_code == 200
    with sqlite3.connect(ctx.store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM message_context WHERE kind = 'memory' AND excerpt LIKE '%CANARY%'").fetchone()[0]
    _st, blob = _export(client, "all")
    assert b"SECRET-MEMORY-CANARY" not in _all_bytes(blob)
    _st, blob = _export(client, "all", {"memory": True})
    assert b"SECRET-MEMORY-CANARY" in _all_bytes(blob)
    _st, blob = _export(client, f"project:{ids['a']}", {"memory": True})  # a global item is not a project's
    assert b"SECRET-MEMORY-CANARY" not in _all_bytes(blob)


def test_export_is_owner_only_and_checks_its_input(tmp_path, monkeypatch) -> None:
    client, ctx, home = _setup(tmp_path, monkeypatch)
    ids = _fill(client, ctx, home)
    st, _blob = _export(client, f"project:{ids['a']}")
    anon = TestClient(client.app)
    assert anon.get(f"/api/export/{st['id']}/download").status_code == 401
    assert anon.post("/api/export", json={"scope": "all"}).status_code == 401
    # a full-scope device token is not the owner
    _rec, dev = ctx.device_tokens.add("phone", scope="full")
    as_dev = TestClient(client.app, headers={"Authorization": f"Bearer {dev}"})
    assert as_dev.get(f"/api/export/{st['id']}/download").status_code == 403
    assert as_dev.post("/api/export", json={"scope": "all"}).status_code == 403
    assert as_dev.get("/api/export/preview", params={"scope": "all"}).status_code == 403
    assert client.post("/api/export", json={"scope": "project:../../etc"}).status_code == 400
    assert client.post("/api/export", json={"scope": "project:p_ffffffffffffffff"}).status_code == 404
    assert client.get("/api/export/export_nope/download").status_code == 404
    # Activity lists the job with its phases; the archive is still there after a restart (the job log names it)
    jobs = client.get("/api/jobs").json()["jobs"]
    mine = [j for j in jobs if j["id"] == st["id"]]
    assert mine and mine[0]["kind"] == "export" and [p["phase"] for p in mine[0]["phases"]] == ["collect", "write", "verify"]
    ctx.job_log.flush()
    app2 = create_app(mock=True, db_path=ctx.store.db_path, models_dir=home / "m2", bin_dir=home / "b2",
                      auth_token=TOKEN, devices_path=ctx.store.db_path.parent / "devices.json")
    again = TestClient(app2, headers=AUTH).get(f"/api/export/{st['id']}/download")
    assert again.status_code == 200 and hashlib.sha256(again.content).hexdigest() == st["sha256"]


def test_slug_and_names() -> None:
    assert export_mod.slug("Cucina nuova") == "cucina-nuova"
    assert export_mod.slug("Città è bella!") == "citta-e-bella"
    assert export_mod.slug("…") == "project"


def test_chats_sharing_an_uploads_folder_never_mix_their_attachments(tmp_path, monkeypatch) -> None:
    """"x.y" and "x_y" map to the same uploads folder: a project export never takes the other chat's files, and
    "all" does not write one entry twice (which would fail every export)."""
    client, ctx, _home = _setup(tmp_path, monkeypatch)
    a, b = _project(client, "A"), _project(client, "B")
    _chat(ctx, "x.y", a, "chat of A")
    _chat(ctx, "x_y", b, "chat of B")
    ctx.store.save_session_file("x_y", "secret-of-b.txt", "SECRET-ATTACHMENT-OF-B")
    st, blob = _export(client, f"project:{a}")
    assert b"SECRET-ATTACHMENT-OF-B" not in _all_bytes(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        assert "attachments:x.y" in json.loads(zf.read("manifest.json"))["missing_files"]
    _st, blob = _export(client, "all")  # completes (no duplicate entry), and still mixes nothing
    assert b"SECRET-ATTACHMENT-OF-B" not in _all_bytes(blob)


def test_the_path_scrub_rewrites_whole_paths_only(tmp_path) -> None:
    sc = export_mod._Scrubber()
    sc.add_path(Path("/home/al"), "~")
    assert sc.text("see /home/al/notes and /home/al") == "see ~/notes and ~"
    assert sc.text("/home/al2/notes /home/alex/x") == "/home/al2/notes /home/alex/x"
