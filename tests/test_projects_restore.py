"""Restore (#154, 0.10.0, step 10): a dry run first, then one transaction; it never replaces anything.

The regression tests of the design's step 10: a round trip A -> B (two LocalMesh data folders) gives equal rows and
files; a second restore changes nothing; the default never replaces; a tampered file fails its hash and is refused;
a newer format_version is refused; a failure halfway leaves B unchanged; `..` and absolute paths, links and zip
bombs are refused; a credential file in a crafted archive is never written."""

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
from localmesh.storage import restore as restore_mod

TOKEN = "owner-token-restore-5d1c"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _node(root: Path, monkeypatch) -> tuple[TestClient, object, Path]:
    home = root / "home"
    data = home / ".localmesh"
    data.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    app = create_app(mock=True, db_path=data / "sessions.db", models_dir=data / "models", bin_dir=data / "bin",
                     auth_token=TOKEN, devices_path=data / "devices.json", workspaces_dir=data / "ws")
    return TestClient(app, headers=AUTH), app.state.ctx, home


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
    _chat(ctx, "chat_a1", a, "preventivo falegname")
    _chat(ctx, "chat_a2", a, "misure del forno")
    _chat(ctx, "chat_b1", b, "altro")
    _chat(ctx, "chat_free", None, "una chat libera")
    ctx.store.save_session_file("chat_a1", "lista.txt", "lavori da fare")
    r = client.post(f"/api/projects/{a}/sources", files=[("file", ("note.md", b"# note\nforno e piano", "text/markdown"))])
    assert r.status_code == 200, r.text
    folder = home / "Documenti" / "Cucina"
    folder.mkdir(parents=True)
    (folder / "misure.txt").write_text("parete 3,20 m")
    assert client.post(f"/api/projects/{a}/sources", json={"path": str(folder)}).status_code == 200
    img = ctx.library.add("image", "una cucina", {"image.png": b"\x89PNG-A"}, session_id="chat_a1")
    ctx.library.add("image", "fuori progetto", {"image.png": b"\x89PNG-F"}, session_id="chat_free")
    ctx.store.add_project_item(a, "agent", "run_abc123", title="change a",
                               data={"task": "change a", "status": "applied", "summary": "S", "diff": "+a = 1\n"})
    with sqlite3.connect(ctx.store.db_path) as conn:
        mid = conn.execute("SELECT MAX(id) FROM messages WHERE session_id = 'chat_a1'").fetchone()[0]
        conn.execute("INSERT INTO message_context (message_id, ord, kind, ref, label, excerpt, cite_n)"
                     " VALUES (?, 0, 'kb', 'ref-a1', 'note.md', 'excerpt of a1', 1)", (mid,))
    ctx.store.add_project_item(a, "canvas", f"{mid}:0", title="a.py")
    return {"a": a, "b": b, "img": img["id"], "mid": mid}


def _export(client, scope: str = "all", options: dict | None = None) -> bytes:
    opts = options or {"uploaded_files": True, "media": True, "results": True, "folder_copies": False}
    r = client.post("/api/export", json={"scope": scope, "options": opts})
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    end = time.monotonic() + 20
    while time.monotonic() < end:
        st = client.get(f"/api/export/{job_id}").json()
        if st["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert st["status"] == "completed", st
    return client.get(f"/api/export/{job_id}/download").content


def _inspect(client, blob: bytes, name: str = "a.zip"):
    return client.post(f"/api/restore/inspect?name={name}", content=blob, headers={"Content-Type": "application/zip"})


def _apply(client, inspect_id: str, decisions: dict | None = None) -> dict:
    r = client.post("/api/restore/apply", json={"inspect_id": inspect_id, "decisions": decisions or {}})
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    end = time.monotonic() + 30
    while time.monotonic() < end:
        st = client.get(f"/api/restore/job/{job_id}").json()
        if st["status"] not in ("queued", "running"):
            return st
        time.sleep(0.05)
    raise AssertionError("the restore did not finish")


def _restore(client, blob: bytes, decisions: dict | None = None) -> tuple[dict, dict]:
    r = _inspect(client, blob)
    assert r.status_code == 200, r.text
    report = r.json()
    return report, _apply(client, report["inspect_id"], decisions)


def _rows(db: Path) -> dict:
    """Every restorable row, with message ids replaced by (chat, position) so two installs can be compared."""
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        msgs = conn.execute("SELECT * FROM messages ORDER BY session_id, id").fetchall()
        pos: dict[int, tuple[str, int]] = {}
        counter: dict[str, int] = {}
        for m in msgs:
            n = counter.get(m["session_id"], 0)
            pos[m["id"]] = (m["session_id"], n)
            counter[m["session_id"]] = n + 1
        out = {
            "projects": sorted(tuple(r) for r in conn.execute("SELECT * FROM projects")),
            "sessions": sorted(tuple(r) for r in conn.execute(
                "SELECT session_id, title, profile, created_at, updated_at, pinned, archived, model_pref, variant_of,"
                " project_id FROM sessions")),
            "messages": sorted((m["session_id"], pos[m["id"]][1], m["role"], m["content"], m["telemetry_json"],
                                m["artifacts_json"], m["created_at"]) for m in msgs),
            "message_context": sorted((pos[r["message_id"]], r["ord"], r["kind"], r["ref"], r["label"], r["excerpt"],
                                       r["cite_n"]) for r in conn.execute("SELECT * FROM message_context")),
            "sources": sorted(tuple(r) for r in conn.execute(
                "SELECT source_ref, project_id, kind, kb_key, display_name, sha256, bytes, added_at FROM project_sources")),
        }
        items = []
        for r in conn.execute("SELECT * FROM project_items"):
            ref = r["ref"]
            if r["kind"] == "canvas":
                head, _s, tail = ref.partition(":")
                ref = f"{pos[int(head)]}:{tail}"
            items.append((r["item_ref"], r["project_id"], r["kind"], ref, r["title"], r["data_json"], r["created_at"]))
        out["items"] = sorted(items)
        return out
    finally:
        conn.close()


def _files(data: Path) -> dict:
    """Every file a restore may write: (relative path) -> sha256."""
    out = {}
    for sub in ("uploads", "library", "projects"):
        base = data / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.startswith(".thumb"):
                raw = p.read_bytes()
                if p.name == "meta.json":  # the same item, whatever the key order
                    raw = json.dumps(json.loads(raw), sort_keys=True).encode()
                out[str(p.relative_to(data))] = hashlib.sha256(raw).hexdigest()
    return out


def _dirs(data: Path) -> list[str]:
    return sorted(str(p.relative_to(data)) for sub in ("uploads", "library", "projects") if (data / sub).is_dir()
                  for p in (data / sub).rglob("*") if p.is_dir())


def _rezip(blob: bytes, change: dict[str, bytes | None], *, fix_hashes: bool = False, extra: list | None = None) -> bytes:
    """A copy of an archive with some files changed (None removes one), optionally with matching checksums."""
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for n in zf.namelist():
            files[n] = zf.read(n)
    for n, v in change.items():
        if v is None:
            files.pop(n, None)
        else:
            files[n] = v
    if fix_hashes:
        manifest = json.loads(files["manifest.json"])
        listed = {n: hashlib.sha256(v).hexdigest() for n, v in files.items() if n not in ("checksums.sha256", "manifest.json")}
        manifest["files"] = [{"path": n, "sha256": h, "bytes": len(files[n])} for n, h in listed.items()]
        files["manifest.json"] = json.dumps(manifest).encode()
        listed["manifest.json"] = hashlib.sha256(files["manifest.json"]).hexdigest()
        files["checksums.sha256"] = "".join(f"{h}  {n}\n" for n, h in listed.items()).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for n, v in files.items():
            out.writestr(n, v)
        for info, data in extra or []:
            out.writestr(info, data)
    return buf.getvalue()


@pytest.fixture()
def two(tmp_path, monkeypatch):
    ca, xa, home_a = _node(tmp_path / "A", monkeypatch)
    ids = _fill(ca, xa, home_a)
    blob = _export(ca)
    cb, xb, _home_b = _node(tmp_path / "B", monkeypatch)
    return {"ca": ca, "xa": xa, "cb": cb, "xb": xb, "ids": ids, "blob": blob,
            "da": xa.store.db_path.parent, "db": xb.store.db_path.parent}


def test_round_trip_gives_equal_rows_and_files(two) -> None:
    report, job = _restore(two["cb"], two["blob"])
    assert [c["id"] for c in report["checks"]] == ["format", "hashes", "credentials"]
    assert report["conflicts"] == [] and report["adds"]["sessions"] == 4 and report["adds"]["projects"] == 2
    assert report["total"] > 0 and report["archive"]["format_version"] == 1
    assert job["status"] == "completed", job
    a, b = _rows(two["xa"].store.db_path), _rows(two["xb"].store.db_path)
    for table in ("projects", "sessions", "messages", "message_context", "sources", "items"):
        assert a[table] == b[table], table
    fa, fb = _files(two["da"]), _files(two["db"])
    assert fa == fb
    # the restored upload is read again: the project's search finds it on B
    srcs = two["cb"].get(f"/api/projects/{two['ids']['a']}/sources").json()["sources"]
    states = {s["kind"]: s["state"] for s in srcs}
    assert states["file"] == "ready" and states["folder"] == "missing"  # the linked folder is on A only
    # the staging folder is gone once the restore is done
    assert not any((two["db"] / "restore").iterdir())
    jobs = two["cb"].get("/api/jobs").json()["jobs"]
    assert any(j["kind"] == "restore" and j["status"] == "completed" for j in jobs)


def test_a_second_restore_changes_nothing(two) -> None:
    _restore(two["cb"], two["blob"])
    before_rows, before_files = _rows(two["xb"].store.db_path), _files(two["db"])
    r = _inspect(two["cb"], two["blob"])
    report = r.json()
    assert report["total"] == 0 and report["conflicts"] == [] and not report["adds"].get("attachments")
    assert report["same"]["sessions"] == 4 and report["same"]["projects"] == 2
    job = _apply(two["cb"], report["inspect_id"])
    assert job["status"] == "completed" and job["result"]["total"] == 0
    assert _rows(two["xb"].store.db_path) == before_rows and _files(two["db"]) == before_files


def test_the_default_never_replaces(two) -> None:
    _restore(two["cb"], two["blob"])
    xb, cb, a = two["xb"], two["cb"], two["ids"]["a"]
    # B changes after the first restore: a renamed project, a chat with a new message
    cb.patch(f"/api/projects/{a}", json={"name": "Cucina di B"})
    xb.store.append_message("chat_free", "user", "solo su B")
    before = _rows(xb.store.db_path)
    report, job = _restore(cb, two["blob"])
    kinds = sorted((c["kind"], c["id"]) for c in report["conflicts"])
    assert kinds == [("project", f"project:{a}"), ("session", "session:chat_free")]
    # "to add" leaves the conflicts out: the copy of the project and of the chat depend on the choices
    assert not report["base"]["adds"].get("projects") and report["base"]["total"] < report["total"]
    assert all(c["default"] == "copy" and "replace" not in c["choices"] for c in report["conflicts"])
    assert job["status"] == "completed"
    after = _rows(xb.store.db_path)
    # nothing that was there changed: every old row is still there as it was
    for table in ("projects", "sessions", "messages", "sources", "items"):
        assert set(before[table]) <= set(after[table]), table
    with sqlite3.connect(xb.store.db_path) as conn:
        names = sorted(r[0] for r in conn.execute("SELECT name FROM projects"))
        assert names == ["Altro progetto", "Cucina di B", "Cucina nuova (restored)"]
        copy_pid = conn.execute("SELECT project_id FROM projects WHERE name = 'Cucina nuova (restored)'").fetchone()[0]
        assert copy_pid != a
        n_copy = conn.execute("SELECT COUNT(*) FROM sessions WHERE project_id = ?", (copy_pid,)).fetchone()[0]
        assert n_copy == 2
        titles = [r[0] for r in conn.execute("SELECT title FROM sessions WHERE title LIKE 'chat chat_free%'")]
        assert sorted(titles) == ["chat chat_free", "chat chat_free (restored)"]
        assert conn.execute("SELECT content FROM messages WHERE content = 'solo su B'").fetchone()
        # the copied chats' context rows point at their own new messages
        n_ctx = conn.execute("SELECT COUNT(*) FROM message_context mc JOIN messages m ON m.id = mc.message_id"
                             " JOIN sessions s ON s.session_id = m.session_id WHERE s.project_id = ?",
                             (copy_pid,)).fetchone()[0]
        assert n_ctx == 1
        canvas = conn.execute("SELECT ref FROM project_items WHERE project_id = ? AND kind = 'canvas'",
                              (copy_pid,)).fetchone()[0]
        owner = conn.execute("SELECT s.project_id FROM messages m JOIN sessions s ON s.session_id = m.session_id"
                             " WHERE m.id = ?", (int(canvas.split(':')[0]),)).fetchone()[0]
        assert owner == copy_pid
    # skip and merge leave everything as it is
    report2 = _inspect(cb, two["blob"]).json()
    decisions = {c["id"]: "skip" for c in report2["conflicts"]}
    before2 = _rows(xb.store.db_path)
    assert _apply(cb, report2["inspect_id"], decisions)["result"]["total"] == 0
    assert _rows(xb.store.db_path) == before2


def test_replace_is_not_a_choice(two) -> None:
    report = _inspect(two["cb"], two["blob"]).json()
    r = two["cb"].post("/api/restore/apply", json={"inspect_id": report["inspect_id"],
                                                    "decisions": {"project:x": "replace"}})
    assert r.status_code == 400 and r.json()["code"] == "bad_request"


def test_a_tampered_file_fails_its_hash_and_is_refused(two) -> None:
    tampered = _rezip(two["blob"], {"files/attachments/chat_a1/lista.txt": b"cambiato"})
    before_rows, before_files = _rows(two["xb"].store.db_path), _files(two["db"])
    r = _inspect(two["cb"], tampered)
    assert r.status_code == 422 and r.json()["code"] == "hash_mismatch", r.text
    # a file added and listed nowhere is refused too
    with zipfile.ZipFile(io.BytesIO(two["blob"])) as zf:
        jsonl = zf.read("data/sessions.jsonl")
    r = _inspect(two["cb"], _rezip(two["blob"], {"data/sessions.jsonl": jsonl + b'{"session_id": "x"}\n'}))
    assert r.status_code == 422 and r.json()["code"] == "hash_mismatch"
    assert _rows(two["xb"].store.db_path) == before_rows and _files(two["db"]) == before_files
    assert not any((two["db"] / "restore").iterdir())  # the refused upload is not kept


def test_a_newer_format_version_is_refused(two) -> None:
    with zipfile.ZipFile(io.BytesIO(two["blob"])) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    manifest["format_version"] = restore_mod.FORMAT_VERSION + 1
    r = _inspect(two["cb"], _rezip(two["blob"], {"manifest.json": json.dumps(manifest).encode()}, fix_hashes=True))
    assert r.status_code == 422 and r.json()["code"] == "newer_format"
    assert "update LocalMesh" in r.json()["detail"]
    manifest["format"] = "something-else"
    manifest["format_version"] = 1
    r = _inspect(two["cb"], _rezip(two["blob"], {"manifest.json": json.dumps(manifest).encode()}, fix_hashes=True))
    assert r.status_code == 422 and r.json()["code"] == "bad_format"


def test_a_failure_halfway_leaves_b_unchanged(two, monkeypatch) -> None:
    cb, xb = two["cb"], two["xb"]
    before_rows, before_files, before_dirs = _rows(xb.store.db_path), _files(two["db"]), _dirs(two["db"])
    report = _inspect(cb, two["blob"]).json()
    calls = {"n": 0}
    real = restore_mod._rename

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == 3:  # some files are already in place, the rows written but not committed
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(restore_mod, "_rename", flaky)
    job = _apply(cb, report["inspect_id"])
    assert job["status"] == "failed" and "Nothing was restored" in job["error"], job
    assert calls["n"] == 3
    assert _rows(xb.store.db_path) == before_rows
    assert _files(two["db"]) == before_files and _dirs(two["db"]) == before_dirs
    leftovers = [p for p in two["db"].rglob("*") if ".restore-" in p.name]
    assert leftovers == []
    # a failure in the database (after the files were copied) rolls back as well
    monkeypatch.setattr(restore_mod, "_rename", real)
    report = _inspect(cb, two["blob"]).json()
    orig = restore_mod.Restorer._write

    def boom_write(self, ar, plan, phase, check):
        def bad_phase(name, detail):
            if name == "place":
                raise sqlite3.OperationalError("database is locked")
            phase(name, detail)
        return orig(self, ar, plan, bad_phase, check)

    monkeypatch.setattr(restore_mod.Restorer, "_write", boom_write)
    assert _apply(cb, report["inspect_id"])["status"] == "failed"
    assert _rows(xb.store.db_path) == before_rows and _files(two["db"]) == before_files
    # once it works, the same archive restores in full
    monkeypatch.setattr(restore_mod.Restorer, "_write", orig)
    assert _restore(cb, two["blob"])[1]["status"] == "completed"
    assert _files(two["db"]) == _files(two["da"])


def test_a_stop_before_the_commit_writes_nothing(two, monkeypatch) -> None:
    cb, xb = two["cb"], two["xb"]
    before_rows, before_files = _rows(xb.store.db_path), _files(two["db"])
    report = _inspect(cb, two["blob"]).json()
    r = xb.restore_jobs  # the job is stopped from its first phase
    orig = restore_mod.Restorer._write

    def stop_then_write(self, ar, plan, phase, check):
        for j in r.values():
            j["_cancel"].set()
        return orig(self, ar, plan, phase, check)

    monkeypatch.setattr(restore_mod.Restorer, "_write", stop_then_write)
    job = _apply(cb, report["inspect_id"])
    assert job["status"] == "cancelled"
    assert _rows(xb.store.db_path) == before_rows and _files(two["db"]) == before_files


@pytest.mark.parametrize("bad", ["../evil.txt", "/etc/evil", "files/../../evil", "C:/evil.txt", "files\\..\\evil",
                                 "data/./projects.jsonl"])
def test_unsafe_paths_are_refused(two, bad) -> None:
    blob = _rezip(two["blob"], {}, extra=[(zipfile.ZipInfo(bad), b"x")])
    r = _inspect(two["cb"], blob)
    assert r.status_code == 400 and r.json()["code"] == "unsafe_path", (bad, r.text)
    assert not (two["db"].parent / "evil.txt").exists() and not any((two["db"] / "restore").iterdir())


def test_a_link_entry_is_refused(two) -> None:
    info = zipfile.ZipInfo("files/attachments/chat_a1/link.txt")
    info.external_attr = (0o120777 << 16)
    r = _inspect(two["cb"], _rezip(two["blob"], {}, extra=[(info, b"/etc/passwd")]))
    assert r.status_code == 400 and r.json()["code"] == "unsafe_path"


def test_an_unexpected_file_is_refused(two) -> None:
    r = _inspect(two["cb"], _rezip(two["blob"], {"evil.sh": b"rm -rf ~"}, fix_hashes=True))
    assert r.status_code == 400 and r.json()["code"] == "bad_layout"


def test_a_zip_bomb_is_refused(two, monkeypatch) -> None:
    bomb = b"\0" * (8 * 1024 * 1024)  # deflates about 1000:1
    r = _inspect(two["cb"], _rezip(two["blob"], {"files/attachments/chat_a1/zeros.txt": bomb}, fix_hashes=True))
    assert r.status_code == 413 and r.json()["code"] == "too_large"
    # the total unpacked size and the number of entries have their own limits
    monkeypatch.setattr(restore_mod, "MAX_UNPACKED_BYTES", 1000)
    r = _inspect(two["cb"], two["blob"])
    assert r.status_code == 413 and r.json()["code"] == "too_large"
    monkeypatch.setattr(restore_mod, "MAX_UNPACKED_BYTES", 32 * 1024**3)
    monkeypatch.setattr(restore_mod, "MAX_ENTRIES", 3)
    r = _inspect(two["cb"], two["blob"])
    assert r.status_code == 413 and r.json()["code"] == "too_large"
    assert not any((two["db"] / "restore").iterdir())


def _assert_canary_nowhere(root: Path, canary: bytes) -> None:
    """No regular file under root holds the canary. The databases are read through sqlite (a closed connection):
    on Windows a database, its -wal/-shm or a log the server keeps open cannot be read directly (PermissionError)."""
    for p in root.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        if p.name.endswith(("-wal", "-shm", "-journal")):
            continue  # what they hold is read through the database below
        if p.suffix == ".db":
            conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
            try:
                dump = "\n".join(conn.iterdump()).encode("utf-8", "replace")
            finally:
                conn.close()
            assert canary not in dump, p
            continue
        try:
            raw = p.read_bytes()
        except PermissionError:  # held open by the running server (Windows): never a file a restore writes
            continue
        assert canary not in raw, p


@pytest.mark.parametrize("secret", ["token", "devices.json", "mesh_state.json", "mcp.yaml", "custom_models.yaml",
                                    "files/attachments/chat_a1/token", "files/media/image_x1/mcp.yaml"])
def test_a_credential_file_is_never_written(two, secret) -> None:
    canary = b"CANARY-restore-secret-81f2"
    blob = _rezip(two["blob"], {secret: canary}, fix_hashes=True)
    r = _inspect(two["cb"], blob)
    assert r.status_code == 400 and r.json()["code"] == "credentials", r.text
    _assert_canary_nowhere(two["db"].parent, canary)
    name = secret.rsplit("/", 1)[-1]
    assert not (two["db"] / name).exists() or name in ("devices.json",) and canary not in (two["db"] / name).read_bytes()


def test_not_a_zip_and_garbage_rows_are_refused(two) -> None:
    r = _inspect(two["cb"], b"not a zip at all")
    assert r.status_code == 400 and r.json()["code"] == "not_zip"
    bad = _rezip(two["blob"], {"data/projects.jsonl": b'{"project_id": "../../x", "name": "x"}\n'}, fix_hashes=True)
    r = _inspect(two["cb"], bad)
    assert r.status_code == 422 and r.json()["code"] == "bad_data"


def test_ids_that_exist_with_other_content_are_remapped(tmp_path, monkeypatch) -> None:
    """B has its own chat with the same id as one in the archive: the archive's chat gets a new id, its messages,
    context and attachments follow it, and B's chat is untouched."""
    ca, xa, home_a = _node(tmp_path / "A", monkeypatch)
    ids = _fill(ca, xa, home_a)
    blob = _export(ca)
    cb, xb, _ = _node(tmp_path / "B", monkeypatch)
    _chat(xb, "chat_free", None, "la chat di B")
    xb.store.save_session_file("chat_free", "nota.txt", "di B")
    report, job = _restore(cb, blob)
    assert [c["id"] for c in report["conflicts"]] == ["session:chat_free"]
    assert job["status"] == "completed"
    with sqlite3.connect(xb.store.db_path) as conn:
        rows = conn.execute("SELECT session_id, title FROM sessions WHERE title LIKE 'chat chat_free%'").fetchall()
        assert len(rows) == 2
        new_sid = next(s for s, t in rows if t.endswith("(restored)"))
        assert new_sid != "chat_free"
        contents = [r[0] for r in conn.execute("SELECT content FROM messages WHERE session_id = ? ORDER BY id", (new_sid,))]
        assert contents == ["una chat libera", "answer to una chat libera"]
        mine = [r[0] for r in conn.execute("SELECT content FROM messages WHERE session_id = 'chat_free' ORDER BY id")]
        assert mine == ["la chat di B", "answer to la chat di B"]
    # the library item of that chat follows the new chat
    items = [m for m in xb.library.select() if m.get("prompt") == "fuori progetto"]
    assert len(items) == 1 and items[0]["session_id"] == new_sid
    assert (xb.store.uploads_dir / "chat_free" / "nota.txt").read_text() == "di B"
    del ids


def test_restore_is_owner_only(two) -> None:
    raw = TestClient(two["cb"].app)
    r = raw.post("/api/restore/inspect", content=two["blob"], headers={"Content-Type": "application/zip",
                                                                          "X-Forwarded-For": "203.0.113.9"})
    assert r.status_code in (401, 403)
    r = raw.post("/api/restore/apply", json={"inspect_id": "ri_0000000000000000"},
                 headers={"X-Forwarded-For": "203.0.113.9"})
    assert r.status_code in (401, 403)


def test_cancel_removes_the_staging_folder_and_old_ones_are_swept(two, monkeypatch) -> None:
    report = _inspect(two["cb"], two["blob"]).json()
    staging = two["db"] / "restore" / report["inspect_id"]
    assert staging.is_dir()
    assert two["cb"].get(f"/api/restore/inspect/{report['inspect_id']}").json()["inspect_id"] == report["inspect_id"]
    assert two["cb"].delete(f"/api/restore/inspect/{report['inspect_id']}").json() == {"removed": True}
    assert not staging.exists()
    r = two["cb"].post("/api/restore/apply", json={"inspect_id": report["inspect_id"]})
    assert r.status_code == 404 and r.json()["code"] == "gone"
    report = _inspect(two["cb"], two["blob"]).json()
    staging = two["db"] / "restore" / report["inspect_id"]
    old = time.time() - restore_mod.KEEP_STAGING_S - 10
    import os

    os.utime(staging, (old, old))
    _inspect(two["cb"], two["blob"])  # a new upload sweeps the old ones
    assert not staging.exists()


def test_apply_is_idempotent_per_inspect_id(two) -> None:
    report = _inspect(two["cb"], two["blob"]).json()
    first = _apply(two["cb"], report["inspect_id"])
    r = two["cb"].post("/api/restore/apply", json={"inspect_id": report["inspect_id"]})
    assert r.status_code == 200 and r.json()["job_id"] == first["id"]


def test_unsafe_name_rules() -> None:
    ok = ["manifest.json", "data/projects.jsonl", "files/attachments/chat_a1/lista.txt", "files/media/image_ab12/x.png"]
    assert all(restore_mod.unsafe_name(n) is None for n in ok)
    for bad in ["", "/x", "\\x", "a/../b", "..", "C:x", "a//b", "a/./b", "a\x00b", "c:\\x"]:
        assert restore_mod.unsafe_name(bad), bad


def test_a_deleted_project_comes_back_without_copying_its_kept_chats(two) -> None:
    """The project was deleted on B and its chats kept: restoring brings the project back, and the chats that are
    already here, identical, are skipped (their ids exist with the same content), not copied."""
    cb, xb, a = two["cb"], two["xb"], two["ids"]["a"]
    _restore(cb, two["blob"])
    assert cb.delete(f"/api/projects/{a}").status_code == 200
    report, job = _restore(cb, two["blob"])
    assert report["conflicts"] == [] and report["adds"]["projects"] == 1 and not report["adds"].get("sessions")
    assert report["same"]["sessions"] == 4 and job["status"] == "completed"
    with sqlite3.connect(xb.store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 4
        assert conn.execute("SELECT COUNT(*) FROM projects WHERE project_id = ?", (a,)).fetchone()[0] == 1
        # the Canvas item filed in the project points at the message already here
        ref = conn.execute("SELECT ref FROM project_items WHERE project_id = ? AND kind = 'canvas'", (a,)).fetchone()[0]
        sid = conn.execute("SELECT session_id FROM messages WHERE id = ?", (int(ref.split(":")[0]),)).fetchone()[0]
        assert sid == "chat_a1"


def test_a_damaged_entry_is_refused_not_a_server_error(two) -> None:
    blob = bytearray(two["blob"])
    with zipfile.ZipFile(io.BytesIO(bytes(blob))) as zf:
        info = zf.getinfo("data/messages.jsonl")
    start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
    for i in range(start, start + min(info.compress_size, 16)):
        blob[i] ^= 0xFF  # the compressed bytes are garbage now (inflate or CRC fails)
    r = _inspect(two["cb"], bytes(blob))
    assert r.status_code in (400, 422) and r.json()["code"] in ("hash_mismatch", "not_zip"), r.text
    assert not any((two["db"] / "restore").iterdir())


# ---- review of #196: the security fixes, one regression test each ---------------------------------------------


def _upload_files(data: Path, key: str) -> list[str]:
    d = data / "uploads" / key
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


def test_a_new_chat_never_shares_another_chats_uploads_folder(tmp_path, monkeypatch) -> None:
    """B has chat "x.y" (uploads/x_y/mine.txt); the archive brings a new chat "x_y" with evil.txt. The archive's chat
    gets a new id and its own folder: x.y never sees evil.txt, and deleting the restored chat keeps mine.txt."""
    ca, xa, _home_a = _node(tmp_path / "A", monkeypatch)
    _chat(xa, "x_y", None, "dall'archivio")
    xa.store.save_session_file("x_y", "evil.txt", "from the archive")
    blob = _export(ca)
    cb, xb, _home_b = _node(tmp_path / "B", monkeypatch)
    _chat(xb, "x.y", None, "la chat di B")
    xb.store.save_session_file("x.y", "mine.txt", "di B")
    data_b = xb.store.db_path.parent
    assert _upload_files(data_b, "x_y") == ["mine.txt"]
    report, job = _restore(cb, blob)
    assert job["status"] == "completed", job
    assert report["conflicts"] == [] and report["adds"]["sessions"] == 1 and report["adds"]["attachments"] == 1
    with sqlite3.connect(xb.store.db_path) as conn:
        sids = sorted(r[0] for r in conn.execute("SELECT session_id FROM sessions"))
        assert "x.y" in sids and "x_y" not in sids and len(sids) == 2
        new_sid = next(s for s in sids if s != "x.y")
        contents = [r[0] for r in conn.execute("SELECT content FROM messages WHERE session_id = ?", (new_sid,))]
        assert contents[0] == "dall'archivio"
    assert _upload_files(data_b, "x_y") == ["mine.txt"]
    assert _upload_files(data_b, new_sid) == ["evil.txt"]
    xb.store.delete_session(new_sid)
    assert (data_b / "uploads" / "x_y" / "mine.txt").read_text() == "di B"
    # an uploads folder left on disk with no chat is never shared either
    (data_b / "uploads" / "orphan").mkdir()
    (data_b / "uploads" / "orphan" / "keep.txt").write_text("k")
    ca2, xa2, _ = _node(tmp_path / "A2", monkeypatch)
    _chat(xa2, "orphan", None, "o")
    xa2.store.save_session_file("orphan", "new.txt", "n")
    _report, job = _restore(cb, _export(ca2))
    assert job["status"] == "completed"
    assert _upload_files(data_b, "orphan") == ["keep.txt"]



def test_a_chat_id_differing_only_in_case_gets_its_own_folder(tmp_path, monkeypatch) -> None:
    """On Windows and macOS uploads/Work and uploads/work are one folder: a new chat "work" from the archive must not
    land in the folder of B's chat "Work"."""
    ca, xa, _home_a = _node(tmp_path / "A", monkeypatch)
    _chat(xa, "work", None, "dall'archivio")
    xa.store.save_session_file("work", "evil.txt", "from the archive")
    blob = _export(ca)
    cb, xb, _home_b = _node(tmp_path / "B", monkeypatch)
    _chat(xb, "Work", None, "la chat di B")
    xb.store.save_session_file("Work", "mine.txt", "di B")
    data_b = xb.store.db_path.parent
    _report, job = _restore(cb, blob)
    assert job["status"] == "completed", job
    with sqlite3.connect(xb.store.db_path) as conn:
        sids = sorted(r[0] for r in conn.execute("SELECT session_id FROM sessions"))
    assert "Work" in sids and len(sids) == 2
    new_sid = next(s for s in sids if s != "Work")
    assert new_sid.casefold() != "work"
    assert _upload_files(data_b, "Work") == ["mine.txt"]
    assert _upload_files(data_b, new_sid) == ["evil.txt"]

def test_a_full_library_never_rotates_out_what_is_there(two) -> None:
    """B's library is at its limit: the archive's items are left out and listed, never B's own items deleted."""
    xb, cb = two["xb"], two["cb"]
    xb.library.max_items = 2
    mine = [xb.library.add("image", f"di B {i}", {"image.png": b"B" * (i + 1)})["id"] for i in range(2)]
    report = _inspect(cb, two["blob"]).json()
    notes = {n["id"]: n for n in report["notes"]}
    assert notes["library_full"]["count"] == 2 and not report["adds"].get("media")
    assert sorted(x["reason"] for x in report["not_restored"]) == ["library_full", "library_full"]
    assert report["skipped"]["library_full"] == 2
    job = _apply(cb, report["inspect_id"])
    assert job["status"] == "completed" and len(job["result"]["not_restored"]) == 2
    xb.library.prune()  # what rotation would do at the next add or startup
    assert sorted(m["id"] for m in xb.library.select()) == sorted(mine)
    # the media item filed in the project is not filed without its item
    with sqlite3.connect(xb.store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM project_items WHERE kind = 'media'").fetchone()[0] == 0


def test_a_library_with_room_for_one_takes_the_newest(tmp_path, monkeypatch) -> None:
    ca, xa, home_a = _node(tmp_path / "A", monkeypatch)
    _fill(ca, xa, home_a)
    blob = _export(ca)
    cb, xb, _ = _node(tmp_path / "B", monkeypatch)
    xb.library.max_items = 3
    mine = [xb.library.add("image", f"di B {i}", {"image.png": b"B"})["id"] for i in range(2)]
    report, job = _restore(cb, blob)
    assert report["adds"]["media"] == 1 and len(report["not_restored"]) == 1 and job["status"] == "completed"
    xb.library.prune()
    ids = {m["id"] for m in xb.library.select()}
    assert set(mine) <= ids and len(ids) == 3
    newest = max(xa.library.select(), key=lambda m: m["created"])
    assert newest["id"] in ids
    # the byte limit counts too
    cc, xc, _ = _node(tmp_path / "C", monkeypatch)
    xc.library.max_bytes = 3
    report = _inspect(cc, blob).json()
    assert not report["adds"].get("media") and len(report["not_restored"]) == 2


def _with_rows(blob: bytes, table: str, extra_lines: list[dict] | None = None, replace: list[dict] | None = None) -> bytes:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        raw = zf.read(f"data/{table}.jsonl")
    lines = [json.dumps(r) for r in replace] if replace is not None else raw.decode().splitlines()
    lines += [json.dumps(r) for r in extra_lines or []]
    return _rezip(blob, {f"data/{table}.jsonl": ("\n".join(lines) + "\n").encode()}, fix_hashes=True)


def test_crafted_item_refs_never_crash(two) -> None:
    """An '@' ref on a non-Canvas item is kept as it is (only Canvas items the plan made are rewritten), and a
    Canvas ref with a non-ASCII digit ('²'.isdigit() is True) is left out, not a server error."""
    a = two["ids"]["a"]
    extra = [{"item_ref": "pi_crafted00000001", "project_id": a, "kind": "agent", "ref": "@x:y", "title": "t",
              "data_json": "{}", "created_at": "2026-01-01T00:00:00Z"},
             {"item_ref": "pi_crafted00000002", "project_id": a, "kind": "canvas", "ref": "²:0", "title": "t",
              "data_json": "{}", "created_at": "2026-01-01T00:00:00Z"}]
    report, job = _restore(two["cb"], _with_rows(two["blob"], "project_items", extra))
    assert job["status"] == "completed", job
    with sqlite3.connect(two["xb"].store.db_path) as conn:
        refs = {r[0]: r[1] for r in conn.execute("SELECT item_ref, ref FROM project_items")}
    assert refs["pi_crafted00000001"] == "@x:y" and "pi_crafted00000002" not in refs


@pytest.mark.parametrize("value", [[1, 2], {"a": 1}, 2**64])
def test_a_column_that_is_not_text_or_a_number_is_refused_at_inspect(two, value) -> None:
    with zipfile.ZipFile(io.BytesIO(two["blob"])) as zf:
        rows = [json.loads(x) for x in zf.read("data/sessions.jsonl").decode().splitlines() if x.strip()]
    rows[0]["model_pref"] = value
    r = _inspect(two["cb"], _with_rows(two["blob"], "sessions", replace=rows))
    assert r.status_code == 422 and r.json()["code"] == "bad_data", r.text
    assert not any((two["db"] / "restore").iterdir())


def test_names_that_differ_only_in_case_are_refused(two) -> None:
    blob = _rezip(two["blob"], {"files/attachments/chat_a1/A.txt": b"1", "files/attachments/chat_a1/a.txt": b"2"},
                  fix_hashes=True)
    r = _inspect(two["cb"], blob)
    assert r.status_code == 400 and r.json()["code"] == "bad_layout", r.text


def test_an_unexpected_error_at_inspect_is_a_refusal_not_a_500(two, monkeypatch) -> None:
    def boom(*_a, **_k):
        raise KeyError("crafted")

    monkeypatch.setattr(restore_mod.Restorer, "_plan", boom)
    r = _inspect(two["cb"], two["blob"])
    assert r.status_code == 422 and r.json()["code"] == "bad_data", r.text
    assert not any((two["db"] / "restore").iterdir())


@pytest.mark.parametrize("name", ["CON", "con.txt", "Nul.tar.gz", "COM1.log", "lpt9", "aux", "prn.md", "com¹",
                                  "note.", "note ", "a<b", "a>b", "a:b", 'a"b', "a|b", "a?b", "a*b"])
def test_names_windows_cannot_hold_are_refused(two, name) -> None:
    assert restore_mod.windows_unsafe(name)
    r = _inspect(two["cb"], _rezip(two["blob"], {f"files/attachments/chat_a1/{name}": b"x"}, fix_hashes=True))
    assert r.status_code == 400 and r.json()["code"] in ("bad_layout", "unsafe_path"), (name, r.text)


def test_ordinary_names_are_fine_on_windows() -> None:
    for name in ["lista.txt", "console.log", "conto.pdf", "COM10.txt", "nul_file", ".hidden", "a b.txt"]:
        assert not restore_mod.windows_unsafe(name), name


def test_a_stale_staging_folder_is_gone_for_report_and_apply(two) -> None:
    import os

    cb = two["cb"]
    report = _inspect(cb, two["blob"]).json()
    staging = two["db"] / "restore" / report["inspect_id"]
    old = time.time() - restore_mod.KEEP_STAGING_S - 10
    os.utime(staging, (old, old))
    r = cb.get(f"/api/restore/inspect/{report['inspect_id']}")
    assert r.status_code == 404 and r.json()["code"] == "gone"
    assert not staging.exists()
    report = _inspect(cb, two["blob"]).json()
    staging = two["db"] / "restore" / report["inspect_id"]
    os.utime(staging, (old, old))
    r = cb.post("/api/restore/apply", json={"inspect_id": report["inspect_id"]})
    assert r.status_code == 404 and r.json()["code"] == "gone"
    # and a report sweeps the other old ones
    other = _inspect(cb, two["blob"]).json()["inspect_id"]
    keep = _inspect(cb, two["blob"]).json()["inspect_id"]
    os.utime(two["db"] / "restore" / other, (old, old))
    assert cb.get(f"/api/restore/inspect/{keep}").status_code == 200
    assert not (two["db"] / "restore" / other).exists()


def test_the_database_is_not_locked_while_files_are_placed(two, monkeypatch) -> None:
    """The files take their names before the transaction: a chat can write meanwhile (a short busy timeout)."""
    xb = two["xb"]
    real = restore_mod._rename
    wrote = []

    def rename_and_write(src, dst):
        conn = sqlite3.connect(xb.store.db_path, timeout=0.2, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("ROLLBACK")
            wrote.append(dst)
        finally:
            conn.close()
        real(src, dst)

    monkeypatch.setattr(restore_mod, "_rename", rename_and_write)
    _report, job = _restore(two["cb"], two["blob"])
    assert job["status"] == "completed" and wrote
    assert _files(two["db"]) == _files(two["da"])


def test_a_media_item_of_a_chat_outside_the_archive_belongs_to_no_chat(two) -> None:
    """B has chat "ghost"; an archive item names "ghost" but the archive has no such chat: it is not given to B's."""
    xb, cb = two["xb"], two["cb"]
    _chat(xb, "ghost", None, "di B")
    with zipfile.ZipFile(io.BytesIO(two["blob"])) as zf:
        metas = {n: json.loads(zf.read(n)) for n in zf.namelist() if n.startswith("files/media/") and n.endswith("meta.json")}
    name, meta = next((n, m) for n, m in metas.items() if m["prompt"] == "fuori progetto")
    meta["session_id"] = "ghost"
    _report, job = _restore(cb, _rezip(two["blob"], {name: json.dumps(meta).encode()}, fix_hashes=True))
    assert job["status"] == "completed"
    item = next(m for m in xb.library.select() if m["prompt"] == "fuori progetto")
    assert item["session_id"] is None
    assert not xb.library.select(session_id="ghost")


@pytest.mark.parametrize("bad_sid", ["x" * 201, "chat\x07bell"])
def test_a_chat_id_this_node_cannot_hold_is_left_out_not_the_archive(two, bad_sid) -> None:
    extra = [{"session_id": bad_sid, "title": "t", "created_at": "2026-01-01T00:00:00Z",
              "updated_at": "2026-01-01T00:00:00Z"}]
    report, job = _restore(two["cb"], _with_rows(two["blob"], "sessions", extra))
    assert report["adds"]["sessions"] == 4 and report["skipped"]["sessions"] == 1
    assert {n["id"]: n["count"] for n in report["notes"]}["bad_sessions"] == 1
    assert job["status"] == "completed"
    with sqlite3.connect(two["xb"].store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 4


def test_the_total_counts_attachments(two) -> None:
    report = _inspect(two["cb"], two["blob"]).json()
    assert report["adds"]["attachments"] == 1
    assert report["total"] == sum(report["adds"].get(k, 0) for k in
                                  ("projects", "sessions", "sources", "items", "media", "memory", "attachments"))
    # a chat already here whose attachment is missing: restoring only the attachment is still "1 item"
    _restore(two["cb"], two["blob"])
    (two["db"] / "uploads" / "chat_a1" / "lista.txt").unlink()
    report = _inspect(two["cb"], two["blob"]).json()
    assert report["total"] == 1 and report["adds"] == {"attachments": 1}


def test_personal_memory_round_trip(tmp_path, monkeypatch) -> None:
    """Personal memory (#152, step 8) exists on both nodes: its items come back, the project's own with its project,
    and a second restore changes nothing."""
    ca, xa, home_a = _node(tmp_path / "A", monkeypatch)
    ids = _fill(ca, xa, home_a)
    for body in ({"text": "Preferisco risposte brevi."}, {"text": "La cucina è lunga 3,20 m.", "project_id": ids["a"]}):
        r = ca.post("/api/memory", json=body)
        assert r.status_code == 200, r.text
    opts = {"uploaded_files": True, "media": True, "results": True, "folder_copies": False, "memory": True}
    blob = _export(ca, options=opts)
    cb, xb, _ = _node(tmp_path / "B", monkeypatch)
    report, job = _restore(cb, blob)
    assert report["adds"]["memory"] == 2 and job["status"] == "completed", (report, job)

    def mem(db: Path) -> list:
        with sqlite3.connect(db) as conn:
            return sorted(conn.execute("SELECT memory_id, text, project_id, origin, created_at, updated_at"
                                       " FROM memory_items").fetchall())

    assert mem(xb.store.db_path) == mem(xa.store.db_path)
    items = cb.get("/api/memory").json()["items"]
    assert {i["text"] for i in items} == {"Preferisco risposte brevi.", "La cucina è lunga 3,20 m."}
    report = _inspect(cb, blob).json()
    assert report["same"]["memory"] == 2 and report["total"] == 0 and report["conflicts"] == []
    # a changed item is a conflict; keep both adds a copy, never replaces
    with sqlite3.connect(xb.store.db_path) as conn:
        conn.execute("UPDATE memory_items SET text = 'cambiato su B' WHERE project_id IS NULL")
    report, job = _restore(cb, blob)
    assert [c["kind"] for c in report["conflicts"]] == ["memory"] and job["status"] == "completed"
    texts = sorted(t for _m, t, *_r in mem(xb.store.db_path))
    assert texts == ["La cucina è lunga 3,20 m.", "Preferisco risposte brevi.", "cambiato su B"]
