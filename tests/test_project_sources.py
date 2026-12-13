"""Projects, step 5 (#153, 0.10.0): a project's sources (uploads and linked KB folders), their states, and the KB
search scope (a project chat searches only its project's sources; a chat with no project the global KB, as before)."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.devices import DeviceTokens
from localmesh.orchestrator.doc_parser import MAX_XLSX_ROWS
from localmesh.storage.project_sources import MAX_UPLOAD_BYTES, SourceError, clean_upload_name


def _app(tmp_path: Path, **kw):
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m", bin_dir=tmp_path / "b", **kw)
    ctx = app.state.ctx
    prompts: list[str] = []
    pipeline = ctx.state["pipeline"]
    real_run = pipeline.run

    def spy(prompt, *a, **k):
        prompts.append(prompt)
        return real_run(prompt, *a, **k)

    pipeline.run = spy
    return TestClient(app), ctx, prompts


def _project(client, name="Cucina nuova") -> str:
    r = client.post("/api/projects", json={"name": name})
    assert r.status_code == 200, r.text
    return r.json()["project"]["project_id"]


def _upload(client, pid, name, data: bytes, status=200):
    r = client.post(f"/api/projects/{pid}/sources", files=[("file", (name, data, "application/octet-stream"))])
    assert r.status_code == status, r.text
    return r.json()


def _turn(client, prompt, sid, **extra) -> None:
    r = client.post("/api/run/stream", json={"prompt": prompt, "session_id": sid, **extra})
    assert r.status_code == 200, r.text
    assert "event: done" in r.text, r.text


def _chunks(tmp_path: Path, like: str = "%") -> int:
    with sqlite3.connect(tmp_path / "knowledge.db") as conn:
        return conn.execute("SELECT COUNT(*) FROM kb_chunks_fts WHERE source LIKE ?", (like,)).fetchone()[0]


def _scanned_pdf() -> bytes:
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(width=595, height=842)  # a page with no text layer, as a scanner leaves it
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def _big_xlsx(rows: int) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Cucina"
    for i in range(rows):
        ws.append([f"voce {i}", i])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_two_projects_with_a_same_name_file_do_not_see_each_others_text(tmp_path) -> None:
    client, ctx, prompts = _app(tmp_path)
    a, b = _project(client, "Cucina"), _project(client, "Bagno")
    ra = _upload(client, a, "note.txt", b"Il piano di lavoro e in quarzite grigia.")["sources"][0]
    rb = _upload(client, b, "note.txt", b"Le piastrelle del bagno sono in gres porcellanato.")["sources"][0]
    assert ra["state"] == rb["state"] == "ready" and ra["display_name"] == rb["display_name"] == "note.txt"

    ps = ctx.project_sources
    hits_a = ctx.kb.search("quarzite piastrelle gres", top_k=10, scope=ps.scope(a))
    hits_b = ctx.kb.search("quarzite piastrelle gres", top_k=10, scope=ps.scope(b))
    assert hits_a and all("quarzite" in h.content for h in hits_a)
    assert hits_b and all("gres" in h.content for h in hits_b)

    _turn(client, "quarzite o gres?", "ca", project_id=a)
    assert "quarzite" in prompts[-1] and "gres porcellanato" not in prompts[-1]
    _turn(client, "quarzite o gres?", "cb", project_id=b)
    assert "gres porcellanato" in prompts[-1] and "quarzite grigia" not in prompts[-1]
    # a project chat never searches the global KB, even with the switch on
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "global.txt").write_text("La quarzite globale del nodo.", encoding="utf-8")
    ctx.kb.index_folder(docs)
    _turn(client, "quarzite?", "cb", use_kb=True)
    assert "globale" not in prompts[-1]


def test_a_chat_with_no_project_still_uses_the_global_kb(tmp_path) -> None:
    client, ctx, prompts = _app(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "manual.txt").write_text("Per riavviare la caldaia tieni premuto reset.", encoding="utf-8")
    ctx.kb.index_folder(docs)
    pid = _project(client)
    _upload(client, pid, "segreto.txt", b"La caldaia del progetto ha il codice 4471.")

    _turn(client, "come riavvio la caldaia?", "free", use_kb=True)
    assert "tieni premuto reset" in prompts[-1]
    assert "4471" not in prompts[-1]  # a project's uploads are not part of the global KB
    _turn(client, "come riavvio la caldaia?", "free2")  # switch off: no KB, as before
    assert "tieni premuto reset" not in prompts[-1]
    # the global KB's status and Clear leave the projects' uploads alone
    status = client.get("/api/kb/status").json()
    assert all(not s["source_id"].startswith("proj:") for s in status["sources"]) and status["files"] == 1
    client.post("/api/kb/clear")
    assert _chunks(tmp_path, "proj:%") == 1
    assert client.get(f"/api/projects/{pid}/sources").json()["sources"][0]["state"] == "ready"


def test_a_scanned_pdf_is_unreadable(tmp_path) -> None:
    client, _ctx, _p = _app(tmp_path)
    pid = _project(client)
    row = _upload(client, pid, "planimetria.pdf", _scanned_pdf())["sources"][0]
    assert row["state"] == "unreadable"
    assert row["detail"]["reason"] == "scanned_pdf"
    assert _chunks(tmp_path, "proj:%") == 0
    summary = client.get(f"/api/projects/{pid}").json()["project"]["sources"]
    assert summary["unreadable"] == 1 and summary["total"] == 1


def test_a_large_xlsx_is_partial_with_its_coverage(tmp_path) -> None:
    client, ctx, _p = _app(tmp_path)
    pid = _project(client)
    row = _upload(client, pid, "preventivi.xlsx", _big_xlsx(7200))["sources"][0]
    assert row["state"] == "partial", row
    d = row["detail"]
    assert d["rows_read"] == MAX_XLSX_ROWS and d["rows_total"] == 7200 and d["sheets_read"] == ["Cucina"]
    assert d["chunks"] > 0
    assert pid and ctx.project_sources.scope(pid)  # a partial source is still searched


def test_a_removed_file_is_missing_and_leaves_no_stale_chunks(tmp_path) -> None:
    client, ctx, prompts = _app(tmp_path)
    pid = _project(client)
    row = _upload(client, pid, "fornitore.txt", b"Il falegname consegna le ante a marzo.")["sources"][0]
    assert _chunks(tmp_path, "proj:%") == 1
    stored = list((tmp_path / "projects" / pid / "files").iterdir())
    assert len(stored) == 1
    stored[0].unlink()  # gone from disk
    r = client.post(f"/api/projects/{pid}/sources/{row['source_ref']}/rescan")
    assert r.status_code == 200 and r.json()["source"]["state"] == "missing"
    assert _chunks(tmp_path, "proj:%") == 0
    _turn(client, "quando arrivano le ante dal falegname?", "c1", project_id=pid)
    assert "marzo" not in prompts[-1]

    # a linked folder that is gone: missing, so the project no longer searches it (the node's KB keeps its index:
    # a project never deletes it, /api/kb/index reconciles it)
    docs = tmp_path / "linked"
    docs.mkdir()
    (docs / "a.txt").write_text("Misure della parete nord: 312 cm.", encoding="utf-8")
    folder = client.post(f"/api/projects/{pid}/sources", json={"path": str(docs)}).json()["sources"][0]
    assert folder["state"] == "ready" and folder["kind"] == "folder" and folder["display_name"] == "linked"
    _turn(client, "misure parete nord", "c2", project_id=pid)
    assert "312 cm" in prompts[-1]
    (docs / "a.txt").unlink()
    docs.rmdir()
    r = client.post(f"/api/projects/{pid}/sources/{folder['source_ref']}/rescan").json()
    assert r["source"]["state"] == "missing"
    assert _chunks(tmp_path) == 1 and ctx.project_sources.scope(pid) == set()
    _turn(client, "misure parete nord", "c3", project_id=pid)
    assert "312 cm" not in prompts[-1]
    # a file removed from a folder that is still there: the folder stays ready, the file's chunks go
    docs.mkdir()
    (docs / "b.txt").write_text("Uno.", encoding="utf-8")
    (docs / "c.txt").write_text("Due.", encoding="utf-8")
    r = client.post(f"/api/projects/{pid}/sources/{folder['source_ref']}/rescan").json()
    assert r["source"]["state"] == "ready" and _chunks(tmp_path) == 2  # a.txt reconciled away by the full scan
    (docs / "c.txt").unlink()
    r = client.post(f"/api/projects/{pid}/sources/{folder['source_ref']}/rescan").json()
    assert r["source"]["state"] == "ready" and r["source"]["detail"]["files_removed"] == 1 and _chunks(tmp_path) == 1


@pytest.mark.parametrize("name", ["../evil.txt", "..\\evil.txt", "a/b.txt", "/etc/x.txt", "C:evil.txt", "..",
                                  "ok\x00.txt", "."])
def test_path_traversal_in_upload_names_is_refused(tmp_path, name) -> None:
    with pytest.raises(SourceError) as exc:
        clean_upload_name(name)
    assert exc.value.status == 400


def test_uploads_stay_inside_the_project_folder(tmp_path) -> None:
    client, _ctx, _p = _app(tmp_path)
    pid = _project(client)
    for name in ("../../escape.txt", "..\\escape.txt", "sub/escape.txt"):
        r = client.post(f"/api/projects/{pid}/sources", files=[("file", (name, b"x", "text/plain"))])
        assert r.status_code == 400, r.text
    assert [p for p in tmp_path.rglob("*") if p.is_file() and "escape" in p.name] == []
    _upload(client, pid, "ok.txt", b"x")
    files = list((tmp_path / "projects" / pid / "files").iterdir())
    assert [len(p.name) for p in files] == [64]  # stored by hash only
    assert _upload(client, pid, "virus.exe", b"MZ", status=415)
    big = b"a" * (MAX_UPLOAD_BYTES + 1)
    assert _upload(client, pid, "big.txt", big, status=413)
    # a project id that is not one never builds a path
    assert client.post("/api/projects/..%2F..%2Fx/sources", files=[("file", ("a.txt", b"x", "text/plain"))]).status_code == 404


def test_duplicates_remove_and_project_delete(tmp_path) -> None:
    client, _ctx, _p = _app(tmp_path)
    pid = _project(client)
    first = _upload(client, pid, "a.txt", b"Testo uno.")["sources"][0]
    again = _upload(client, pid, "copia.txt", b"Testo uno.")["sources"][0]
    assert again["source_ref"] == first["source_ref"] and again.get("duplicate") is True
    assert len(client.get(f"/api/projects/{pid}/sources").json()["sources"]) == 1
    second = _upload(client, pid, "b.txt", b"Testo due.")["sources"][0]
    assert client.delete(f"/api/projects/{pid}/sources/{second['source_ref']}").status_code == 200
    assert client.delete(f"/api/projects/{pid}/sources/{second['source_ref']}").status_code == 404
    assert _chunks(tmp_path, "proj:%") == 1
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    assert _chunks(tmp_path, "proj:%") == 0
    assert not (tmp_path / "projects" / pid).exists()
    with sqlite3.connect(tmp_path / "db.sqlite") as conn:
        assert conn.execute("SELECT COUNT(*) FROM project_sources").fetchone()[0] == 0
    assert client.get(f"/api/projects/{pid}/sources").status_code == 404


def test_linking_a_folder_refuses_home_and_disk_roots(tmp_path, monkeypatch) -> None:
    client, ctx, _p = _app(tmp_path)
    pid = _project(client)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    r = client.post(f"/api/projects/{pid}/sources", json={"path": str(tmp_path)})
    assert r.status_code == 400 and "Refusing" in r.json()["detail"]
    r = client.post(f"/api/projects/{pid}/sources", json={"path": Path(tmp_path).anchor})
    assert r.status_code == 400
    assert client.post(f"/api/projects/{pid}/sources", json={"folder_root_id": "0" * 16}).status_code == 404
    # a folder the KB already holds can be linked by its identity, without its path
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "x.txt").write_text("Bozza del progetto.", encoding="utf-8")
    ctx.kb.index_folder(docs)
    listing = client.get(f"/api/projects/{pid}/sources").json()
    root = listing["folders"][0]
    assert root["name"] == "docs" and root["linked"] is False and str(tmp_path) not in json.dumps(listing)
    row = client.post(f"/api/projects/{pid}/sources", json={"folder_root_id": root["root_id"]}).json()["sources"][0]
    assert row["state"] == "ready" and row["detail"]["files"] == 1
    assert client.get(f"/api/projects/{pid}/sources").json()["folders"][0]["linked"] is True
    # unlinking keeps the folder in the node's KB
    client.delete(f"/api/projects/{pid}/sources/{row['source_ref']}")
    assert _chunks(tmp_path) == 1


def test_peer_and_api_tokens_get_403_on_the_source_routes(tmp_path) -> None:
    devices = DeviceTokens(tmp_path / "devices.json")
    _, phone = devices.add("Phone")
    _, game = devices.add("Game", "api")
    _, peer = devices.add("peer box", "peer")
    client, _ctx, _p = _app(tmp_path, auth_token="owner-secret", devices_path=tmp_path / "devices.json")

    def h(t: str) -> dict:
        return {"Authorization": f"Bearer {t}"}

    pid = client.post("/api/projects", json={"name": "P"}, headers=h("owner-secret")).json()["project"]["project_id"]
    up = client.post(f"/api/projects/{pid}/sources", headers=h(phone),
                     files=[("file", ("a.txt", b"ciao", "text/plain"))])
    assert up.status_code == 200
    ref = up.json()["sources"][0]["source_ref"]
    calls = (
        ("get", f"/api/projects/{pid}/sources", {}),
        ("post", f"/api/projects/{pid}/sources", {"files": [("file", ("b.txt", b"x", "text/plain"))]}),
        ("post", f"/api/projects/{pid}/sources", {"json": {"folder_root_id": "0" * 16}}),
        ("post", f"/api/projects/{pid}/sources/{ref}/rescan", {}),
        ("delete", f"/api/projects/{pid}/sources/{ref}", {}),
    )
    for token in (game, peer):
        for method, path, kw in calls:
            assert getattr(client, method)(path, headers=h(token), **kw).status_code == 403, (token, method, path)
    assert client.get(f"/api/projects/{pid}/sources").status_code == 401
    assert client.get(f"/api/projects/{pid}/sources", headers=h(phone)).json()["summary"]["ready"] == 1


def test_the_schema_step_runs_again_without_changes(tmp_path) -> None:
    from localmesh.storage.db import SessionStore

    db = tmp_path / "db.sqlite"
    SessionStore(db)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO project_sources (source_ref, project_id, kind, kb_key, display_name, added_at)"
                     " VALUES ('ps_0000000000000000', 'p_0000000000000000', 'file', 'k', 'n', 'now')")
        conn.execute("PRAGMA user_version = 0")  # as the no-FTS5 path leaves it
    SessionStore(db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT state FROM project_sources").fetchall() == [("pending",)]


def test_names_that_only_start_with_two_dots_are_fine() -> None:
    assert clean_upload_name("..txt") == "..txt"
    assert clean_upload_name("...appunti.md") == "...appunti.md"


def _link_path(client, pid, path, status=200, headers=None):
    r = client.post(f"/api/projects/{pid}/sources", json={"path": str(path)}, headers=headers or {})
    assert r.status_code == status, r.text
    return r.json()


def test_a_rescan_in_one_project_never_wipes_a_shared_folder_from_the_node_kb(tmp_path) -> None:
    client, ctx, prompts = _app(tmp_path)
    c, d = _project(client, "C"), _project(client, "D")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "n.txt").write_text("Il quokka vive sull'isola di Rottnest.", encoding="utf-8")
    rc = _link_path(client, c, shared)["sources"][0]
    root_id = [f for f in client.get(f"/api/projects/{c}/sources").json()["folders"] if f["name"] == "shared"][0]["root_id"]
    rd = client.post(f"/api/projects/{d}/sources", json={"folder_root_id": root_id}).json()["sources"][0]
    assert rc["state"] == rd["state"] == "ready"

    shared.rename(tmp_path / "moved")
    r = client.post(f"/api/projects/{c}/sources/{rc['source_ref']}/rescan").json()
    assert r["source"]["state"] == "missing"
    # the node's KB keeps the folder; both projects see it missing and neither searches it
    assert _chunks(tmp_path) == 1 and [f["name"] for f in ctx.kb.roots()] == ["shared"]
    assert client.get(f"/api/projects/{d}/sources").json()["sources"][0]["state"] == "missing"
    assert ctx.project_sources.scope(c) == ctx.project_sources.scope(d) == set()
    _turn(client, "dove vive il quokka?", "cd", project_id=d)
    assert "Rottnest" not in prompts[-1]

    # back in place: a rescan from D makes it ready again for both
    (tmp_path / "moved").rename(shared)
    r = client.post(f"/api/projects/{d}/sources/{rd['source_ref']}/rescan").json()
    assert r["source"]["state"] == "ready"
    assert client.get(f"/api/projects/{c}/sources").json()["sources"][0]["state"] == "ready"


def test_a_folder_on_an_unmounted_drive_is_missing_and_nothing_is_removed(tmp_path) -> None:
    client, ctx, _p = _app(tmp_path)
    pid = _project(client)
    drive = tmp_path / "drive"
    docs = drive / "docs"
    docs.mkdir(parents=True)
    (docs / "a.txt").write_text("Uno.", encoding="utf-8")
    (docs / "b.txt").write_text("Due.", encoding="utf-8")
    row = _link_path(client, pid, docs)["sources"][0]
    (docs / "a.txt").unlink()
    (docs / "b.txt").unlink()
    docs.rmdir()
    drive.rmdir()  # the parent is gone too, as with a drive that is not mounted
    r = client.post(f"/api/projects/{pid}/sources/{row['source_ref']}/rescan").json()
    assert r["source"]["state"] == "missing" and _chunks(tmp_path) == 2


def test_the_upload_body_is_capped_at_one_file(tmp_path) -> None:
    from localmesh.routes_sources import _MAX_BODY

    assert _MAX_BODY == MAX_UPLOAD_BYTES + 64 * 1024
    client, _ctx, _p = _app(tmp_path)
    pid = _project(client)
    # refused on its declared length, before the body is read
    r = client.post(f"/api/projects/{pid}/sources", content=b"x",
                    headers={"Content-Type": "multipart/form-data; boundary=B", "Content-Length": str(_MAX_BODY + 1)})
    assert r.status_code == 413
    # two large files in one request: refused (the UI sends them one by one)
    big = b"riga di testo\n" * (6 * 1024 * 1024 // 14)
    r = client.post(f"/api/projects/{pid}/sources", files=[("file", ("a.txt", big + b"a", "text/plain")),
                                                           ("file", ("b.txt", big + b"b", "text/plain")),
                                                           ("file", ("c.txt", big + b"c", "text/plain")),
                                                           ("file", ("d.txt", big + b"d", "text/plain"))])
    assert r.status_code == 413, r.text


def test_five_files_of_17_mb_all_upload_one_by_one(tmp_path) -> None:
    client, _ctx, _p = _app(tmp_path)
    pid = _project(client)
    size = 17 * 1024 * 1024
    for i in range(5):
        data = (f"file {i} ".encode() + b"x" * 60 + b"\n") * (size // 69)
        assert len(data) > 16 * 1024 * 1024
        row = _upload(client, pid, f"f{i}.txt", data)["sources"][0]
        assert row["state"] in ("ready", "partial"), row
    assert client.get(f"/api/projects/{pid}/sources").json()["summary"]["total"] == 5


def _bomb_xlsx(rows: int) -> bytes:
    """A workbook written by hand: one sheet of `rows` identical rows, which deflates to almost nothing."""
    import zipfile

    ns = "http://schemas.openxmlformats.org/"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="' + ns + 'package/2006/'
                   'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
                   'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/'
                   'xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.'
                   'main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxml'
                   'formats-officedocument.spreadsheetml.worksheet+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="' + ns + 'package/2006/'
                   'relationships"><Relationship Id="rId1" Type="' + ns + 'officeDocument/2006/relationships/'
                   'officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="' + ns + 'spreadsheetml/'
                   '2006/main" xmlns:r="' + ns + 'officeDocument/2006/relationships"><sheets><sheet name="S" '
                   'sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="' + ns
                   + 'package/2006/relationships"><Relationship Id="rId1" Type="' + ns + 'officeDocument/2006/'
                   'relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        with z.open("xl/worksheets/sheet1.xml", "w") as f:
            f.write(b'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="' + ns.encode()
                    + b'spreadsheetml/2006/main"><sheetData>')
            row = b'<row><c t="inlineStr"><is><t>x</t></is></c></row>'
            for _ in range(rows // 10000):
                f.write(row * 10000)
            f.write(b"</sheetData></worksheet>")
    return buf.getvalue()


def test_an_xlsx_that_unpacks_too_large_is_refused_before_it_is_opened(tmp_path, monkeypatch) -> None:
    from localmesh.orchestrator import doc_parser

    data = _bomb_xlsx(4_500_000)  # ~220 MB of sheet XML in well under 1 MB
    assert len(data) < 2 * 1024 * 1024
    opened: list[int] = []
    monkeypatch.setattr("openpyxl.load_workbook", lambda *a, **k: opened.append(1))
    client, _ctx, _p = _app(tmp_path)
    pid = _project(client)
    row = _upload(client, pid, "bomba.xlsx", data)["sources"][0]
    assert row["state"] == "unreadable" and row["detail"]["reason"] == "too_large" and opened == []
    with pytest.raises(doc_parser.UnreadableDocument):
        doc_parser.parse_document_coverage("bomba.xlsx", data)


def test_xlsx_row_counting_stops_at_a_ceiling(tmp_path, monkeypatch) -> None:
    from localmesh.orchestrator import doc_parser

    monkeypatch.setattr(doc_parser, "MAX_XLSX_SCAN_ROWS", 6000)
    _text, _kind, cov = doc_parser.parse_document_coverage("big.xlsx", _big_xlsx(7200))
    assert cov is not None
    assert cov["rows_read"] == MAX_XLSX_ROWS and cov["rows_total"] == 6000 and cov["rows_total_more"] is True
    assert "more than 6000 rows" in _text
    # under the ceiling the count is exact, as before
    monkeypatch.setattr(doc_parser, "MAX_XLSX_SCAN_ROWS", 200_000)
    _text, _kind, cov = doc_parser.parse_document_coverage("big.xlsx", _big_xlsx(7200))
    assert cov is not None and cov["rows_total"] == 7200 and "rows_total_more" not in cov


def test_the_global_kb_still_indexes_an_ordinary_workbook(tmp_path) -> None:
    _client, ctx, _p = _app(tmp_path)
    docs = tmp_path / "fogli"
    docs.mkdir()
    (docs / "listino.xlsx").write_bytes(_big_xlsx(50))
    stats = ctx.kb.index_folder(docs)
    assert stats["files_indexed"] == 1 and stats["files_failed"] == 0 and stats["chunks_indexed"] > 0


def test_a_relative_path_starts_from_home(tmp_path, monkeypatch) -> None:
    client, _ctx, _p = _app(tmp_path)
    pid = _project(client)
    home = tmp_path / "casa"
    (home / "Documenti" / "Cucina").mkdir(parents=True)
    (home / "Documenti" / "Cucina" / "x.txt").write_text("Bozza.", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)  # the server's working folder must play no part
    row = _link_path(client, pid, "Documenti/Cucina")["sources"][0]
    assert row["state"] == "ready" and row["display_name"] == "Cucina"


def test_linking_by_path_checks_the_project_and_its_room_before_indexing(tmp_path, monkeypatch) -> None:
    from localmesh.storage import project_sources

    client, ctx, _p = _app(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "x.txt").write_text("Bozza.", encoding="utf-8")
    _link_path(client, "p_0000000000000000", docs, status=404)
    assert ctx.kb.roots() == [] and _chunks(tmp_path) == 0
    pid = _project(client)
    monkeypatch.setattr(project_sources, "MAX_SOURCES", 1)
    _upload(client, pid, "a.txt", b"uno")
    _link_path(client, pid, docs, status=409)
    assert ctx.kb.roots() == [] and _chunks(tmp_path, "proj:%") == _chunks(tmp_path)


def test_linking_by_path_needs_the_owner(tmp_path) -> None:
    devices = DeviceTokens(tmp_path / "devices.json")
    _, phone = devices.add("Phone")  # a full-scope device token
    client, ctx, _p = _app(tmp_path, auth_token="owner-secret", devices_path=tmp_path / "devices.json")
    owner = {"Authorization": "Bearer owner-secret"}
    pid = client.post("/api/projects", json={"name": "P"}, headers=owner).json()["project"]["project_id"]
    docs = tmp_path.parent / f"{tmp_path.name}-docs"  # outside the LocalMesh home (devices.json is in tmp_path)
    docs.mkdir()
    (docs / "x.txt").write_text("Bozza.", encoding="utf-8")
    _link_path(client, pid, docs, status=403, headers={"Authorization": f"Bearer {phone}"})
    assert ctx.kb.roots() == []
    _link_path(client, pid, docs, headers=owner)


def test_the_localmesh_data_folder_and_its_parents_are_never_indexed(tmp_path) -> None:
    from localmesh.storage.knowledge import KnowledgeBase

    data = tmp_path / "home" / ".localmesh"
    data.mkdir(parents=True)
    (data / "devices.json").write_text("{}", encoding="utf-8")
    kb = KnowledgeBase(db_path=data / "knowledge.db")
    for folder in (data, data.parent, tmp_path):
        with pytest.raises(ValueError, match="LocalMesh data folder"):
            kb.index_folder(folder)
    # a sibling folder is fine
    other = tmp_path / "home" / "Documenti"
    other.mkdir()
    (other / "a.txt").write_text("Uno.", encoding="utf-8")
    assert kb.index_folder(other)["files_indexed"] == 1


def test_a_folder_inside_the_data_folder_and_links_into_it_are_never_read(tmp_path) -> None:
    import os

    from localmesh.storage.knowledge import KnowledgeBase

    data = tmp_path / "home" / ".localmesh"
    (data / "uploads").mkdir(parents=True)
    (data / "uploads" / "attachment.txt").write_text("Allegato privato di un'altra chat.", encoding="utf-8")
    secret = data / "mesh_state.json"
    secret.write_text('{"peers": "segreto"}', encoding="utf-8")
    kb = KnowledgeBase(db_path=data / "knowledge.db")
    with pytest.raises(ValueError, match="LocalMesh data folder"):
        kb.index_folder(data / "uploads")
    docs = tmp_path / "home" / "Documenti"
    docs.mkdir()
    (docs / "ok.txt").write_text("Nota normale.", encoding="utf-8")
    try:
        os.symlink(secret, docs / "leak.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available here")
    assert kb.index_folder(docs)["files_indexed"] == 1
    assert "segreto" not in kb.format_context("segreto peers").text


def test_linking_a_folder_that_is_already_gone_is_missing_not_ready(tmp_path) -> None:
    client, ctx, prompts = _app(tmp_path)
    c, e = _project(client, "C"), _project(client, "E")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "n.txt").write_text("Il quokka vive sull'isola di Rottnest.", encoding="utf-8")
    rc = _link_path(client, c, shared)["sources"][0]
    root_id = [f for f in client.get(f"/api/projects/{c}/sources").json()["folders"] if f["name"] == "shared"][0]["root_id"]
    shared.rename(tmp_path / "moved")
    client.post(f"/api/projects/{c}/sources/{rc['source_ref']}/rescan")
    re_ = client.post(f"/api/projects/{e}/sources", json={"folder_root_id": root_id}).json()["sources"][0]
    assert re_["state"] == "missing"
    _turn(client, "dove vive il quokka?", "ce", project_id=e)
    assert "Rottnest" not in prompts[-1]
