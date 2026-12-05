"""Printable parts: OpenSCAD written by a (scripted) model, rendered by the WebAssembly engine, checked here."""

from __future__ import annotations

import os
import shutil
import struct
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.runtime import cad

CUBE_STL_TRIS = [  # a closed 10 mm cube, 12 triangles
    ((0, 0, 0), (10, 10, 0), (10, 0, 0)), ((0, 0, 0), (0, 10, 0), (10, 10, 0)),
    ((0, 0, 10), (10, 0, 10), (10, 10, 10)), ((0, 0, 10), (10, 10, 10), (0, 10, 10)),
    ((0, 0, 0), (10, 0, 0), (10, 0, 10)), ((0, 0, 0), (10, 0, 10), (0, 0, 10)),
    ((0, 10, 0), (10, 10, 10), (10, 10, 0)), ((0, 10, 0), (0, 10, 10), (10, 10, 10)),
    ((0, 0, 0), (0, 0, 10), (0, 10, 10)), ((0, 0, 0), (0, 10, 10), (0, 10, 0)),
    ((10, 0, 0), (10, 10, 0), (10, 10, 10)), ((10, 0, 0), (10, 10, 10), (10, 0, 10)),
]


def _binary_stl(tris) -> bytes:
    out = bytearray(80) + struct.pack("<I", len(tris))
    for t in tris:
        out += struct.pack("<12fH", 0, 0, 0, *[c for p in t for c in p], 0)
    return bytes(out)


def test_mesh_report_measures_a_closed_cube() -> None:
    r = cad.mesh_report(_binary_stl(CUBE_STL_TRIS))
    assert r["watertight"] and r["size_mm"] == [10, 10, 10] and r["volume_cm3"] == 1.0 and r["area_cm2"] == 6.0
    assert r["fits_bed"] and r["min_z"] == 0
    opened = cad.mesh_report(_binary_stl(CUBE_STL_TRIS[:-1]))
    assert not opened["watertight"] and opened["open_edges"] == 3
    shifted = [tuple((x + 10, y + 10, z) for x, y, z in t) for t in CUBE_STL_TRIS]  # touches the first along an edge
    touching = cad.mesh_report(_binary_stl(CUBE_STL_TRIS + shifted))
    assert touching["watertight"] and touching["shared_edges"] == 1
    ascii_stl = "solid x\n" + "".join(
        "facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {p[0]} {p[1]} {p[2]}\n" for p in t) + "endloop\nendfacet\n"
        for t in CUBE_STL_TRIS) + "endsolid x\n"
    assert cad.mesh_report(ascii_stl.encode())["watertight"]
    big = cad.mesh_report(_binary_stl([tuple((x * 30, y * 30, z * 30) for x, y, z in t) for t in CUBE_STL_TRIS]))
    assert not big["fits_bed"]


def test_code_that_reads_files_is_refused() -> None:
    for bad in ('import("/etc/passwd");', "include </etc/x.scad>", "use <lib.scad>", 'surface(file="a.dat");',
                'IMPORT ( "x.stl" );'):
        with pytest.raises(cad.CadError):
            cad.check_source(bad)
    cad.check_source('// import("x") in a comment\ncube(10); /* use <x> */ echo("include <y>");')
    assert cad.extract_code("Here:\n```openscad\ncube(5);\n```\nA 5 mm cube.") == "cube(5);"
    assert cad.extract_code("no code") is None


def _engine_bin_dir(tmp_path_factory) -> Path:
    """A bin dir with the pinned engine: from the user's install, a test cache, or a fresh download."""
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    for candidate in (cad.openscad_dir(), Path.home() / ".cache" / "localmesh-test" / f"openscad-{cad.OPENSCAD_VERSION}"):
        if (candidate / "openscad.js").is_file():
            return candidate.parent
    cache = Path.home() / ".cache" / "localmesh-test"
    try:
        cad.install_openscad(cache)
    except Exception as exc:  # offline
        pytest.skip(f"cannot download OpenSCAD: {exc}")
    return cache


@pytest.fixture(scope="module")
def engine(tmp_path_factory) -> Path:
    return _engine_bin_dir(tmp_path_factory)


def test_render_exports_stl_and_3mf_and_reports_errors(engine: Path) -> None:
    ok = cad.render("$fn=48; difference(){ cube([40,30,20]); translate([2,2,2]) cube([36,26,20]); }", bin_dir=engine)
    assert ok.ok and set(ok.files) == {"stl", "3mf"} and ok.report["size_mm"] == [40, 30, 20] and ok.report["watertight"]
    bad = cad.render("cube([10,10,10];", bin_dir=engine)
    assert not bad.ok and bad.errors
    unknown = cad.render("cube(10); rounded_box(5);", bin_dir=engine)
    assert not unknown.ok and any("unknown module" in e.lower() for e in unknown.errors)
    flat = cad.render("square(10);", bin_dir=engine)
    assert not flat.ok and any("2D" in e or "no 3D" in e or "STL" in e for e in flat.errors)


def scripted(*answers):
    it = iter(answers)
    seen: list[list[dict]] = []

    def chat(messages, tools):
        seen.append([dict(m) for m in messages])
        return {"choices": [{"message": {"role": "assistant", "content": next(it)}}]}

    chat.seen = seen
    return chat


def test_job_fixes_errors_then_checks_the_size(engine: Path, tmp_path: Path) -> None:
    chat = scripted(
        "```openscad\ncube([60,40,5]\n```",  # syntax error
        "```openscad\nwidth=60; depth=40; h=5;\ncube([width, depth, h]);\n```\nA 60 x 40 x 5 mm plate.",
        "OK",
    )
    job = cad.CadJob("j1", "A flat plate 60 x 40 x 5 mm", tmp_path / "j1", bin_dir=engine)
    job.run(chat)
    assert job.status == "done", job.error
    assert [e["kind"] for e in job.events if e["kind"] in {"problem", "render"}] == ["problem", "render"]
    assert job.report["size_mm"] == [60, 40, 5] and set(job.files) == {"part.scad", "part.stl", "part.3mf"}
    assert "did not produce a printable part" in chat.seen[1][-1]["content"]
    assert "Measured: 60.0 x 40.0 x 5.0 mm" in chat.seen[2][-1]["content"] or "Measured: 60 x 40 x 5 mm" in chat.seen[2][-1]["content"]
    assert job.summary.startswith("A 60 x 40 x 5 mm plate")


def test_api_designs_a_part_and_serves_the_files(engine: Path, tmp_path: Path, monkeypatch) -> None:
    from localmesh.api import create_app

    chat = scripted("```openscad\n$fn=64; cylinder(d=20, h=10);\n```\nA 20 mm puck.", "OK")
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", agent_chat=chat, bin_dir=engine))
    assert client.get("/api/cad/status").json()["available"]
    assert client.post("/api/cad/jobs", json={"code": 'import("/etc/passwd");'}).status_code == 400
    r = client.post("/api/cad/jobs", json={"prompt": "A puck 20 mm wide, 10 mm tall"})
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]
    for _ in range(100):
        snap = client.get(f"/api/cad/jobs/{job_id}").json()
        if snap["status"] not in {"pending", "running"}:
            break
        time.sleep(0.05)
    assert snap["status"] == "done" and snap["report"]["size_mm"][2] == 10 and "cylinder" in snap["code"]
    stl = client.get(f"/api/cad/jobs/{job_id}/files/part.stl")
    assert stl.status_code == 200 and cad.mesh_report(stl.content)["watertight"]
    assert 'filename="a-puck-20-mm-wide-10-mm-tall.stl"' in stl.headers["content-disposition"]
    for _ in range(100):  # the finished part is also kept in the media library
        items = client.get("/api/library", params={"kind": "part"}).json()["items"]
        if items:
            break
        time.sleep(0.05)
    assert items and items[0]["id"] == f"part_{job_id}" and "part.stl" in items[0]["files"]
    assert client.get(f"/api/cad/jobs/{job_id}/files/..%2Fdb.sqlite").status_code == 404
    # render-only: the user's own code, no model
    r = client.post("/api/cad/jobs", json={"code": "cube(12);"})
    for _ in range(100):
        snap = client.get(f"/api/cad/jobs/{r.json()['id']}").json()
        if snap["status"] not in {"pending", "running"}:
            break
        time.sleep(0.05)
    assert snap["status"] == "done" and snap["report"]["size_mm"] == [12, 12, 12]


def test_status_without_engine(tmp_path: Path) -> None:
    st = cad.cad_status(tmp_path)
    assert st["available"] is False and st["engine"] is False
    os.environ.get("PATH")  # (node presence varies by machine)


def test_node_is_found_in_nvm_when_not_on_path(tmp_path: Path, monkeypatch) -> None:
    for v in ("v20.1.0", "v22.23.4", "v9.0.0"):
        b = tmp_path / ".nvm" / "versions" / "node" / v / "bin"
        b.mkdir(parents=True)
        (b / "node").write_text("")
    monkeypatch.setattr(cad.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(cad.shutil, "which", lambda name: None)
    monkeypatch.delenv("LOCALMESH_NODE", raising=False)
    assert Path(cad.find_node()) == tmp_path / ".nvm" / "versions" / "node" / "v22.23.4" / "bin" / "node"
    monkeypatch.setenv("LOCALMESH_NODE", str(tmp_path / ".nvm/versions/node/v20.1.0/bin/node"))
    assert Path(cad.find_node()) == tmp_path / ".nvm" / "versions" / "node" / "v20.1.0" / "bin" / "node"
