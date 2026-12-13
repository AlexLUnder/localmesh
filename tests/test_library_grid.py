"""The paginated Library (#140): thumbnails made once, usage against the limits, protect-from-rotation."""

import io
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.storage.library import THUMB_NAME, THUMB_SIZE, MediaLibrary


def _png(w: int = 800, h: int = 600) -> bytes:
    Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 120, 90)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path):
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite")
    return TestClient(app), app.state.ctx.library


def test_thumb_generated_once_and_cached(client):
    c, lib = client
    pytest.importorskip("PIL")
    from PIL import Image

    item = lib.add("image", "a green field", {"image.png": _png()})
    r = c.get(f"/api/library/{item['id']}/thumb")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/webp"
    with Image.open(io.BytesIO(r.content)) as im:
        assert max(im.size) <= THUMB_SIZE
        assert im.size == (320, 240)
    thumb = lib.root / item["id"] / THUMB_NAME
    assert thumb.is_file()
    mtime = thumb.stat().st_mtime_ns
    assert c.get(f"/api/library/{item['id']}/thumb").content == r.content
    assert thumb.stat().st_mtime_ns == mtime  # served from the cache, not made again
    # the thumbnail is not one of the item's files and is not reachable through /files
    assert THUMB_NAME not in c.get(f"/api/library/{item['id']}").json()["files"]
    assert c.get(f"/api/library/{item['id']}/files/{THUMB_NAME}").status_code == 404


@pytest.mark.parametrize("kind,files", [("video", {"video.mp4": b"\x00" * 10}), ("music", {"song.mp3": b"ID3"}),
                                        ("part", {"part.stl": b"solid x"})])
def test_no_thumb_for_other_kinds(client, kind, files):
    c, lib = client
    item = lib.add(kind, "x", files)
    assert c.get(f"/api/library/{item['id']}/thumb").status_code == 404


def test_thumb_unknown_item_and_without_pillow(client, monkeypatch):
    c, lib = client
    assert c.get("/api/library/image_doesnotexist/thumb").status_code == 404
    assert c.get("/api/library/bad%20id/thumb").status_code == 404
    item = lib.add("image", "x", {"image.png": b"not really a png"})
    assert c.get(f"/api/library/{item['id']}/thumb").status_code == 404  # unreadable: no thumbnail, no crash
    import builtins

    real_import = builtins.__import__

    def no_pil(name, *a, **kw):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no Pillow")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    item2 = lib.add("image", "y", {"image.png": b"\x89PNG"})
    assert c.get(f"/api/library/{item2['id']}/thumb").status_code == 404


def test_usage_numbers(client):
    c, lib = client
    lib.max_items, lib.max_bytes = 10, 1000
    a = lib.add("image", "a", {"image.png": b"x" * 100})
    lib.add("music", "b", {"song.mp3": b"y" * 50})
    lib.set_protected(a["id"], True)
    u = c.get("/api/library/usage").json()
    assert u == {"items": 2, "bytes": 150, "max_items": 10, "max_bytes": 1000, "protected": 1, "over_limit": False}


def test_protected_item_survives_rotation(tmp_path):
    lib = MediaLibrary(tmp_path / "lib", max_items=2)
    first = lib.add("image", "keep me", {"image.png": b"1"})
    second = lib.add("image", "old", {"image.png": b"2"})
    lib.set_protected(first["id"], True)
    third = lib.add("image", "new", {"image.png": b"3"})
    ids = {m["id"] for m in lib.list()}
    assert ids == {first["id"], third["id"]}  # the oldest unprotected one went, the protected one stayed
    assert second["id"] not in ids
    assert lib.get(first["id"])["protected"] is True


def test_all_protected_over_limit_deletes_nothing(tmp_path):
    lib = MediaLibrary(tmp_path / "lib", max_items=2, max_bytes=10_000)
    a = lib.add("image", "a", {"image.png": b"1"})
    b = lib.add("image", "b", {"image.png": b"2"})
    lib.set_protected(a["id"], True)
    lib.set_protected(b["id"], True)
    c = lib.add("image", "c", {"image.png": b"3"})  # a new result is never thrown away on arrival
    assert {m["id"] for m in lib.list()} == {a["id"], b["id"], c["id"]}
    lib.set_protected(c["id"], True)
    assert lib.prune() == []
    u = lib.usage()
    assert u["over_limit"] is True and u["items"] == 3 and u["protected"] == 3
    # unprotecting one never deletes it on the spot; the next result added brings rotation back
    lib.set_protected(a["id"], False)
    assert {m["id"] for m in lib.list()} == {a["id"], b["id"], c["id"]}
    d = lib.add("image", "d", {"image.png": b"4"})
    assert {m["id"] for m in lib.list()} == {b["id"], c["id"], d["id"]}


def test_size_limit_skips_protected(tmp_path):
    lib = MediaLibrary(tmp_path / "lib", max_bytes=250)
    big = lib.add("video", "big", {"video.mp4": b"v" * 200})
    lib.set_protected(big["id"], True)
    small = lib.add("image", "small", {"image.png": b"i" * 40})
    lib.add("image", "newer", {"image.png": b"i" * 40})  # 280 > 250: the unprotected `small` goes
    ids = {m["id"] for m in lib.list()}
    assert big["id"] in ids and small["id"] not in ids


def test_patch_validation(client):
    c, lib = client
    item = lib.add("image", "x", {"image.png": b"1"})
    url = f"/api/library/{item['id']}"
    r = c.patch(url, json={"protected": True})
    assert r.status_code == 200 and r.json()["protected"] is True
    assert c.get(url).json()["protected"] is True
    assert c.get("/api/library").json()["items"][0]["protected"] is True
    assert c.patch(url, json={"protected": False}).json()["protected"] is False
    for bad in ({}, {"protected": "yes"}, {"protected": 1}, {"protected": None}, {"protected": True, "x": 1}, []):
        assert c.patch(url, json=bad).status_code == 422, bad
    assert c.patch("/api/library/image_nosuchitem", json={"protected": True}).status_code == 404
    assert c.patch("/api/library/bad%20id", json={"protected": True}).status_code == 404


# -- review findings on #170 -------------------------------------------------------------------------------


def test_unprotect_never_deletes_immediately(tmp_path):
    lib = MediaLibrary(tmp_path / "lib", max_items=1)
    a = lib.add("image", "a", {"image.png": b"1"})
    lib.set_protected(a["id"], True)
    b = lib.add("image", "b", {"image.png": b"2"})  # over the limit: b is kept as the new result
    lib.set_protected(b["id"], True)
    meta = lib.set_protected(a["id"], False)
    assert meta["protected"] is False
    assert lib.get(a["id"]) is not None  # still there after the click
    assert lib.usage()["over_limit"] is True


def test_unprotect_route_keeps_the_item(client):
    c, lib = client
    lib.max_items = 1
    a = lib.add("image", "a", {"image.png": b"1"})
    c.patch(f"/api/library/{a['id']}", json={"protected": True})
    lib.add("image", "b", {"image.png": b"2"})
    assert c.patch(f"/api/library/{a['id']}", json={"protected": False}).status_code == 200
    assert c.get(f"/api/library/{a['id']}").status_code == 200


def test_prune_rechecks_protection_under_the_lock(tmp_path, monkeypatch):
    """An item protected after prune took its snapshot is not deleted."""
    lib = MediaLibrary(tmp_path / "lib", max_items=10)
    old = lib.add("image", "old", {"image.png": b"1"})
    new = lib.add("image", "new", {"image.png": b"2"})
    lib.max_items = 1  # two items over the limit; `old` is protected between the snapshot and the deletion
    real_all = lib._all

    def snapshot_then_protect():
        items = real_all()
        lib.set_protected(old["id"], True)
        return items

    monkeypatch.setattr(lib, "_all", snapshot_then_protect)
    assert len(lib.prune()) == 1
    assert lib.get(old["id"]) is not None and lib.get(old["id"])["protected"] is True
    assert lib.get(new["id"]) is None


def test_two_concurrent_adds_keep_each_other(tmp_path, monkeypatch):
    lib = MediaLibrary(tmp_path / "lib", max_items=2)
    kept = [lib.add("image", f"p{i}", {"image.png": b"x"}) for i in range(2)]
    for m in kept:
        lib.set_protected(m["id"], True)
    # both adds are written before either prunes (results finishing at the same moment)
    barrier = threading.Barrier(2, timeout=10)
    real_prune = lib.prune

    def prune_after_both(**kw):
        barrier.wait()
        return real_prune(**kw)

    monkeypatch.setattr(lib, "prune", prune_after_both)
    out: list[dict] = []
    threads = [threading.Thread(target=lambda i=i: out.append(lib.add("image", f"new{i}", {"image.png": b"y"})))
               for i in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    ids = {m["id"] for m in lib.list()}
    assert {m["id"] for m in out} <= ids, "a new result was deleted by the other one's rotation"
    assert len(ids) == 4 and lib.usage()["over_limit"] is True


def test_items_created_after_keep_from_are_not_pruned(tmp_path):
    lib = MediaLibrary(tmp_path / "lib", max_items=1)
    a = lib.add("image", "a", {"image.png": b"1"})
    lib.max_items = 10
    b = lib.add("image", "b", {"image.png": b"2"})
    lib.max_items = 1
    assert lib.prune(keep_from=a["created"]) == []  # both created at/after keep_from
    assert len(lib.prune(keep_from=b["created"])) == 1 and lib.get(a["id"]) is None


def test_readding_an_item_keeps_protection(tmp_path):
    lib = MediaLibrary(tmp_path / "lib")
    a = lib.add("video", "clip", {"video.mp4": b"1"}, item_id="video_job12345")
    lib.set_protected(a["id"], True)
    again = lib.add("video", "clip", {"video.mp4": b"22"}, item_id="video_job12345")
    assert again["protected"] is True and lib.get("video_job12345")["protected"] is True
    assert "protected" not in lib.add("video", "other", {"video.mp4": b"3"})


def _image_bytes(mode: str, size=(800, 600), fmt="PNG", **save) -> bytes:
    Image = pytest.importorskip("PIL.Image")
    im = Image.new(mode, size)
    buf = io.BytesIO()
    im.save(buf, fmt, **save)
    return buf.getvalue()


def test_thumb_failure_is_cached(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    from PIL import Image

    lib = MediaLibrary(tmp_path / "lib")
    item = lib.add("image", "broken", {"image.png": b"\x89PNG\r\n\x1a\n not an image"})
    assert lib.thumb_path(item["id"]) is None
    assert (lib.root / item["id"] / ".thumb.none").exists()
    calls = []
    monkeypatch.setattr(Image, "open", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(OSError("x")))
    assert lib.thumb_path(item["id"]) is None
    assert calls == []  # not decoded again


def test_thumb_decompression_bomb_and_huge_sources(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    from PIL import Image

    lib = MediaLibrary(tmp_path / "lib")
    item = lib.add("image", "bomb", {"image.png": _image_bytes("RGB", (400, 300))})
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # 120000 px > 2x the limit: DecompressionBombError
    assert lib.thumb_path(item["id"]) is None
    monkeypatch.undo()
    import localmesh.storage.library as libmod

    monkeypatch.setattr(libmod, "THUMB_MAX_PIXELS", 100_000)
    big = lib.add("image", "big", {"image.png": _image_bytes("RGB", (400, 300))})
    assert lib.thumb_path(big["id"]) is None  # 120000 px: skipped from the header size


def test_thumb_keeps_transparency_and_exif_orientation(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    lib = MediaLibrary(tmp_path / "lib")
    # palette PNG with a transparent colour
    pal = Image.new("P", (400, 400), 0)
    pal.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    buf = io.BytesIO()
    pal.save(buf, "PNG", transparency=0)
    item = lib.add("image", "transparent", {"image.png": buf.getvalue()})
    with Image.open(lib.thumb_path(item["id"])) as im:
        assert im.mode == "RGBA" and im.getpixel((5, 5))[3] == 0
    # a JPEG 600x300 rotated by EXIF (orientation 6): the thumbnail is upright, 160x320
    src = Image.new("RGB", (600, 300), (200, 30, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    src.save(buf, "JPEG", exif=exif)
    jpg = lib.add("image", "rotated", {"image.jpg": buf.getvalue()})
    with Image.open(lib.thumb_path(jpg["id"])) as im:
        assert im.size == (160, 320)


def test_prune_sweeps_thumbnail_leftovers(tmp_path):
    import os
    import time as _time

    lib = MediaLibrary(tmp_path / "lib")
    item = lib.add("image", "x", {"image.png": b"1"})
    d = lib.root / item["id"]
    stale = d / ".thumb-deadbeef.webp"
    stale.write_bytes(b"x")
    old = _time.time() - 7200
    os.utime(stale, (old, old))
    fresh = d / ".thumb-cafebabe.webp"
    fresh.write_bytes(b"x")  # maybe being written right now: left alone
    orphan = lib.root / "image_orphan1234"
    orphan.mkdir()
    (orphan / ".thumb.webp").write_bytes(b"x")
    lib.prune()
    assert not stale.exists() and fresh.exists() and not orphan.exists()
    assert lib.get(item["id"]) is not None


def test_hub_cleanup_on_activity_and_warning_text():
    """show("activity") drops the Library's loads and object URLs like close(); the warning does not claim
    that only protected items are left."""
    src = (Path(__file__).resolve().parents[1] / "src" / "localmesh" / "ui" / "hub.js").read_text(encoding="utf-8")
    show = src[src.index("function show(which)"):src.index("function close()")]
    activity = show[show.index('if (which === "activity")'):show.index("} else {")]
    for call in ("libGen += 1", "freeBlobs()", "resetLazy(body)"):
        assert call in activity, call
    assert "only protected items are left" not in src
    assert "removed when the next new result is saved" in src
