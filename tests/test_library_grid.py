"""The paginated Library (#140): thumbnails made once, usage against the limits, protect-from-rotation."""

import io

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
    assert lib.prune() == 0
    u = lib.usage()
    assert u["over_limit"] is True and u["items"] == 3 and u["protected"] == 3
    # unprotecting one lets rotation bring the library back within the limits
    lib.set_protected(a["id"], False)
    assert {m["id"] for m in lib.list()} == {b["id"], c["id"]}
    assert lib.usage()["over_limit"] is False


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
