"""Photo to clip (#155): format, quality, crop and seed of a clip made from a photo.

The crop chosen in the sheet is applied on the server before the first frame reaches the video worker; bad input
is a 4xx, never a 500; the effective parameters are stored so Retry and "same settings again" make the same clip.
"""

from __future__ import annotations

import base64
import io
import math
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from localmesh.api import create_app
from localmesh.runtime.gpu_governor import GpuGovernor
from localmesh.runtime.video_crop import (CropError, ReferenceStore, clip_size, default_crop, first_frame,
                                          quality_params, validate_crop)


def _png(w: int, h: int, split: str = "lr") -> bytes:
    """A photo whose left (or top) half is red and the other half blue: a crop shows which part was kept."""
    img = Image.new("RGB", (w, h), (0, 0, 255))
    box = (0, 0, w // 2, h) if split == "lr" else (0, 0, w, h // 2)
    img.paste((255, 0, 0), box)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeTenant:  # the tests do not import each other (CI does not import tests as a package)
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


class FakeVideo(FakeTenant):
    def __init__(self) -> None:
        super().__init__("video")
        self.bodies: list[dict] = []
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()

    def generate(self, body):
        self.bodies.append(body)
        self.started.set()
        self.gate.wait(10)
        return b"\x00\x00\x00\x18ftypmp42fake"

    def progress(self):
        return 0.5

    def cancel(self):
        return None


def _gov(video):
    return GpuGovernor({"llm": FakeTenant("llm", loaded=True), "video": video}, "llm", min_default_s=0, quiet_s=0,
                       log=lambda m: None, background=False)


def _app(tmp_path, video):
    return create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=_gov(video))


def _wait(fn, done, tries=300):
    out = None
    for _ in range(tries):
        out = fn()
        if done(out):
            return out
        time.sleep(0.02)
    return out


def _frame(body) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(body["image_base64"])))


# -- the maths -----------------------------------------------------------------------------------------------
def test_the_default_crop_is_the_largest_centred_one_of_the_format() -> None:
    assert default_crop(1600, 900, 9 / 16) == pytest.approx({"x": (1 - 0.31640625) / 2, "y": 0, "w": 0.31640625, "h": 1})
    c = default_crop(900, 1600, 16 / 9)  # a portrait photo to a landscape clip: full width, a band of the height
    assert c["x"] == 0 and c["w"] == 1 and c["h"] == pytest.approx((900 * 9 / 16) / 1600, abs=1e-6)
    assert c["y"] == pytest.approx((1 - c["h"]) / 2, abs=1e-6)
    assert default_crop(1000, 1000, 1.0) == {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}


def test_a_valid_crop_becomes_the_pixel_box() -> None:
    stored, box = validate_crop({"x": 0, "y": 0, "w": 0.31640625, "h": 1}, 1600, 900, 9 / 16)
    assert box == (0, 0, 506, 900) and stored["x"] == 0
    # a fraction rounded in the browser may overshoot by a hair: clamped, not refused
    stored, box = validate_crop({"x": 0.68365, "y": 0, "w": 0.31640625, "h": 1.00001}, 1600, 900, 9 / 16)
    assert box[2] == 1600 and box[3] == 900 and stored["h"] <= 1


@pytest.mark.parametrize("crop, why", [
    ("0,0,1,1", "object"),
    ({"x": 0, "y": 0, "w": 0.3}, "number"),  # h missing
    ({"x": "0", "y": 0, "w": 0.3, "h": 1}, "number"),
    ({"x": True, "y": 0, "w": 0.3, "h": 1}, "number"),
    ({"x": float("nan"), "y": 0, "w": 0.3, "h": 1}, "finite"),
    ({"x": float("inf"), "y": 0, "w": 0.3, "h": 1}, "finite"),
    ({"x": -0.1, "y": 0, "w": 0.3, "h": 1}, "inside"),
    ({"x": 0.8, "y": 0, "w": 0.31640625, "h": 1}, "inside"),
    ({"x": 0, "y": 0.2, "w": 0.31640625, "h": 1}, "inside"),
    ({"x": 0, "y": 0, "w": 0, "h": 1}, "inside"),
    ({"x": 0, "y": 0, "w": 0.02, "h": 0.064}, "too small"),
    ({"x": 0, "y": 0, "w": 0.5, "h": 1}, "shape"),  # 800x900 is not 9:16
    ({"x": 0, "y": 0, "w": 0.3, "h": 1, "zoom": 2}, "unknown"),
])
def test_a_bad_crop_is_refused_with_a_reason(crop, why) -> None:
    with pytest.raises(CropError, match=why):
        validate_crop(crop, 1600, 900, 9 / 16)


def test_sizes_and_qualities() -> None:
    assert clip_size(16, 9) == (1280, 704) and clip_size(9, 16) == (704, 1280)
    assert clip_size(16, 9, (544, 960)) == (960, 544) and clip_size(9, 16, (544, 960)) == (544, 960)
    w, h = clip_size(1, 1)
    assert w == h and w % 32 == 0 and w * h <= 704 * 1280
    assert quality_params("draft")[:2] == (20, (544, 960)) and quality_params("final")[:2] == (40, (704, 1280))
    assert quality_params(None) == (30, (704, 1280), None) and quality_params("high")[0] == 50
    with pytest.raises(CropError):
        quality_params("ultra")


def test_the_first_frame_is_exactly_the_part_of_the_photo_the_preview_kept() -> None:
    photo = _png(1600, 900)  # left half red, right half blue
    left, info = first_frame(photo, "9:16", {"x": 0, "y": 0, "w": 0.31640625, "h": 1})
    img = Image.open(io.BytesIO(left))
    assert img.size == (506, 900) and img.getpixel((250, 450)) == (255, 0, 0)
    right, info = first_frame(photo, "9:16", {"x": 1 - 0.31640625, "y": 0, "w": 0.31640625, "h": 1})
    assert Image.open(io.BytesIO(right)).getpixel((250, 450)) == (0, 0, 255)
    assert info["aspect"] == "9:16" and info["crop_px"] == [506, 900] and info["source"] == [1600, 900]
    # no crop: the centred one; the photo's own format: the whole photo
    _, info = first_frame(photo, "1:1", None)
    assert info["crop"] == pytest.approx({"x": 0.21875, "y": 0, "w": 0.5625, "h": 1})
    _, info = first_frame(photo, "source", None)
    assert info["crop"] == {"x": 0, "y": 0, "w": 1, "h": 1} and math.isclose(info["ratio"], 16 / 9)
    with pytest.raises(CropError, match="readable"):
        first_frame(b"not an image", "1:1", None)


def test_the_reference_store_keeps_photos_by_content_and_refuses_bad_ids(tmp_path) -> None:
    refs = ReferenceStore(tmp_path / "refs", max_files=2)
    a = refs.put(b"a")
    assert refs.put(b"a") == a and refs.get(a) == b"a"
    refs.put(b"b")
    time.sleep(0.01)
    refs.put(b"c")  # the oldest goes
    assert len(list((tmp_path / "refs").glob("*.img"))) == 2
    for bad in ("../../etc/passwd", "A" * 32, 5, None):
        with pytest.raises(CropError):
            refs.get(bad)


# -- the route -----------------------------------------------------------------------------------------------
def test_a_clip_from_a_library_photo_uses_the_crop_format_quality_and_seed(tmp_path) -> None:
    video = FakeVideo()
    app = _app(tmp_path, video)
    client = TestClient(app)
    app.state.ctx.library.add("image", "a boat", {"image.png": _png(1600, 900)}, item_id="image_boat0001")
    crop = {"x": 1 - 0.31640625, "y": 0, "w": 0.31640625, "h": 1}
    r = client.post("/v1/videos", json={"prompt": "the boat sails away", "seconds": "2", "aspect": "9:16",
                                        "quality": "draft", "seed": 1234, "crop": crop,
                                        "input_reference_library_id": "image_boat0001"})
    assert r.status_code == 200, r.text
    vid = r.json()["id"]
    snap = _wait(lambda: client.get(f"/v1/videos/{vid}").json(), lambda s: s["status"] == "completed")
    body = video.bodies[0]
    assert (body["width"], body["height"], body["steps"], body["seed"], body["num_frames"]) == (544, 960, 20, 1234, 49)
    frame = _frame(body)
    assert frame.size == (506, 900) and frame.getpixel((250, 450)) == (0, 0, 255)  # the right part, as previewed
    st = snap["settings"]
    assert st["aspect"] == "9:16" and st["quality"] == "draft" and st["seed"] == 1234 and st["seconds"] == 2
    assert st["crop"] == pytest.approx(crop) and st["model"] == "wan2.2-ti2v-5b" and st["size"] == "544x960"
    assert st["source_library_id"] == "image_boat0001" and len(st["input_reference_id"]) == 32
    # the library item keeps them (after a restart the clip is rebuilt from it)
    item = client.get(f"/api/library/{vid}").json()
    assert item["extra"]["settings"] == st
    assert app.state.ctx._video_from_library(vid)["settings"] == st
    # the job log keeps the request Retry sends again
    req = app.state.ctx.job_log.get(vid)["request"]
    assert req["seed"] == 1234 and req["aspect"] == "9:16" and req["crop"] == st["crop"]
    assert req["input_reference_id"] == st["input_reference_id"] and app.state.ctx.job_log.get(vid)["retryable"]

    # "same settings again": the stored settings sent back give the very same first frame and parameters
    again = {k: st[k] for k in ("prompt", "aspect", "crop", "seconds", "quality", "seed", "input_reference_id")}
    r = client.post("/v1/videos", json=again)
    assert r.status_code == 200, r.text
    _wait(lambda: client.get(f"/v1/videos/{r.json()['id']}").json(), lambda s: s["status"] == "completed")
    b2 = video.bodies[1]
    assert {k: b2[k] for k in ("width", "height", "steps", "seed", "num_frames", "image_base64")} == \
        {k: body[k] for k in ("width", "height", "steps", "seed", "num_frames", "image_base64")}


def test_without_a_seed_one_is_chosen_and_kept(tmp_path) -> None:
    video = FakeVideo()
    client = TestClient(_app(tmp_path, video))
    vid = client.post("/v1/videos", json={"prompt": "rain", "seconds": "1", "aspect": "1:1"}).json()["id"]
    snap = _wait(lambda: client.get(f"/v1/videos/{vid}").json(), lambda s: s["status"] == "completed")
    seed = snap["settings"]["seed"]
    assert isinstance(seed, int) and video.bodies[0]["seed"] == seed and snap["size"] == "928x928"
    assert video.bodies[0]["image_base64"] is None and snap["settings"]["crop"] is None


def test_a_photo_sent_inline_is_kept_so_the_clip_can_be_retried(tmp_path) -> None:
    video = FakeVideo()
    app = _app(tmp_path, video)
    client = TestClient(app)
    photo = "data:image/png;base64," + base64.b64encode(_png(900, 1600, "tb")).decode()
    vid = client.post("/v1/videos", json={"prompt": "zoom out", "seconds": "1", "aspect": "16:9",
                                          "input_reference_base64": photo}).json()["id"]
    snap = _wait(lambda: client.get(f"/v1/videos/{vid}").json(), lambda s: s["status"] == "completed")
    assert _frame(video.bodies[0]).size == (900, 506)  # the centred band of the portrait photo
    assert snap["size"] == "1280x704" and app.state.ctx.job_log.get(vid)["retryable"]


@pytest.mark.parametrize("extra, status", [
    ({"aspect": "4:3"}, 400),
    ({"quality": "ultra"}, 400),
    ({"aspect": "9:16", "crop": {"x": 0.9, "y": 0, "w": 0.5, "h": 1}}, 400),
    ({"aspect": "9:16", "crop": {"x": 0, "y": 0, "w": 0.9, "h": 1}}, 400),  # not 9:16
    ({"aspect": "9:16", "crop": "all"}, 400),
    ({"aspect": "9:16", "crop": {"x": None, "y": 0, "w": 0.3, "h": 1}}, 400),
    ({"crop": {"x": 0, "y": 0, "w": 1, "h": 1}}, 400),  # a crop without its format
    ({"aspect": "9:16", "input_reference_library_id": "image_nope"}, 400),
    ({"aspect": "9:16", "input_reference_library_id": "../../secret"}, 400),
    ({"aspect": "9:16", "input_reference_id": "0" * 32}, 400),  # not kept
    ({"aspect": "9:16", "input_reference_id": "../x"}, 400),
    ({"aspect": "9:16", "input_reference_base64": "%%%not base64%%%"}, 400),
    ({"aspect": "9:16", "input_reference_base64": base64.b64encode(b"just text").decode()}, 400),
    ({"input_reference_base64": base64.b64encode(b"just text").decode()}, 400),
    ({"aspect": "9:16", "input_reference_library_id": "image_boat0001",
      "input_reference_base64": base64.b64encode(b"x").decode()}, 400),  # two references
    ({"seconds": "99"}, 400),
    ({"seconds": "many"}, 400),
    ({"seed": -1}, 400),
    ({"aspect": "x" * 100}, 400),
    ({"aspect": "source"}, 400),  # the photo's own format without a photo (was a 500)
    ({"aspect": "original"}, 400),
])
def test_bad_input_is_refused_with_4xx_and_nothing_is_queued(tmp_path, extra, status) -> None:
    video = FakeVideo()
    app = _app(tmp_path, video)
    app.state.ctx.library.add("image", "a boat", {"image.png": _png(1600, 900)}, item_id="image_boat0001")
    client = TestClient(app, raise_server_exceptions=False)
    r = client.post("/v1/videos", json={"prompt": "a clip", "seconds": "1", **extra})
    assert r.status_code == status, r.text
    assert app.state.ctx.video_jobs == {} and video.bodies == []


def test_a_library_item_that_is_not_an_image_is_refused(tmp_path) -> None:
    app = _app(tmp_path, FakeVideo())
    app.state.ctx.library.add("music", "a song", {"song.mp3": b"ID3"}, item_id="music_song0001")
    r = TestClient(app).post("/v1/videos", json={"prompt": "x", "seconds": "1", "aspect": "1:1",
                                                "input_reference_library_id": "music_song0001"})
    assert r.status_code == 400 and "library" in r.json()["error"]["message"]


def test_the_media_status_says_what_the_sheet_may_offer(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALMESH_VIDEO_MAX_SECONDS", "4")
    v = TestClient(_app(tmp_path, FakeVideo())).get("/api/media").json()["video"]
    assert v["max_seconds"] == 4 and v["aspects"] == ["16:9", "9:16", "1:1", "source"]
    assert v["qualities"]["draft"] == {"steps": 20, "size": "960x544"} and v["qualities"]["final"]["steps"] == 40


def test_retry_of_an_interrupted_clip_sends_the_same_photo_crop_and_seed(tmp_path) -> None:
    video = FakeVideo()
    video.gate.clear()  # still rendering when LocalMesh stops
    app = _app(tmp_path, video)
    with TestClient(app) as client:
        app.state.ctx.library.add("image", "a boat", {"image.png": _png(1600, 900)}, item_id="image_boat0001")
        vid = client.post("/v1/videos", json={"prompt": "the boat", "seconds": "1", "aspect": "9:16",
                                              "quality": "final", "crop": {"x": 0, "y": 0, "w": 0.31640625, "h": 1},
                                              "input_reference_library_id": "image_boat0001"}).json()["id"]
        assert video.started.wait(5)
        first = dict(video.bodies[0])
    app.state.ctx.video_jobs[vid]["_cancel"].set()
    video.gate.set()
    # the library item is gone meanwhile: the kept photo still makes the same clip
    app.state.ctx.library.delete("image_boat0001")

    video2 = FakeVideo()
    client2 = TestClient(_app(tmp_path, video2))
    entry = next(j for j in client2.get("/api/jobs").json()["jobs"] if j["id"] == vid)
    assert entry["status"] == "interrupted" and entry["retryable"] is True
    r = client2.post(f"/api/jobs/video/{vid}/retry")
    assert r.status_code == 200, r.text
    new_id = r.json()["id"]
    snap = _wait(lambda: client2.get(f"/v1/videos/{new_id}").json(), lambda s: s["status"] == "completed")
    again = video2.bodies[0]
    for k in ("width", "height", "steps", "seed", "num_frames", "image_base64"):
        assert again[k] == first[k], k
    assert snap["settings"]["source_library_id"] == "image_boat0001" and snap["settings"]["quality"] == "final"


def test_line_wrapped_base64_is_accepted(tmp_path) -> None:
    video = FakeVideo()
    app = _app(tmp_path, video)
    client = TestClient(app)
    wrapped = base64.encodebytes(_png(900, 1600, "tb")).decode()  # newlines every 76 characters
    r = client.post("/v1/videos", json={"prompt": "zoom", "seconds": "1", "aspect": "16:9",
                                        "input_reference_base64": wrapped})
    assert r.status_code == 200, r.text


def test_the_reference_store_never_leaves_an_empty_file_and_parallel_puts_work(tmp_path) -> None:
    import threading

    from localmesh.runtime.video_crop import ReferenceStore

    store = ReferenceStore(tmp_path / "refs", max_files=5)
    data = _png(64, 64)
    errors: list[Exception] = []

    def put() -> None:
        try:
            store.put(data)
        except Exception as exc:  # pragma: no cover - the failure being tested
            errors.append(exc)

    threads = [threading.Thread(target=put) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    ref = store.put(data)
    assert store.get(ref) == data
    assert not list((tmp_path / "refs").glob("*.tmp"))
