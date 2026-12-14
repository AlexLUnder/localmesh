"""GPU queue estimates (D12): an interval learned from this node's own finished jobs of the same kind and settings
bucket, shown only after 5 comparable jobs, kept with the job so it can be scored against the real time."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import threading

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.storage import estimates as est
from localmesh.storage.jobs import JobLog, PhaseClock
from localmesh.routes_music import song_bucket
from test_media_chat import FakeMusic, FakeVideo, _gov, _wait  # tests/ is on sys.path (rootdir conftest)

UI = Path(__file__).resolve().parents[1] / "src" / "localmesh" / "ui"


def _run(jl: JobLog, job_id: str, secs: float, *, kind="video", bucket="b", state="completed", stop="",
         queue=1.0, detail="", at=1000.0) -> None:
    """A finished job on a fake clock: queue, generate (secs - 2), save (2)."""
    now = [at]
    jl.create(job_id, kind, state="running", bucket=bucket, created_at=at)
    clock = PhaseClock(jl, job_id, clock=lambda: now[0], mono=lambda: now[0])
    for name, dur in (("queue", queue), ("generate", secs - 2), ("save", 2.0)):
        clock.start(name, detail if name == "queue" else "")
        now[0] += dur
    clock.end()
    jl.update(job_id, state=state, stop_state=stop, finished_at=now[0])


# -- the interval itself -------------------------------------------------------------------------------------------
def test_fewer_than_five_samples_give_no_number() -> None:
    assert est.MIN_SAMPLES == 5
    assert est.interval([]) is None
    assert est.interval([60, 62, 65, 70]) is None
    assert est.interval([60, 62, 65, 70, 0, None]) is None  # nothing measured is not a sample
    assert est.interval([60, 62, 65, 70, 75]) == {"low_s": 60, "high_s": 75, "samples": 5}


def test_the_interval_is_rounded_outwards_to_friendly_values() -> None:
    assert est.friendly(42, 53) == (40, 55)  # seconds: 5 s steps
    assert est.friendly(125, 170) == (120, 180)  # minutes: "2–3 min"
    assert est.friendly(50, 100) == (50, 120)  # "50 s – 2 min"
    assert est.friendly(120, 120) == (120, 180)  # never empty
    assert est.friendly(40, 40) == (40, 45)
    assert est.friendly(87, 88) == (85, 120)  # 90 s and above is minutes: never "90 s"


def test_outliers_do_not_widen_the_interval() -> None:
    samples = [100.0 + i for i in range(28)] + [900.0, 5.0]  # one stuck render, one that crashed early
    e = est.interval(samples)
    assert e == {"low_s": 60, "high_s": 180, "samples": 30}  # 10th to 90th percentile: 102 to 125 s
    assert est.interval([30.0] * 40 + [900.0] * 10)["samples"] == 30  # only the newest 30 count
    assert est.interval([30.0] * 30 + [900.0] * 10)["high_s"] == 35  # (newest first; never an empty interval)


def test_the_wait_behind_other_jobs_adds_what_is_left_of_them() -> None:
    render = {"low_s": 120, "high_s": 180, "samples": 6}
    e = est.with_queue(render, [(120, 180, 60.0), (40, 55, 0.0)])
    # 120 + 60 + 40 = 220 s -> 3 min; 180 + 120 + 55 = 355 s -> 6 min
    assert e == {"low_s": 180, "high_s": 360, "samples": 6, "covers": "queue", "ahead": 2, "render": [120, 180]}


def test_a_real_time_is_scored_in_the_terms_of_its_estimate() -> None:
    phases = [{"phase": "prompt", "duration_s": 20.0}, {"phase": "queue", "duration_s": 30.0},
              {"phase": "load", "duration_s": 40.0}, {"phase": "generate", "duration_s": 100.0}]
    assert est.took(phases) == 140.0
    assert est.took(phases, "queue") == 170.0
    assert est.took([*phases, {"phase": "save", "duration_s": None}]) is None  # not measured: not scored
    assert est.inside({"low_s": 120, "high_s": 180}, 140.0) is True
    assert est.inside({"low_s": 120, "high_s": 180}, 180.0) is True
    assert est.inside({"low_s": 120, "high_s": 180}, 181.0) is False
    assert est.inside(None, 140.0) is None


# -- the job log -----------------------------------------------------------------------------------------------------
def test_buckets_and_excluded_jobs(tmp_path) -> None:
    jl = JobLog(tmp_path / "jobs.db")
    for i in range(4):
        _run(jl, f"a{i}", 100 + i, at=1000 + i)
    # none of these is a sample of video/b
    _run(jl, "other-bucket", 300, bucket="c")
    _run(jl, "other-kind", 300, kind="music")
    _run(jl, "failed", 300, state="failed")
    _run(jl, "stopped", 300, state="cancelled", stop="stopped")
    _run(jl, "interrupted", 300, state="interrupted")
    _run(jl, "lent", 300, detail="GPU lent to Blender, back at 14:30")
    assert jl.estimate("video", "b") is None
    _run(jl, "a4", 110, at=2000)
    assert jl.estimate("video", "b") == {"low_s": 60, "high_s": 120, "samples": 5, "covers": "render"}
    assert jl.estimate("video", "c") is None  # one sample only


def test_scored_lists_the_finished_jobs_that_were_shown_an_estimate(tmp_path) -> None:
    jl = JobLog(tmp_path / "jobs.db")
    shown = {"low_s": 60, "high_s": 120, "samples": 5, "covers": "render"}
    _run(jl, "in", 100, at=1000)
    _run(jl, "out", 200, at=2000)
    _run(jl, "failed", 100, state="failed", at=3000)
    _run(jl, "none", 100, at=4000)  # shown nothing: not listed
    for job_id in ("in", "out", "failed"):
        jl.update(job_id, estimate=shown)
    rows = {r["id"]: r for r in jl.scored(10)}
    assert set(rows) == {"in", "out", "failed"}
    assert rows["in"]["took_s"] == 100.0 and rows["in"]["inside"] is True
    assert rows["out"]["took_s"] == 200.0 and rows["out"]["inside"] is False
    assert rows["failed"]["took_s"] is None and rows["failed"]["inside"] is None
    assert [r["id"] for r in jl.scored(2)] == ["failed", "out"]  # newest first
    assert jl.scored(10, kind="music") == []


# -- through the API -------------------------------------------------------------------------------------------------
def test_a_video_carries_its_estimate_once_five_comparable_jobs_finished(tmp_path) -> None:
    video = FakeVideo()
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=_gov(video=video))
    client = TestClient(app)
    jl: JobLog = app.state.ctx.job_log
    first = client.post("/v1/videos", json={"prompt": "waves", "seconds": "1"}).json()
    assert first["estimate"] is None  # nothing measured yet: no number
    _wait(lambda: client.get(f"/v1/videos/{first['id']}").json(), lambda s: s["status"] == "completed")
    bucket = jl.get(first["id"])["bucket"]
    assert bucket.endswith("/1s/" + bucket.split("/")[-1])
    for i in range(4):  # with the first one, four comparable jobs: still no number
        _run(jl, f"m{i}", 150 + i * 5, bucket=bucket, at=500 + i)
    jl._exec("DELETE FROM jobs WHERE id = ?", (first["id"],))  # its instant fake render is not a sample
    second = client.post("/v1/videos", json={"prompt": "waves", "seconds": "1"}).json()
    assert second["estimate"] is None
    _wait(lambda: client.get(f"/v1/videos/{second['id']}").json(), lambda s: s["status"] == "completed")
    jl._exec("DELETE FROM jobs WHERE id = ?", (second["id"],))
    _run(jl, "m4", 170, bucket=bucket, at=600)

    video.gate.clear()  # the next clip renders until the test lets it finish
    third = client.post("/v1/videos", json={"prompt": "a cat", "seconds": "1"}).json()
    shown = {"low_s": 120, "high_s": 180, "samples": 5, "covers": "render"}  # 150 to 170 s -> "2–3 min"
    assert third["estimate"] == shown
    assert client.get(f"/v1/videos/{third['id']}").json()["estimate"] == shown
    assert client.get(f"/api/jobs/video/{third['id']}").json()["estimate"] == shown
    entry = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == third["id"])
    assert entry["estimate"] == shown

    # a fourth clip waits behind the third: its estimate adds what is left of the one ahead
    fourth = client.post("/v1/videos", json={"prompt": "a dog", "seconds": "1"}).json()
    assert fourth["estimate"]["covers"] == "queue" and fourth["estimate"]["ahead"] == 1
    assert fourth["estimate"]["render"] == [120, 180] and fourth["estimate"]["high_s"] >= 300
    video.gate.set()
    for vid in (third["id"], fourth["id"]):
        _wait(lambda vid=vid: client.get(f"/v1/videos/{vid}").json(), lambda s: s["status"] == "completed")
    assert jl.get(third["id"])["estimate"] == shown  # kept with the job, to be scored
    scored = client.get("/api/jobs/estimates", params={"kind": "video"}).json()
    assert {j["id"] for j in scored["jobs"]} == {third["id"], fourth["id"]}
    assert scored["counted"] == 2 and scored["inside"] == 0  # the fake renders take no time at all
    assert client.get("/api/jobs/estimates", params={"kind": "chat"}).status_code == 400


def test_a_job_that_waited_for_a_lent_gpu_is_not_a_sample_even_when_the_detail_changed(tmp_path) -> None:
    """PhaseClock overwrites a running phase's detail when what it waits for changes: the lend must leave a flag."""
    jl = JobLog(tmp_path / "jobs.db")
    for i in range(5):
        _run(jl, f"a{i}", 100 + i, at=1000 + i)
    assert jl.estimate("video", "b")["samples"] == 5
    now = [3000.0]
    jl.create("lent-then-load", "video", state="running", bucket="b", created_at=now[0])
    clock = PhaseClock(jl, "lent-then-load", clock=lambda: now[0], mono=lambda: now[0])
    clock.start("queue", "GPU lent to Blender, back at 14:30")
    now[0] += 600
    clock.start("queue", "video model")  # same phase: the lend's detail is gone from job_phases
    now[0] += 1
    clock.start("generate")
    now[0] += 900  # a reload after the lend: much slower than the others
    clock.end()
    jl.update("lent-then-load", state="completed", finished_at=now[0])
    assert [p["detail"] for p in jl.phases("lent-then-load")][0] == "video model"
    assert jl.get("lent-then-load")["lent"] == 1
    assert jl.samples("video", "b") == [104.0, 103.0, 102.0, 101.0, 100.0]


def test_song_buckets_have_explicit_edges_and_keep_the_steps() -> None:
    assert song_bucket(30, True) == "30s/instrumental"
    assert song_bucket(44.9, False) == "30s/sung"
    assert song_bucket(45, False) == "60s/sung"  # round() would say 60 for 45 s ...
    assert song_bucket(75, False) == "90s/sung"  # ... and 60 for 75 s too (half to even): not one bucket
    assert song_bucket(74.9, False) == "60s/sung"
    assert song_bucket(60, True, 8) == "60s/instrumental/s8"  # steps are sent to the worker: other durations
    assert song_bucket(60, True, 50) != song_bucket(60, True, 8)


def test_a_song_waiting_behind_a_later_video_counts_it_and_a_job_ahead_without_estimate_makes_it_render_only(
        tmp_path) -> None:
    """A song's estimate is given once its lyrics are written. A video submitted after it but already holding the
    GPU is ahead of it then; while the song still writes its lyrics (no estimate yet), the video cannot tell its
    wait and is shown its render only."""
    video = FakeVideo()
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=_gov(video=video, music=FakeMusic()))
    ctx = app.state.ctx
    client = TestClient(app)
    jl: JobLog = ctx.job_log
    first = client.post("/v1/videos", json={"prompt": "waves", "seconds": "1"}).json()
    _wait(lambda: client.get(f"/v1/videos/{first['id']}").json(), lambda s: s["status"] == "completed")
    vbucket = jl.get(first["id"])["bucket"]
    jl._exec("DELETE FROM jobs WHERE id = ?", (first["id"],))
    for i in range(5):
        _run(jl, f"v{i}", 600 + i * 10, bucket=vbucket, at=500 + i)  # 10-minute clips
        _run(jl, f"m{i}", 40 + i * 2, kind="music", bucket=song_bucket(30, True), at=500 + i)  # 40-48 s songs

    writing, release = threading.Event(), threading.Event()

    def writer(prompt):
        writing.set()
        release.wait(10)
        return {"title": "Sea", "caption": "calm piano", "lyrics": "[Instrumental]", "duration": 30}

    ctx.music_writer = writer
    song = client.post("/api/music", json={"prompt": "calm piano"}).json()
    assert writing.wait(5)
    ctx.music_jobs[song["id"]]["created_at"] -= 60  # submitted a minute before the clip
    video.gate.clear()
    clip = client.post("/v1/videos", json={"prompt": "a cat", "seconds": "1"}).json()
    # the song ahead is still writing its lyrics: no estimate, so the clip's wait cannot be told
    assert clip["estimate"]["covers"] == "render" and clip["estimate"]["low_s"] == 600
    _wait(lambda: client.get(f"/v1/videos/{clip['id']}").json(), lambda s: s["status"] == "in_progress")
    release.set()
    snap = _wait(lambda: client.get(f"/api/music/{song['id']}").json(), lambda s: s.get("estimate") is not None)
    e = snap["estimate"]
    assert e["covers"] == "queue" and e["ahead"] == 1 and e["render"] == [40, 50]
    assert e["high_s"] >= 600  # the clip ahead, not "Usually 40-50 s"
    assert jl.get(song["id"])["estimate"] == e
    video.gate.set()
    _wait(lambda: client.get(f"/api/music/{song['id']}").json(), lambda s: s["status"] == "completed")


def test_a_chat_answer_or_a_part_holding_the_gpu_makes_the_estimate_render_only(tmp_path) -> None:
    video = FakeVideo()
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=_gov(video=video))
    ctx = app.state.ctx
    client = TestClient(app)
    jl: JobLog = ctx.job_log
    first = client.post("/v1/videos", json={"prompt": "waves", "seconds": "1"}).json()
    _wait(lambda: client.get(f"/v1/videos/{first['id']}").json(), lambda s: s["status"] == "completed")
    vbucket = jl.get(first["id"])["bucket"]
    jl._exec("DELETE FROM jobs WHERE id = ?", (first["id"],))
    for i in range(5):
        _run(jl, f"v{i}", 150 + i * 5, bucket=vbucket, at=500 + i)
    video.gate.clear()
    ahead = client.post("/v1/videos", json={"prompt": "a cat", "seconds": "1"}).json()
    assert client.post("/v1/videos", json={"prompt": "a dog", "seconds": "1"}).json()["estimate"]["covers"] == "queue"
    with ctx.active_runs_lock:
        ctx.active_runs["run-x"] = {"status": "running"}
    try:
        assert client.post("/v1/videos", json={"prompt": "a fox", "seconds": "1"}).json()["estimate"]["covers"] == "render"
    finally:
        with ctx.active_runs_lock:
            ctx.active_runs.pop("run-x", None)

    class Part:
        status = "pending"

    ctx.cad_jobs["part-x"] = Part()
    try:
        assert client.post("/v1/videos", json={"prompt": "an owl", "seconds": "1"}).json()["estimate"]["covers"] == "render"
    finally:
        ctx.cad_jobs.pop("part-x", None)
    video.gate.set()
    _wait(lambda: client.get(f"/v1/videos/{ahead['id']}").json(), lambda s: s["status"] == "completed")


# -- the words on the cards (node runs the UI module) ---------------------------------------------------------------
def _ui(tmp_path, lang: str, calls: list) -> list:
    """Runs ui/job-estimate.js with node (its /assets/ import pointed at the copy of i18n.js next to it)."""
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    d = tmp_path / f"ui-{lang}"
    d.mkdir()
    shutil.copy(UI / "i18n.js", d / "i18n.js")
    (d / "job-estimate.mjs").write_text((UI / "job-estimate.js").read_text(encoding="utf-8")
                                        .replace('"/assets/i18n.js"', '"./i18n.js"'), encoding="utf-8")
    (d / "run.mjs").write_text(f"""
Object.defineProperty(globalThis, "navigator", {{ value: {{ language: "{lang}", languages: ["{lang}"] }} }});
globalThis.localStorage = {{ getItem: () => "{lang}", setItem() {{}}, removeItem() {{}} }};
const m = await import("./job-estimate.mjs");
const calls = {json.dumps(calls)};
console.log(JSON.stringify(calls.map(([fn, arg]) => m[fn](arg))));
""", encoding="utf-8")
    out = subprocess.run(["node", str(d / "run.mjs")], capture_output=True, text=True, encoding="utf-8", timeout=30, cwd=d)
    assert out.returncode == 0, out.stderr
    return [s.replace("\u00a0", " ").replace("\u2060", "") for s in json.loads(out.stdout)]


def test_cards_say_once_it_starts_when_the_wait_is_not_in_the_number(tmp_path) -> None:
    render = {"low_s": 60, "high_s": 120, "samples": 5, "covers": "render"}
    queue = {**render, "covers": "queue"}
    calls = [
        ["estimateNote", {"status": "queued", "estimate": render}],
        ["estimateNote", {"status": "writing", "estimate": render}],
        ["estimateNote", {"status": "in_progress", "phase": "queue", "estimate": render}],
        ["estimateNote", {"status": "in_progress", "phase": "generate", "estimate": render}],
        ["estimateNote", {"status": "queued", "estimate": queue}],
        ["estimateNote", {"status": "queued", "estimate": None}],
        ["estimateRange", {"low_s": 0, "high_s": 5}],
        ["estimateRange", {"low_s": 0, "high_s": 10}],
        ["estimateRange", {"low_s": 40, "high_s": 55}],
        ["estimateRange", {"low_s": 50, "high_s": 120}],
    ]
    assert _ui(tmp_path, "en", calls) == [
        " · Usually 1–2 min once it starts", " · Usually 1–2 min once it starts", " · Usually 1–2 min once it starts",
        " · Usually 1–2 min", " · Usually 1–2 min", "", "under 5 s", "under 10 s", "40–55 s", "50 s – 2 min"]
    it = _ui(tmp_path, "it", calls[:1] + calls[6:7])
    assert it == [" · Di solito 1–2 min da quando parte", "meno di 5 s"]


def test_a_very_short_job_keeps_a_low_bound_of_0_that_the_card_shows_as_under() -> None:
    assert est.friendly(1, 3) == (0, 5)  # the card says "under 5 s", never "0–5 s"
