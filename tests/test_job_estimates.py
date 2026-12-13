"""GPU queue estimates (D12): an interval learned from this node's own finished jobs of the same kind and settings
bucket, shown only after 5 comparable jobs, kept with the job so it can be scored against the real time."""

from __future__ import annotations

from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.storage import estimates as est
from localmesh.storage.jobs import JobLog, PhaseClock
from test_media_chat import FakeVideo, _gov, _wait  # tests/ is on sys.path (rootdir conftest)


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
