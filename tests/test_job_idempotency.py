"""Resubmit keys and Stop states (#146): the same key gives the same job; Stop is requested, then confirmed by the
worker's own end (stopped) or reported as failed with the reason, never assumed."""

from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from localmesh.storage.jobs import IDEMPOTENCY_TTL_S, STOP_TOO_LATE, JobLog, LoggedJob
from test_job_log import FakeImages, FakeMusic, FakeTenant, _app, _gov, _plan  # tests/ is on sys.path (rootdir conftest)


def _until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _entry(client, job_id):
    return next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == job_id)


def test_a_duplicate_key_gives_the_same_job(tmp_path) -> None:
    log: list[str] = []
    music = FakeMusic(log)
    app = _app(tmp_path, _gov(log, music=music), _plan)
    client = TestClient(app)
    first = client.post("/api/music", json={"prompt": "piano"}, headers={"Idempotency-Key": "tap-1"}).json()
    again = client.post("/api/music", json={"prompt": "piano"}, headers={"Idempotency-Key": "tap-1"}).json()
    assert again["id"] == first["id"] and again["idempotent_replay"] is True
    body_key = client.post("/api/music", json={"prompt": "piano", "idempotency_key": "tap-1"}).json()
    assert body_key["id"] == first["id"]  # the key may also come in the body
    assert _until(lambda: client.get(f"/api/music/{first['id']}").json()["status"] == "completed")
    after = client.post("/api/music", json={"prompt": "piano"}, headers={"Idempotency-Key": "tap-1"}).json()
    assert after["id"] == first["id"] and after["status"] == "completed"  # finished: still the same job
    assert len(music.bodies) == 1 and len(app.state.ctx.music_jobs) == 1
    other = client.post("/api/music", json={"prompt": "piano"}, headers={"Idempotency-Key": "tap-2"}).json()
    assert other["id"] != first["id"]
    plain = client.post("/api/music", json={"prompt": "piano"}).json()  # no key: every submit is a new job
    assert plain["id"] not in {first["id"], other["id"]}


def test_concurrent_submits_with_one_key_start_one_job(tmp_path) -> None:
    log: list[str] = []
    app = _app(tmp_path, _gov(log, music=FakeMusic(log)), _plan)
    client = TestClient(app)
    ids: list[str] = []

    def submit():
        ids.append(client.post("/api/music", json={"prompt": "x"}, headers={"Idempotency-Key": "race"}).json()["id"])

    threads = [threading.Thread(target=submit) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(ids)) == 1 and len(app.state.ctx.music_jobs) == 1


def test_keys_expire(tmp_path) -> None:
    log: list[str] = []
    app = _app(tmp_path, _gov(log, music=FakeMusic(log)), _plan)
    client = TestClient(app)
    jl: JobLog = app.state.ctx.job_log
    first = client.post("/api/music", json={"prompt": "x"}, headers={"Idempotency-Key": "old"}).json()["id"]
    now = time.time()
    jl.clock = lambda: now + IDEMPOTENCY_TTL_S + 60
    second = client.post("/api/music", json={"prompt": "x"}, headers={"Idempotency-Key": "old"}).json()["id"]
    assert second != first


def test_an_image_resubmitted_with_its_key_is_not_drawn_twice(tmp_path) -> None:
    log: list[str] = []
    flux = FakeTenant("flux", log)
    app = _app(tmp_path, _gov(log, flux=flux))
    images = FakeImages(flux)
    app.state.ctx.images = images
    client = TestClient(app)
    hdr = {"Idempotency-Key": "img-1"}
    a = client.post("/v1/images/generations", json={"prompt": "a fox", "size": "512x512"}, headers=hdr).json()
    b = client.post("/v1/images/generations", json={"prompt": "a fox", "size": "512x512"}, headers=hdr).json()
    assert images.prompts == ["a fox"]
    assert b["idempotent_replay"] is True and b["data"][0]["b64_json"] == a["data"][0]["b64_json"]
    assert b["data"][0]["localmesh_library_id"] == a["data"][0]["localmesh_library_id"]


def test_retry_with_its_own_key_never_starts_two_jobs(tmp_path) -> None:
    log: list[str] = []
    music = FakeMusic(log)
    app = _app(tmp_path, _gov(log, music=music), _plan)
    jl: JobLog = app.state.ctx.job_log
    seed = JobLog(tmp_path / "jobs.db")
    seed.create("music_old", "music", state="running", request={"prompt": "x"}, retryable=True)
    seed._exec("UPDATE jobs SET owner_pid = 999999999, owner_started = 1, owner_instance = 'gone'")
    seed.close()
    jl.reconcile()
    client = TestClient(app)
    first = client.post("/api/jobs/music/music_old/retry").json()["id"]
    jl.update("music_old", retried_by=None)  # even if the link was lost, the retry's key finds the job
    second = client.post("/api/jobs/music/music_old/retry").json()["id"]
    assert first == second and len(app.state.ctx.music_jobs) == 1


def test_stop_is_requested_then_confirmed_by_the_job_end(tmp_path) -> None:
    log: list[str] = []
    started, release = threading.Event(), threading.Event()

    def writer(prompt):
        started.set()
        release.wait(5)
        return _plan(prompt)

    app = _app(tmp_path, _gov(log, music=FakeMusic(log)), writer)
    client = TestClient(app)
    mid = client.post("/api/music", json={"prompt": "x"}).json()["id"]
    assert started.wait(5)
    r = client.post(f"/api/jobs/music/{mid}/cancel").json()
    assert r["status"] == "stop_requested" and r["stop"]["state"] == "stop_requested"
    # no optimistic "stopped": the job is still at work until it ends
    entry = _entry(client, mid)
    assert entry["status"] == "stop_requested" and client.get("/api/jobs").json()["running"] == 1
    assert app.state.ctx.job_log.get(mid)["stop_state"] == "stop_requested"
    release.set()
    assert _until(lambda: _entry(client, mid)["status"] == "stopped")
    assert app.state.ctx.job_log.get(mid)["stop_state"] == "stopped"
    assert app.state.ctx.job_log.get(mid)["state"] == "cancelled"
    # a finished job cannot be stopped
    assert client.post(f"/api/jobs/music/{mid}/cancel").status_code == 409


def test_a_worker_that_refuses_the_stop_makes_it_stop_failed(tmp_path) -> None:
    log: list[str] = []
    rendering, release = threading.Event(), threading.Event()

    class StubbornMusic(FakeMusic):
        def generate_song(self, body):
            rendering.set()
            release.wait(5)
            return super().generate_song(body)

        def cancel(self):
            return "The music worker refused the stop (HTTP 500)."

    app = _app(tmp_path, _gov(log, music=StubbornMusic(log)), _plan)
    client = TestClient(app)
    mid = client.post("/api/music", json={"prompt": "x"}).json()["id"]
    assert rendering.wait(5)
    r = client.post(f"/api/jobs/music/{mid}/cancel").json()
    assert r["status"] == "stop_failed" and r["stop"]["reason"] == "The music worker refused the stop (HTTP 500)."
    entry = _entry(client, mid)
    assert entry["status"] == "stop_failed" and entry["stop"]["reason"].startswith("The music worker refused")
    assert app.state.ctx.job_log.get(mid)["stop_reason"].startswith("The music worker refused")
    # the song ends; its cancel event was set, so the result is dropped: the job did stop, late
    release.set()
    assert _until(lambda: _entry(client, mid)["status"] == "stopped")


def test_a_job_that_finishes_anyway_is_stop_failed(tmp_path) -> None:
    log: list[str] = []
    flux = FakeTenant("flux", log)
    drawing, release = threading.Event(), threading.Event()

    class SlowImages(FakeImages):
        def generate(self, prompt, **kw):
            drawing.set()
            release.wait(5)
            return super().generate(prompt, **kw)

    app = _app(tmp_path, _gov(log, flux=flux))
    app.state.ctx.images = SlowImages(flux)
    client = TestClient(app)
    out: dict = {}
    t = threading.Thread(target=lambda: out.update(r=client.post("/v1/images/generations", json={"prompt": "fox", "size": "512x512"})))
    t.start()
    assert drawing.wait(5)
    job_id = next(iter(app.state.ctx.image_jobs))
    assert client.post(f"/api/jobs/image/{job_id}/cancel").json()["status"] == "stop_requested"
    release.set()
    t.join(5)
    assert out["r"].status_code == 200  # the image being drawn was finished and is kept
    entry = _entry(client, job_id)
    assert entry["status"] == "completed" and entry["stop"]["state"] == "stop_failed"
    assert entry["stop"]["reason"] == STOP_TOO_LATE


def test_no_confirmation_in_time_is_stop_failed(tmp_path) -> None:
    jl = JobLog(tmp_path / "jobs.db")
    jl.create("video_x", "video", state="running")
    job = LoggedJob({"id": "video_x", "status": "in_progress"}, log=jl, kind="video")
    job.request_stop(confirm_s=0.05)
    assert job["stop"]["state"] == "stop_requested"
    assert _until(lambda: job["stop"]["state"] == "stop_failed")
    assert "No confirmation" in job["stop"]["reason"] and jl.get("video_x")["stop_state"] == "stop_failed"
    job.update(status="cancelled")  # a late confirmation still counts
    assert job["stop"]["state"] == "stopped" and jl.get("video_x")["stop_state"] == "stopped"


def test_the_video_tenant_reports_a_refused_stop() -> None:
    from localmesh.runtime.gpu_governor import VideoTenant

    vt = VideoTenant("video", "python", "/nonexistent/model", port=9)  # nothing listens on port 9
    reason = vt.cancel()
    assert isinstance(reason, str) and "did not answer the stop" in reason


# -- review fixes ------------------------------------------------------------------------------------------


def test_a_failed_job_lets_its_key_go(tmp_path) -> None:
    from localmesh.runtime.media import MediaError

    log: list[str] = []
    flux = FakeTenant("flux", log)
    app = _app(tmp_path, _gov(log, flux=flux))

    class Flaky(FakeImages):
        calls = 0

        def generate(self, prompt, **kw):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise MediaError(503, "worker busy, retry", retry_after_s=5)
            return super().generate(prompt, **kw)

    app.state.ctx.images = Flaky(flux)
    client = TestClient(app)
    hdr = {"Idempotency-Key": "img-again"}
    first = client.post("/v1/images/generations", json={"prompt": "fox", "size": "512x512"}, headers=hdr)
    assert first.status_code == 503
    second = client.post("/v1/images/generations", json={"prompt": "fox", "size": "512x512"}, headers=hdr)
    assert second.status_code == 200 and Flaky.calls == 2  # a new job, not the failed one replayed
    # a completed job keeps its key
    third = client.post("/v1/images/generations", json={"prompt": "fox", "size": "512x512"}, headers=hdr)
    assert third.json()["idempotent_replay"] is True and Flaky.calls == 2


def test_the_same_key_with_another_request_is_refused(tmp_path) -> None:
    log: list[str] = []
    app = _app(tmp_path, _gov(log, music=FakeMusic(log)), _plan)
    client = TestClient(app)
    a = client.post("/api/music", json={"prompt": "piano"}, headers={"Idempotency-Key": "k"})
    b = client.post("/api/music", json={"prompt": "death metal"}, headers={"Idempotency-Key": "k"})
    assert a.status_code == 200 and b.status_code == 422 and "different request" in b.json()["detail"]
    assert len(app.state.ctx.music_jobs) == 1


def test_keys_are_scoped_to_the_device_and_cannot_reach_retry_keys(tmp_path) -> None:
    log: list[str] = []
    app = _app(tmp_path, _gov(log, music=FakeMusic(log)), _plan)
    client = TestClient(app)
    seed = JobLog(tmp_path / "jobs.db")
    seed.create("music_old", "music", state="running", request={"prompt": "x"}, retryable=True)
    seed.close()
    app.state.ctx.job_log.reconcile()
    retried = client.post("/api/jobs/music/music_old/retry").json()["id"]
    # a client sending LocalMesh's own retry key gets its own job, not the retry's
    mine = client.post("/api/music", json={"prompt": "x"}, headers={"Idempotency-Key": "retry:music_old"}).json()["id"]
    assert mine != retried
    a = client.post("/api/music", json={"prompt": "y"}, headers={"Idempotency-Key": "same", "X-LocalMesh-Token": "dev-a"})
    b = client.post("/api/music", json={"prompt": "y"}, headers={"Idempotency-Key": "same", "X-LocalMesh-Token": "dev-b"})
    assert a.json()["id"] != b.json()["id"]  # two devices, one key: two jobs


def test_one_stop_timer_per_job_and_a_new_stop_replaces_it() -> None:
    job = LoggedJob({"id": "x", "status": "running"}, log=None, kind="music")
    job.request_stop(confirm_s=0.3)
    job.stop_failed("worker refused")
    time.sleep(0.15)
    job.request_stop(confirm_s=5.0)  # the second Stop: its own, full wait
    time.sleep(0.3)  # the first timer's deadline has passed: it must not fail the second stop
    assert job["stop"]["state"] == "stop_requested"
    threads_before = threading.active_count()
    stops: list[dict] = []
    ts = [threading.Thread(target=lambda: stops.append(job.request_stop(confirm_s=5.0))) for _ in range(5)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert threading.active_count() <= threads_before  # no extra timers for a stop already requested
    job.update(status="cancelled")
    assert job["stop"]["state"] == "stopped" and "_stop_timer" not in job.__dict__  # resolved: its timer is gone


def test_a_stale_stop_failed_reason_is_rewritten_when_the_job_completes() -> None:
    job = LoggedJob({"id": "x", "status": "running"}, log=None, kind="video")
    job.request_stop(confirm_s=5.0)
    job.stop_failed("No confirmation from the worker after 120 s: the job is still running.")
    job.update(status="completed")
    assert job["stop"] == {**job["stop"], "state": "stop_failed", "reason": STOP_TOO_LATE}


def test_the_music_cancel_route_tells_the_worker_too(tmp_path) -> None:
    log: list[str] = []
    rendering, release = threading.Event(), threading.Event()

    class Music(FakeMusic):
        told = 0

        def generate_song(self, body):
            rendering.set()
            release.wait(5)
            return super().generate_song(body)

        def cancel(self):
            Music.told += 1

    app = _app(tmp_path, _gov(log, music=Music(log)), _plan)
    client = TestClient(app)
    mid = client.post("/api/music", json={"prompt": "x"}).json()["id"]
    assert rendering.wait(5)
    assert client.post(f"/api/music/{mid}/cancel").json()["status"] == "stop_requested" and Music.told == 1
    release.set()
    assert _until(lambda: _entry(client, mid)["status"] == "stopped")


def test_an_image_replay_does_not_wait_for_the_whole_render(tmp_path, monkeypatch) -> None:
    import localmesh.routes_media as rm

    monkeypatch.setattr(rm, "REPLAY_WAIT_S", 0.2)
    log: list[str] = []
    flux = FakeTenant("flux", log)
    drawing, release = threading.Event(), threading.Event()

    class Slow(FakeImages):
        def generate(self, prompt, **kw):
            drawing.set()
            release.wait(5)
            return super().generate(prompt, **kw)

    app = _app(tmp_path, _gov(log, flux=flux))
    app.state.ctx.images = Slow(flux)
    client = TestClient(app)
    hdr = {"Idempotency-Key": "slow"}
    t = threading.Thread(target=lambda: client.post("/v1/images/generations", json={"prompt": "fox", "size": "512x512"},
                                                    headers=hdr))
    t.start()
    assert drawing.wait(5)
    r = client.post("/v1/images/generations", json={"prompt": "fox", "size": "512x512"}, headers=hdr)
    assert r.status_code == 409 and r.json()["localmesh_job_id"] == next(iter(app.state.ctx.image_jobs))
    release.set()
    t.join(5)
