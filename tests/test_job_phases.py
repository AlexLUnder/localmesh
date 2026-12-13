"""Timed job phases (#147): prompt writing, queue (and what it waits for), GPU switch, load, generation, transfer,
save; durations stored; an estimate only from at least 3 measured runs of the same kind and parameters bucket."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fastapi.testclient import TestClient

from localmesh.runtime.gpu_governor import GpuGovernor
from localmesh.storage.jobs import ESTIMATE_MIN_RUNS, JobLog, PhaseClock
from test_job_log import FakeMusic, FakeTenant, _app, _plan  # tests/ is on sys.path (rootdir conftest)


class TimedMusic(FakeMusic):
    """A music worker double that, like the real one, says when the finished song starts coming."""

    def generate_song(self, body, on_phase=None):
        assert self.loaded
        time.sleep(0.02)
        if on_phase is not None:
            on_phase("transfer", "")
        time.sleep(0.01)
        self.bodies.append(body)
        return b"ID3\x04fake", "audio/mpeg"


def _until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_each_phase_of_a_song_is_timed_and_stored(tmp_path) -> None:
    log: list[str] = []
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "music": TimedMusic(log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    app = _app(tmp_path, gov, lambda p: (time.sleep(0.02), _plan(p))[1])
    client = TestClient(app)
    mid = client.post("/api/music", json={"prompt": "piano"}).json()["id"]
    assert _until(lambda: client.get(f"/api/music/{mid}").json()["status"] == "completed")
    phases = app.state.ctx.job_log.phases(mid)
    assert [p["phase"] for p in phases] == ["prompt", "gpu_switch", "load", "generate", "transfer", "save"]
    assert all(p["ended_at"] is not None and p["duration_s"] >= 0 for p in phases)
    assert phases[0]["detail"] == "the chat model writes the lyrics" and phases[1]["detail"] == "llm → music"
    assert phases[0]["duration_s"] >= 0.015 and phases[3]["duration_s"] >= 0.015
    row = app.state.ctx.job_log.get(mid)
    assert row["bucket"] == "30s/instrumental" and row["phase"] == "save"
    # Activity: a finished job lists what each phase took, and no current phase
    entry = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == mid)
    assert [p["phase"] for p in entry["phases"]] == [p["phase"] for p in phases] and "phase" not in entry


def test_the_queue_says_what_it_waits_for_and_activity_shows_the_current_phase(tmp_path) -> None:
    log: list[str] = []
    holder = FakeTenant("llm", log, loaded=True)
    busy = threading.Event()
    busy.set()
    holder.busy = busy.is_set  # the chat model is answering: the song waits for its turn
    tenants = {"llm": holder, "music": TimedMusic(log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    app = _app(tmp_path, gov, _plan)
    client = TestClient(app)
    mid = client.post("/api/music", json={"prompt": "piano"}).json()["id"]

    def entry():
        return next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == mid)

    assert _until(lambda: entry().get("phase") == "queue")
    e = entry()
    assert e["phase_detail"] == "llm is working on the GPU"
    assert isinstance(e["phase_elapsed_s"], int) and isinstance(e["elapsed_s"], int)
    assert e["estimate"] is None  # nothing measured yet: no number
    assert [p["phase"] for p in e["phases"]] == ["prompt", "queue"] and e["phases"][-1]["done"] is False
    busy.clear()
    assert _until(lambda: client.get(f"/api/music/{mid}").json()["status"] == "completed")
    phases = app.state.ctx.job_log.phases(mid)
    assert [p["phase"] for p in phases][:3] == ["prompt", "queue", "gpu_switch"]
    assert phases[1]["detail"] == "llm is working on the GPU"


def _measured(jl: JobLog, job_id: str, *, kind="music", bucket="60s/sung", state="completed", stop="",
              seconds=(2.0, 10.0, 30.0)) -> None:
    """A finished job with measured phases (queue, generate, save) on a fake clock."""
    now = [1000.0]
    jl.create(job_id, kind, state="running", bucket=bucket)
    clock = PhaseClock(jl, job_id, clock=lambda: now[0])
    for name, dur in zip(("queue", "generate", "save"), seconds):
        clock.start(name)
        now[0] += dur
    clock.end()
    jl.update(job_id, state=state, stop_state=stop)


def test_no_estimate_under_three_measured_runs(tmp_path) -> None:
    jl = JobLog(tmp_path / "jobs.db")
    assert ESTIMATE_MIN_RUNS == 3
    _measured(jl, "a", seconds=(5, 40, 2))
    _measured(jl, "b", seconds=(50, 44, 2))
    # runs that do not count: another bucket, another kind, stopped, failed, interrupted, still open
    _measured(jl, "c", bucket="120s/sung", seconds=(1, 90, 2))
    _measured(jl, "d", kind="video", seconds=(1, 90, 2))
    _measured(jl, "e", stop="stopped", state="cancelled")
    _measured(jl, "f", state="failed")
    _measured(jl, "g", state="interrupted")
    jl.create("h", "music", state="completed", bucket="60s/sung")
    PhaseClock(jl, "h").start("generate")  # never closed: not a measurement
    assert jl.estimate("music", "60s/sung") is None
    assert jl.estimate("music", "") is None
    _measured(jl, "i", seconds=(9, 50, 3))
    est = jl.estimate("music", "60s/sung")
    # the queue is left out (it depends on the other jobs): 42, 46, 53 s of work
    assert est == {"low_s": 42, "high_s": 53, "runs": 3, "without": "queue"}


def test_the_estimate_appears_in_activity_only_once_measured(tmp_path) -> None:
    log: list[str] = []
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "music": TimedMusic(log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    started, release = threading.Event(), threading.Event()

    def writer(prompt):
        if "slow" in prompt:
            started.set()
            release.wait(5)
        return _plan(prompt)

    app = _app(tmp_path, gov, writer)
    client = TestClient(app)
    jl: JobLog = app.state.ctx.job_log
    for i in range(2):
        _measured(jl, f"m{i}", bucket="30s/instrumental")
    mid = client.post("/api/music", json={"prompt": "slow piano"}).json()["id"]
    assert started.wait(5)
    jl.update(mid, bucket="30s/instrumental")  # what the plan will give; known early here to look at Activity
    app.state.ctx.music_jobs[mid]._bucket = "30s/instrumental"
    entry = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == mid)
    assert entry["phase"] == "prompt" and entry["estimate"] is None
    _measured(jl, "m2", bucket="30s/instrumental")
    entry = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == mid)
    assert entry["estimate"] == {"low_s": 40, "high_s": 40, "runs": 3, "without": "queue"}
    release.set()
    assert _until(lambda: client.get(f"/api/music/{mid}").json()["status"] == "completed")


def test_the_worker_transfer_is_its_own_phase() -> None:
    from localmesh.runtime.gpu_governor import VideoTenant

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", "8")
            self.end_headers()
            self.wfile.write(b"fakeclip")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        vt = VideoTenant("video", "python", "/nonexistent/model", port=srv.server_address[1])
        seen: list[str] = []
        assert vt.generate({"prompt": "x"}, on_phase=lambda p, d: seen.append(p)) == b"fakeclip"
        assert seen == ["transfer"]
    finally:
        srv.shutdown()
