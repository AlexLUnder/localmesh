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
    """A music worker double that, like the real one, says when it starts on the song (it has the worker's render
    turn) and when the finished song starts coming."""

    def generate_song(self, body, on_phase=None):
        assert self.loaded
        if on_phase is not None:
            on_phase("generate", "")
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
    clock = PhaseClock(jl, job_id, clock=lambda: now[0], mono=lambda: now[0])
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
    assert est == {"low_s": 42, "high_s": 53, "runs": 3, "without": ["queue", "gpu_switch", "load"]}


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
    assert entry["estimate"] == {"low_s": 40, "high_s": 40, "runs": 3, "without": ["queue", "gpu_switch", "load"]}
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
        assert seen == ["generate", "transfer"]
    finally:
        srv.shutdown()


# -- review fixes ------------------------------------------------------------------------------------------


def _fake_worker(status: int = 200):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = b"fakeclip" if status == 200 else b'{"detail": "out of memory"}'
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_the_governor_lock_is_free_while_a_phase_is_written() -> None:
    log: list[str] = []
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "video": FakeTenant("video", log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=10_000, quiet_s=0, log=lambda m: None, background=False)
    gov.acquire("llm")
    inside, release = threading.Event(), threading.Event()

    def slow_hook(phase, detail):  # a job log stuck on a locked database
        inside.set()
        release.wait(5)

    t = threading.Thread(target=lambda: gov.acquire("video", timeout_s=3, on_phase=slow_hook), daemon=True)
    t.start()
    assert inside.wait(5)
    got = gov._cv.acquire(timeout=0.5)  # everybody else (release, other leases, /api/system) still gets in
    assert got
    gov._cv.release()
    release.set()
    gov.release("llm")
    t.join(5)


def test_the_queue_reason_never_probes_the_holder_under_the_lock() -> None:
    log: list[str] = []

    class Probed(FakeTenant):
        calls = 0

        def busy(self):  # a hung llama-server /slots costs seconds per probe
            Probed.calls += 1
            time.sleep(0.2)
            return True

    tenants = {"llm": Probed("llm", log, loaded=True), "video": FakeTenant("video", log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=10_000, quiet_s=0, log=lambda m: None, background=False)
    gov.acquire("llm")
    heard: list[tuple[str, str]] = []
    t = threading.Thread(target=lambda: gov.lease("video", timeout_s=1.5, on_phase=lambda p, d: heard.append((p, d)))
                         .__enter__(), daemon=True)
    t.start()
    t.join(5)
    # the holder's minimum turn keeps the card: nobody had to ask it whether it is busy
    assert Probed.calls == 0
    assert heard == [("queue", "llm has the GPU for its minimum turn")]


def test_a_broken_phase_hook_does_not_fail_the_lease() -> None:
    log: list[str] = []
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "video": FakeTenant("video", log)}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)

    def broken(phase, detail):
        raise RuntimeError("database is locked")

    with gov.lease("video", on_phase=broken):
        assert gov.holder == "video"


def test_generate_starts_once_the_worker_turn_is_held_and_transfer_only_on_success() -> None:
    from localmesh.runtime.gpu_governor import VideoTenant

    srv = _fake_worker()
    try:
        vt = VideoTenant("video", "python", "/nonexistent/model", port=srv.server_address[1])
        seen: list[tuple[str, str]] = []
        vt._render_turn.acquire()  # another clip is rendering
        t = threading.Thread(target=lambda: vt.generate({"prompt": "x"}, on_phase=lambda p, d: seen.append((p, d))))
        t.start()
        assert _until(lambda: seen == [("queue", "another clip is rendering on the worker")])
        time.sleep(0.1)
        assert len(seen) == 1  # not "generate" while it waits for its turn
        vt._render_turn.release()
        t.join(5)
        assert [p for p, _ in seen] == ["queue", "generate", "transfer"]
    finally:
        srv.shutdown()
    srv = _fake_worker(status=500)
    try:
        vt = VideoTenant("video", "python", "/nonexistent/model", port=srv.server_address[1])
        seen = []
        try:
            vt.generate({"prompt": "x"}, on_phase=lambda p, d: seen.append((p, d)))
        except RuntimeError:
            pass
        assert [p for p, _ in seen] == ["generate"]  # an error answer is no transfer
    finally:
        srv.shutdown()


def test_the_estimate_needs_every_phase_and_leaves_out_switch_and_load(tmp_path) -> None:
    jl = JobLog(tmp_path / "jobs.db")

    def run(job_id: str, phases: tuple[tuple[str, float], ...]) -> None:
        now = [1000.0]
        jl.create(job_id, "video", state="running", bucket="b")
        clock = PhaseClock(jl, job_id, clock=lambda: now[0], mono=lambda: now[0])
        for name, dur in phases:
            clock.start(name)
            now[0] += dur
        clock.end()
        jl.update(job_id, state="completed")

    cold = (("queue", 50), ("gpu_switch", 20), ("load", 90), ("generate", 100), ("save", 2))
    warm = (("queue", 1), ("generate", 100), ("save", 2))
    run("a", cold)
    run("b", warm)
    run("c", warm)
    # warm and cold runs agree once the switch and the load are left out
    assert jl.estimate("video", "b") == {"low_s": 102, "high_s": 102, "runs": 3,
                                         "without": ["queue", "gpu_switch", "load"]}
    jl._exec("DELETE FROM job_phases WHERE job_id = 'c' AND seq = 1")  # a lost write: its generate is missing
    assert jl.estimate("video", "b") is None  # two complete runs only: no number


def test_activity_durations_follow_a_monotonic_clock(tmp_path) -> None:
    wall, mono = [5000.0], [10.0]
    clock = PhaseClock(None, "x", clock=lambda: wall[0], mono=lambda: mono[0])
    clock.start("generate")
    wall[0] -= 3600  # the system clock is set back an hour (NTP, a sleeping laptop)
    mono[0] += 30
    clock.start("save")
    assert clock.items[0]["duration_s"] == 30.0
    assert clock.view()["phases"][0]["seconds"] == 30.0


def test_the_chat_cards_hear_the_queue_reason(tmp_path) -> None:
    log: list[str] = []
    holder = FakeTenant("llm", log, loaded=True)
    busy = threading.Event()
    busy.set()
    holder.busy = busy.is_set
    gov = GpuGovernor({"llm": holder, "music": TimedMusic(log)}, "llm", min_default_s=0, quiet_s=0,
                      log=lambda m: None, background=False)
    app = _app(tmp_path, gov, _plan)
    client = TestClient(app)
    mid = client.post("/api/music", json={"prompt": "piano"}).json()["id"]
    assert _until(lambda: client.get(f"/api/music/{mid}").json().get("phase") == "queue")
    assert client.get(f"/api/music/{mid}").json()["phase_detail"] == "llm is working on the GPU"
    busy.clear()
    assert _until(lambda: client.get(f"/api/music/{mid}").json()["status"] == "completed")
    from localmesh.storage.jobs import LoggedJob

    video = LoggedJob({"id": "v1", "status": "queued"}, log=None, kind="video")
    video.phase("queue", "music is working on the GPU")
    snap = app.state.ctx._video_snapshot(video)
    assert snap["phase"] == "queue" and snap["phase_detail"] == "music is working on the GPU"


def test_pruning_drops_the_phases_of_jobs_that_are_gone(tmp_path) -> None:
    jl = JobLog(tmp_path / "jobs.db")
    _measured(jl, "kept")
    jl._exec("INSERT INTO job_phases (job_id, seq, phase, started_at) VALUES ('gone', 0, 'generate', 1)")
    jl.reconcile()
    left = {r["job_id"] for r in jl._exec("SELECT DISTINCT job_id FROM job_phases")}
    assert left == {"kept"}
