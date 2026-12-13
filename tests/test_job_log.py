"""The job log (#145): long jobs survive a restart as "interrupted", Retry goes through the normal route, and the
reconciliation never touches processes or locks LocalMesh did not start."""

from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from localmesh.runtime.gpu_governor import GpuGovernor
from localmesh.storage.jobs import INTERRUPTED_ERROR, JobLog, process_alive, process_started


class FakeTenant:
    def __init__(self, name: str, log: list, loaded: bool = False) -> None:
        self.name, self.log, self.loaded = name, log, loaded

    def is_loaded(self) -> bool:
        return self.loaded

    def busy(self) -> bool:
        return False

    def release(self) -> None:
        self.log.append(f"release {self.name}")
        self.loaded = False

    def prepare(self) -> None:
        self.log.append(f"prepare {self.name}")
        self.loaded = True


class FakeMusic(FakeTenant):
    model = "acestep-v15-xl-turbo"

    def __init__(self, log: list) -> None:
        super().__init__("music", log)
        self.bodies: list[dict] = []

    def generate_song(self, body):
        assert self.loaded  # only inside its GPU turn
        self.bodies.append(body)
        return b"ID3\x04fake-mp3", "audio/mpeg"

    def cancel(self):
        pass


class FakeImages:
    """The image worker's client: renders only inside a flux turn."""

    url = "http://127.0.0.1:1"
    last_error = ""

    def __init__(self, flux: FakeTenant) -> None:
        self.flux = flux
        self.prompts: list[str] = []

    def generate(self, prompt, **kw):
        assert self.flux.loaded
        self.prompts.append(prompt)
        return {"png": b"\x89PNG\r\n\x1a\nfake", "elapsed_s": 0.1, "waited_s": 0.0}

    def health(self):
        return {"ok": True}


def _gov(log, **extra):
    tenants = {"llm": FakeTenant("llm", log, loaded=True), **extra}
    return GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)


def _app(tmp_path, gov, writer=None):
    from localmesh.api import create_app

    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov)
    if writer is not None:
        app.state.ctx.music_writer = writer
    return app


def _wait_music(client, mid, states=("completed", "failed", "cancelled")):
    snap = {}
    for _ in range(300):
        snap = client.get(f"/api/music/{mid}").json()
        if snap.get("status") in states:
            return snap
        time.sleep(0.02)
    return snap


def _plan(prompt):
    return {"title": "Mare", "caption": "calm piano", "lyrics": "[Instrumental]", "language": "en", "duration": 30}


def test_a_job_running_at_a_restart_is_interrupted_listed_and_retried_through_the_route(tmp_path) -> None:
    log: list[str] = []
    started, release = threading.Event(), threading.Event()

    def slow_writer(prompt):  # the chat model is still writing the song when LocalMesh stops
        started.set()
        release.wait(10)
        return _plan(prompt)

    app = _app(tmp_path, _gov(log, music=FakeMusic(log)), slow_writer)
    with TestClient(app) as client:
        mid = client.post("/api/music", json={"prompt": "piano calmo sul mare", "session_id": "s1"}).json()["id"]
        assert started.wait(5)
        row = app.state.ctx.job_log.get(mid)
        assert row["state"] == "running" and row["phase"] == "writing" and row["kind"] == "music"
        assert row["request"]["prompt"] == "piano calmo sul mare" and row["request"]["session_id"] == "s1"
        assert row["owner_instance"] == app.state.ctx.job_log.instance
    # the app is gone (its shutdown closed the log); its thread is stopped so it composes nothing later
    app.state.ctx.music_jobs[mid]["_cancel"].set()
    release.set()
    assert (tmp_path / "jobs.db").is_file()

    log2: list[str] = []
    music2 = FakeMusic(log2)
    app2 = _app(tmp_path, _gov(log2, music=music2), _plan)
    client2 = TestClient(app2)
    data = client2.get("/api/jobs").json()
    entry = next(j for j in data["jobs"] if j["id"] == mid)
    assert entry["status"] == "interrupted" and entry["retryable"] is True and entry["kind"] == "music"
    assert entry["error"] == INTERRUPTED_ERROR and entry["session_id"] == "s1"
    assert data["running"] == 0 and data["recovery"]["interrupted"] == 1
    # the poller of a chat card left open sees it too (a GET reads, it changes nothing)
    assert client2.get(f"/api/music/{mid}").json()["status"] == "interrupted"
    assert app2.state.ctx.job_log.get(mid)["state"] == "interrupted"

    r = client2.post(f"/api/jobs/music/{mid}/retry")
    assert r.status_code == 200, r.text
    new_id = r.json()["id"]
    assert new_id != mid and r.json()["existing"] is False
    snap = _wait_music(client2, new_id)
    assert snap["status"] == "completed", snap
    # the normal route: the same request, composed in a governed GPU turn, recorded in the chat
    assert music2.bodies and music2.bodies[0]["caption"] == "calm piano"
    assert log2 == ["release llm", "prepare music"]
    assert app2.state.ctx.job_log.get(new_id)["retry_of"] == mid
    # pressed twice: the job the first press started, no second song
    again = client2.post(f"/api/jobs/music/{mid}/retry").json()
    assert again["id"] == new_id and again["existing"] is True and len(music2.bodies) == 1
    entry = next(j for j in client2.get("/api/jobs").json()["jobs"] if j["id"] == mid)
    assert entry["retryable"] is False and entry["retried_by"] == new_id


def test_an_image_retry_takes_its_gpu_turn(tmp_path) -> None:
    log: list[str] = []
    flux = FakeTenant("flux", log)
    app = _app(tmp_path, _gov(log, flux=flux))
    images = FakeImages(flux)
    app.state.ctx.images = images
    jl: JobLog = app.state.ctx.job_log
    # a job of a LocalMesh that died mid-render (its process is gone)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    other = JobLog(tmp_path / "jobs.db")
    other.create("img_dead", "image", state="running", title="a red fox", session_id=None,
                 request={"prompt": "a red fox", "n": 1, "size": "512x512"}, retryable=True)
    other._exec("UPDATE jobs SET owner_pid = ?, owner_started = ?, owner_instance = 'gone' WHERE id = 'img_dead'",
                (dead.pid, time.time() - 50))
    other.close()
    rec = jl.reconcile()
    assert rec["interrupted"] == ["img_dead"]
    client = TestClient(app)
    r = client.post("/api/jobs/image/img_dead/retry")
    assert r.status_code == 200, r.text
    new_id = r.json()["id"]
    for _ in range(200):
        if jl.get(new_id)["state"] == "completed":
            break
        time.sleep(0.02)
    assert jl.get(new_id)["state"] == "completed" and images.prompts == ["a red fox"]
    assert "prepare flux" in log  # through the governor, like any image
    assert jl.get(new_id)["result"]["library_ids"]
    # not interrupted (or unknown): refused
    assert client.post(f"/api/jobs/image/{new_id}/retry").status_code == 409
    assert client.post("/api/jobs/image/nope/retry").status_code == 404


def test_reference_images_are_not_stored_and_such_a_job_is_not_retryable(tmp_path) -> None:
    log: list[str] = []
    flux = FakeTenant("flux", log)
    app = _app(tmp_path, _gov(log, flux=flux))
    app.state.ctx.images = FakeImages(flux)
    client = TestClient(app)
    r = client.post("/v1/images/generations", json={"prompt": "the same fox", "size": "512x512",
                                                    "reference_images_base64": ["aGVsbG8="]})
    assert r.status_code == 200
    row = next(iter(app.state.ctx.job_log._exec("SELECT * FROM jobs WHERE kind = 'image'")))
    assert "aGVsbG8" not in row["request"] and row["retryable"] == 0 and row["state"] == "completed"


def test_foreign_processes_and_locks_are_only_reported(tmp_path, monkeypatch) -> None:
    import psutil

    touched: list[str] = []
    for name in ("kill", "terminate", "send_signal", "suspend"):
        monkeypatch.setattr(psutil.Process, name, lambda self, *a, _n=name, **k: touched.append(_n))
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        for _ in range(100):  # psutil sees it once it really started
            if process_started(foreign.pid):
                break
            time.sleep(0.02)
        lock = tmp_path / "gpu.lock"
        lock.write_text("another-app-4242", encoding="utf-8")
        seed = JobLog(tmp_path / "jobs.db")
        # 1) a job whose owner is a live process (another LocalMesh on the same home): left as it is
        seed.create("video_live", "video", state="running", request={"prompt": "x"}, retryable=True)
        seed._exec("UPDATE jobs SET owner_pid = ?, owner_started = ?, owner_instance = 'other' WHERE id = 'video_live'",
                   (foreign.pid, process_started(foreign.pid)))
        # 2) a dead owner whose worker pid is that same live process: interrupted, the process only reported
        seed.create("video_dead", "video", state="running", request={"prompt": "y"}, retryable=True)
        seed._exec("UPDATE jobs SET owner_pid = 999999999, owner_started = 1, owner_instance = 'gone', "
                   "worker_pid = ?, worker_started = ? WHERE id = 'video_dead'", (foreign.pid, process_started(foreign.pid)))
        # 3) a dead owner whose worker pid was reused by an unrelated process (other start time): not even reported
        seed.create("video_reused", "video", state="queued", request={"prompt": "z"}, retryable=True)
        seed._exec("UPDATE jobs SET owner_pid = 999999999, owner_started = 1, owner_instance = 'gone', "
                   "worker_pid = ?, worker_started = 1 WHERE id = 'video_reused'", (foreign.pid,))
        seed.close()

        from localmesh.api import create_app

        log: list[str] = []
        tenants = {"llm": FakeTenant("llm", log, loaded=True)}
        gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False,
                          lock_path=str(lock))
        app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov)
        jl = app.state.ctx.job_log
        rec = jl.last_reconcile
        assert sorted(rec["interrupted"]) == ["video_dead", "video_reused"]
        assert jl.get("video_live")["state"] == "running"
        assert [x["job"] for x in rec["left_running"]] == ["video_live"]
        assert rec["worker_processes"] == [{"job": "video_dead", "pid": foreign.pid}]
        assert rec["foreign"] == {"gpu_lock": "another-app-4242"}
        # nothing was killed, signalled or unlocked
        assert touched == [] and foreign.poll() is None
        assert lock.read_text(encoding="utf-8") == "another-app-4242"
        assert TestClient(app).get("/api/jobs").json()["recovery"]["foreign"] == {"gpu_lock": "another-app-4242"}
    finally:
        foreign.kill()
        foreign.wait()


def test_two_apps_in_one_process_keep_each_others_jobs(tmp_path) -> None:
    first = JobLog(tmp_path / "jobs.db")
    first.create("music_a", "music", state="running", request={"prompt": "a"}, retryable=True)
    second = JobLog(tmp_path / "jobs.db")
    assert second.reconcile()["interrupted"] == [] and second.get("music_a")["state"] == "running"
    first.close()
    third = JobLog(tmp_path / "jobs.db")
    assert third.reconcile()["interrupted"] == ["music_a"]
    first.update("music_a", state="completed")  # a closed log drops late writes from the old app's threads
    assert third.get("music_a")["state"] == "interrupted"


def test_an_old_install_starts_empty_and_the_schema_is_versioned(tmp_path) -> None:
    jl = JobLog(tmp_path / "home" / "jobs.db")
    assert jl.reconcile()["interrupted"] == [] and jl.earlier() == []
    assert jl._exec("PRAGMA user_version")[0][0] >= 1
    assert jl._exec("PRAGMA journal_mode")[0][0] == "wal"


def test_process_alive_tells_a_reused_pid_from_the_same_process() -> None:
    import os

    me = process_started()
    assert process_alive(os.getpid(), me) is True
    assert process_alive(os.getpid(), (me or 0) - 3600) is False
    assert process_alive(999999999, None) is False


@pytest.mark.parametrize("kind", ["video", "part"])
def test_earlier_jobs_of_other_kinds_answer_their_pollers(tmp_path, kind) -> None:
    seed = JobLog(tmp_path / "jobs.db")
    seed.create(f"{kind}_x", kind, state="running", title="t", request={"prompt": "t"}, retryable=True)
    seed._exec("UPDATE jobs SET owner_pid = 999999999, owner_started = 1, owner_instance = 'gone'")
    seed.close()
    from localmesh.api import create_app

    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    url = f"/v1/videos/{kind}_x" if kind == "video" else f"/api/cad/jobs/{kind}_x"
    body = client.get(url).json()
    assert body["status"] == "interrupted"
