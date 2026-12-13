"""The job log (#145): long jobs survive a restart as "interrupted", Retry goes through the normal route, and the
reconciliation never touches processes or locks LocalMesh did not start."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from localmesh.runtime.gpu_governor import GpuGovernor
from localmesh.storage.jobs import INTERRUPTED_ERROR, JobLog, LoggedJob, process_alive, process_started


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
    # another LocalMesh on the same home, in its own process: it holds its instance lock while it runs
    script = ("import sys, time; from localmesh.storage.jobs import JobLog; "
              f"j = JobLog({str(tmp_path / 'jobs.db')!r}); print(j.instance, flush=True); time.sleep(60)")
    foreign = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                               env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    try:
        other_instance = foreign.stdout.readline().strip()
        assert other_instance
        lock = tmp_path / "gpu.lock"
        lock.write_text("another-app-4242", encoding="utf-8")
        seed = JobLog(tmp_path / "jobs.db")
        # 1) a job whose owner is that live LocalMesh: left as it is (even with a stepped clock: no start times)
        seed.create("video_live", "video", state="running", request={"prompt": "x"}, retryable=True)
        seed._exec("UPDATE jobs SET owner_pid = ?, owner_started = ?, owner_instance = ? WHERE id = 'video_live'",
                   (foreign.pid, (process_started(foreign.pid) or 0) + 3600, other_instance))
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
    first.flush()  # writes are queued: make the row visible to the other connection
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


# -- review fixes ------------------------------------------------------------------------------------------


def _interrupted(jl_path, job_id, kind="music", session_id=None, created_at=None, request=None):
    seed = JobLog(jl_path)
    seed.create(job_id, kind, state="running", session_id=session_id, request=request or {"prompt": "sea"},
                retryable=True, created_at=created_at)
    seed.close()  # its instance lock is released: the next start finds the owner gone


def test_finished_answers_never_push_an_interrupted_job_out_of_activity(tmp_path) -> None:
    _interrupted(tmp_path / "jobs.db", "video_old", kind="video", created_at=time.time() - 86400)
    seed = JobLog(tmp_path / "jobs.db")
    for i in range(40):  # a busy day of chat answers after it
        seed.create(f"chat_{i}", "chat", state="completed", title=f"answer {i}")
    seed.create("chat_cut", "chat", state="running", title="cut answer")
    seed.close()
    jl = JobLog(tmp_path / "jobs.db")
    jl.reconcile()
    ids = [r["id"] for r in jl.earlier(30)]
    assert "video_old" in ids and "chat_cut" in ids  # interrupted: listed; the old video keeps its Retry
    assert not any(i.startswith("chat_") and i != "chat_cut" for i in ids)  # finished answers stay in their chat


def test_retry_neither_repeats_the_request_nor_brings_back_a_deleted_chat(tmp_path) -> None:
    from localmesh.api import create_app

    log: list[str] = []
    app0 = create_app(mock=True, db_path=tmp_path / "db.sqlite")
    store = app0.state.ctx.store
    for sid in ("s1", "s9"):
        store.upsert_session(sid, title="piano")
        store.append_message(sid, "user", "piano sul mare", telemetry={"media": "music"})
    app0.state.ctx.job_log.close()
    _interrupted(tmp_path / "jobs.db", "music_a", session_id="s1", request={"prompt": "piano sul mare", "session_id": "s1"})
    _interrupted(tmp_path / "jobs.db", "music_b", session_id="s9", request={"prompt": "piano sul mare", "session_id": "s9"})
    music = FakeMusic(log)
    app = _app(tmp_path, _gov(log, music=music), _plan)
    store = app.state.ctx.store
    # the restart is said in the chat the job was asked from
    msgs = store.get_session("s1")["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and "interrupted by a restart" in msgs[-1]["content"]
    client = TestClient(app)
    new_id = client.post("/api/jobs/music/music_a/retry").json()["id"]
    assert _wait_music(client, new_id)["status"] == "completed"
    for _ in range(200):  # the result is written in the chat just after the job completes
        roles = [m["role"] for m in store.get_session("s1")["messages"]]
        if len(roles) == 3:
            break
        time.sleep(0.02)
    assert roles == ["user", "assistant", "assistant"]  # the request is not written a second time
    # a chat deleted since: Retry is refused (and Activity says why), the chat is not created again
    store.delete_session("s9")
    entry = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == "music_b")
    assert entry["retryable"] is True and entry["session_exists"] is False
    r = client.post("/api/jobs/music/music_b/retry")
    assert r.status_code == 409 and "deleted" in r.json()["detail"]
    assert not store.session_exists("s9") and len(music.bodies) == 1
    assert app.state.ctx.job_log.get("music_b")["retried_by"] is None  # offered again if the chat came back


def test_liveness_survives_a_clock_step_and_a_null_start_time_is_not_trusted(tmp_path, monkeypatch) -> None:
    live = JobLog(tmp_path / "jobs.db")  # alive: holds its lock
    live.create("img_live", "image", state="running")
    # the wall clock jumps: the recorded start time no longer matches the process; the lock still says alive
    live._exec("UPDATE jobs SET owner_started = owner_started + 3600 WHERE id = 'img_live'")
    other = JobLog(tmp_path / "jobs.db")
    assert other.reconcile()["interrupted"] == [] and other.get("img_live")["state"] == "running"
    # when the lock cannot be checked: a pid without its start time (maybe reused) counts as gone
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        live._exec("INSERT INTO jobs (id, kind, state, created_at, updated_at, owner_pid, owner_instance) "
                   "VALUES ('img_null', 'image', 'running', 1, 1, ?, 'unknown')", (sleeper.pid,))
        third = JobLog(tmp_path / "jobs.db")
        monkeypatch.setattr(third, "instance_alive", lambda inst: None)
        assert "img_null" in third.reconcile()["interrupted"]
        assert sleeper.poll() is None  # and the process is left alone
    finally:
        sleeper.kill()
        sleeper.wait()


def test_writes_never_wait_on_a_locked_database(tmp_path) -> None:
    import sqlite3

    jl = JobLog(tmp_path / "jobs.db")
    jl.create("music_w", "music", state="running")
    jl.flush()
    other = sqlite3.connect(str(tmp_path / "jobs.db"), isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")  # another process holds the write lock
    t0 = time.monotonic()
    for _ in range(20):
        jl.update("music_w", state="running", error="x")
    jl.update("music_w", state="completed")
    assert time.monotonic() - t0 < 0.2  # queued: the caller (a route, the governor) does not wait
    other.execute("ROLLBACK")
    other.close()
    assert jl.get("music_w")["state"] == "completed"  # and it lands once the lock is gone


def test_a_retry_claim_is_conditional_and_pollers_get_the_kind_words(tmp_path) -> None:
    from localmesh.storage.jobs import kind_status

    jl = JobLog(tmp_path / "jobs.db")
    jl.create("music_c", "music", state="interrupted")
    assert jl.claim_retry("music_c", "pending:a") is True
    assert jl.claim_retry("music_c", "pending:b") is False  # one claim wins, also across processes
    jl.release_retry("music_c", "pending:a")
    assert jl.claim_retry("music_c", "pending:b") is True
    assert kind_status("part", "completed") == "done" and kind_status("part", "queued") == "pending"
    assert kind_status("video", "running") == "in_progress" and kind_status("music", "running", "writing") == "writing"
    assert kind_status("video", "interrupted") == "interrupted"


def test_a_stale_chat_run_replaced_by_a_new_send_is_marked_over(tmp_path) -> None:
    from localmesh.api import create_app

    app = create_app(mock=True, db_path=tmp_path / "db.sqlite")
    ctx = app.state.ctx
    old = LoggedJob({"id": "chat_old", "session_id": "s1", "status": "running", "started_at": time.time() - 60},
                    log=ctx.job_log, kind="chat")
    ctx.job_log.create("chat_old", "chat", state="running", session_id="s1")
    ctx.active_runs["s1"] = old  # never started its worker: stale after 30 s
    r = TestClient(app).post("/api/run/stream", json={"prompt": "ciao", "session_id": "s1"})
    assert r.status_code == 200
    assert old["status"] == "error" and ctx.job_log.get("chat_old")["state"] == "failed"
