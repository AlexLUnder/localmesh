"""Music: the chat model plans the song, the music worker composes it in its GPU turn, the library keeps it."""

from __future__ import annotations

import time

from localmesh.routes_music import NO_LYRICS_NOTICE, MusicRequest, _clean, parse_song_json, wants_instrumental
from localmesh.runtime.gpu_governor import GpuGovernor, MusicTenant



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
        self.cancelled = 0

    def generate_song(self, body):
        assert self.loaded  # only inside its turn
        self.bodies.append(body)
        return b"ID3\x04fake-mp3", "audio/mpeg"

    def cancel(self):
        self.cancelled += 1


def _wait(client, mid):
    for _ in range(200):
        snap = client.get(f"/api/music/{mid}").json()
        if snap["status"] in {"completed", "failed", "cancelled"}:
            return snap
        time.sleep(0.02)
    return snap


def _app(tmp_path, music, log, writer=None):
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    tenants = {"llm": FakeTenant("llm", log, loaded=True), "music": music}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, log=lambda m: None, background=False)
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov)
    if writer is not None:
        app.state.ctx.music_writer = writer
    return TestClient(app), gov


def test_a_song_is_planned_composed_in_its_turn_and_kept(tmp_path) -> None:
    log: list[str] = []
    music = FakeMusic(log)
    asked: list[str] = []

    def writer(prompt):
        asked.append(prompt)
        return {"title": "Estate", "caption": "happy italian pop, female vocals", "language": "it", "duration": 65,
                "bpm": 120, "lyrics": "[Verse]\nSabbia calda\n\n[Chorus]\nL'estate è qui"}

    client, gov = _app(tmp_path, music, log, writer)
    assert client.get("/health").json()["media"]["music"] is True
    assert client.get("/api/media").json()["music"] == {"model": "acestep-v15-xl-turbo"}
    r = client.post("/api/music", json={"prompt": "una canzone pop sull'estate", "session_id": "s1"})
    assert r.status_code == 200 and r.json()["status"] in {"queued", "writing", "in_progress", "completed"}
    mid = r.json()["id"]
    snap = _wait(client, mid)
    assert snap["status"] == "completed", snap
    assert asked == ["una canzone pop sull'estate"]
    body = music.bodies[0]
    assert body["caption"] == "happy italian pop, female vocals" and body["language"] == "it"
    assert body["duration"] == 65 and body["bpm"] == 120 and body["instrumental"] is False
    assert body["lyrics"].startswith("[Verse]")
    assert log == ["release llm", "prepare music"]
    assert snap["title"] == "Estate" and snap["file"] == "song.mp3"
    content = client.get(f"/api/music/{mid}/content")
    assert content.status_code == 200 and content.headers["content-type"] == "audio/mpeg" and content.content.startswith(b"ID3")
    # in Activity, in the library, and still there after a restart
    jobs = client.get("/api/jobs").json()["jobs"]
    assert any(j["id"] == mid and j["kind"] == "music" and j["status"] == "completed" for j in jobs)
    item = client.get(f"/api/library/{mid}").json()
    assert item["kind"] == "music" and item["extra"]["lyrics"].startswith("[Verse]")
    assert client.get("/api/library?kind=music").json()["items"][0]["id"] == mid
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    restarted = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov))
    old = restarted.get(f"/api/music/{mid}").json()
    assert old["status"] == "completed" and old["title"] == "Estate"
    assert restarted.get(f"/api/music/{mid}/content").content.startswith(b"ID3")
    assert restarted.get(f"/api/library/{mid}/files/song.mp3").headers["content-type"] == "audio/mpeg"


def test_the_request_can_skip_the_chat_model_and_bad_input_is_refused(tmp_path) -> None:
    log: list[str] = []
    music = FakeMusic(log)

    def writer(prompt):
        raise AssertionError("not asked: caption and instrumental were given")

    client, _ = _app(tmp_path, music, log, writer)
    r = client.post("/api/music", json={"caption": "lo-fi hip hop, rhodes", "instrumental": True, "duration": 30})
    snap = _wait(client, r.json()["id"])
    assert snap["status"] == "completed", snap
    assert music.bodies[0]["lyrics"] == "[Instrumental]" and music.bodies[0]["instrumental"] is True
    assert music.bodies[0]["duration"] == 30
    assert client.post("/api/music", json={"prompt": " "}).status_code == 400
    assert client.post("/api/music", json={"prompt": "x", "duration": 5000}).status_code == 400
    assert client.post("/api/jobs/music/nope/cancel").status_code == 404


def test_a_chat_model_that_does_not_answer_json_still_gives_music(tmp_path) -> None:
    log: list[str] = []
    music = FakeMusic(log)
    client, _ = _app(tmp_path, music, log)  # the mock chat model answers prose, not JSON
    r = client.post("/api/music", json={"prompt": "epic orchestral battle music"})
    snap = _wait(client, r.json()["id"])
    assert snap["status"] == "completed", snap
    assert music.bodies[0]["caption"] == "epic orchestral battle music"
    assert music.bodies[0]["instrumental"] is True and music.bodies[0]["duration"] == 60
    # words were not ruled out, so the instrumental is not handed back silently
    assert snap["notice"] == NO_LYRICS_NOTICE
    assert client.get(f"/api/library/{snap['id']}").json()["extra"]["notice"] == NO_LYRICS_NOTICE


def test_the_lyrics_writer_gets_a_second_try_before_the_notice(tmp_path) -> None:
    log: list[str] = []
    music = FakeMusic(log)
    asked: list[str] = []

    def flaky(prompt):
        asked.append(prompt)
        if len(asked) == 1:
            raise ValueError("no JSON object in the reply")
        return {"title": "Mare", "caption": "italian pop", "language": "it", "lyrics": "[Verse]\nIl mare"}

    client, _ = _app(tmp_path, music, log, flaky)
    snap = _wait(client, client.post("/api/music", json={"prompt": "una canzone sul mare"}).json()["id"])
    assert snap["status"] == "completed", snap
    assert len(asked) == 2 and "notice" not in snap
    assert music.bodies[0]["instrumental"] is False and music.bodies[0]["lyrics"].startswith("[Verse]")

    def broken(prompt):
        asked.append(prompt)
        raise ValueError("no JSON object in the reply")

    asked.clear()
    client.app.state.ctx.music_writer = broken
    snap = _wait(client, client.post("/api/music", json={"prompt": "una canzone sul mare"}).json()["id"])
    assert snap["status"] == "completed" and len(asked) == 2 and snap["notice"] == NO_LYRICS_NOTICE


def test_a_clearly_instrumental_request_keeps_the_quiet_fallback(tmp_path) -> None:
    log: list[str] = []
    music = FakeMusic(log)
    asked: list[str] = []

    def broken(prompt):
        asked.append(prompt)
        raise ValueError("no JSON object in the reply")

    client, _ = _app(tmp_path, music, log, broken)
    snap = _wait(client, client.post("/api/music", json={"prompt": "a lo-fi beat to study, instrumental"}).json()["id"])
    assert snap["status"] == "completed", snap
    assert len(asked) == 1 and "notice" not in snap and music.bodies[0]["instrumental"] is True
    assert wants_instrumental(MusicRequest(prompt="musica di sottofondo per un video"))
    assert wants_instrumental(MusicRequest(prompt="una canzone", instrumental=True))
    assert not wants_instrumental(MusicRequest(prompt="una canzone d'amore in italiano"))


def test_a_running_song_is_never_evicted_from_the_job_list(tmp_path) -> None:
    log: list[str] = []
    music = FakeMusic(log)
    client, _ = _app(tmp_path, music, log, lambda p: {"caption": "x", "lyrics": "[Instrumental]"})
    jobs = client.app.state.ctx.music_jobs
    jobs["music_running"] = {"id": "music_running", "status": "in_progress", "prompt": "x"}
    for i in range(100):
        jobs[f"music_done{i}"] = {"id": f"music_done{i}", "status": "completed", "prompt": "x"}
    snap = _wait(client, client.post("/api/music", json={"prompt": "instrumental"}).json()["id"])
    assert snap["status"] == "completed"
    assert "music_running" in jobs and "music_done0" not in jobs and len(jobs) == 100


def test_a_node_without_music_says_so(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    plain = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    assert plain.post("/api/music", json={"prompt": "x"}).status_code == 404
    assert plain.get("/api/media").json()["music"] is None


def test_song_plans_are_parsed_and_bounded() -> None:
    plan = parse_song_json('<think>hmm</think>Ecco:\n```json\n{"caption": "rock", "lyrics": "[Verse]\\nGo", '
                           '"duration": 900, "bpm": 999, "language": "EN"}\n```')
    song = _clean(plan, MusicRequest(prompt="rock song"))
    assert song["duration"] == 240 and song["bpm"] is None and song["language"] == "en"
    assert song["instrumental"] is False and song["lyrics"] == "[Verse]\nGo"
    # the request's own fields win
    song = _clean(plan, MusicRequest(prompt="x", lyrics="", duration=20, bpm=90))
    assert song["instrumental"] is True and song["lyrics"] == "[Instrumental]" and song["duration"] == 20 and song["bpm"] == 90


def test_the_music_tenant_starts_its_worker_from_the_ace_step_checkout(tmp_path) -> None:
    t = MusicTenant("music", "C:/ace/.venv/Scripts/python.exe", str(tmp_path / "ACE-Step-1.5"), lock_path="gpu.lock")
    argv = t._argv()
    assert argv[1].endswith("music_worker.py") and argv[argv.index("--ace") + 1].endswith("ACE-Step-1.5")
    assert argv[argv.index("--model") + 1] == "acestep-v15-xl-turbo" and argv[argv.index("--port") + 1] == "11438"
    assert t._log_file() == tmp_path / "music-worker.log"
    # a dead worker's lock is LocalMesh's to clear, another program's is not
    lock = tmp_path / "gpu.lock"
    t.lock_path = str(lock)
    lock.write_text("localmesh-music-999999-abc-1")
    t._clear_stale_lock()
    assert not lock.exists()
    lock.write_text("dr-eggbot test")
    t._clear_stale_lock()
    assert lock.exists()


def test_the_music_worker_removes_a_stale_lock_of_its_own_dead_process(tmp_path) -> None:
    import localmesh.runtime.music_worker as mw

    lock = tmp_path / "gpu.lock"
    lock.write_text("localmesh-music-999999999-abc-1")
    mw.take_lock(str(lock))
    assert lock.read_text().startswith(f"localmesh-music-{__import__('os').getpid()}-")
    mw.release_lock()
    assert not lock.exists()
