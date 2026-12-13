"""A new chat born in a project (#152, steps 2-3): the composer's project chip goes with the request that creates the
chat (a typed turn, a voice turn, an image / video / music / part request), and the server puts the chat in the
project when that request creates it, only for a live project (not deleted, not archived). The answer says where
the chat really is, so the page never claims a project the chat is not in."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh import media_chat
from localmesh.api import create_app
from localmesh.runtime.gpu_governor import GpuGovernor
from localmesh.storage.db import SessionStore


def _done(client: TestClient, body: dict) -> dict:
    """The payload of the done event of one /api/run/stream request."""
    with client.stream("POST", "/api/run/stream", json=body) as r:
        assert r.status_code == 200
        event, done = "", None
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event == "done":
                done = json.loads(line.split(":", 1)[1])
    assert done is not None, "no done event"
    return done


def test_a_first_turn_with_a_project_is_saved_and_lands_in_the_project(tmp_path: Path) -> None:
    """Regression: the chip's project_id was passed to save_turn twice (TypeError, caught as saved=False), so every
    first turn of a project chat was lost."""
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    pid = client.post("/api/projects", json={"name": "Cucina"}).json()["project"]["project_id"]
    done = _done(client, {"prompt": "ciao", "session_id": "n1", "project_id": pid})
    assert done["saved"] is True and done["save_error"] == ""
    assert done["project_id"] == pid  # where the chat really is
    data = client.get("/api/sessions/n1").json()
    assert data["project_id"] == pid and [m["role"] for m in data["messages"]] == ["user", "assistant"]
    # a next turn: saved too, and the chat stays where it is
    assert _done(client, {"prompt": "ancora", "session_id": "n1"})["project_id"] == pid
    # no chip: no project
    done = _done(client, {"prompt": "ciao", "session_id": "n2"})
    assert done["saved"] is True and done["project_id"] is None


def test_an_archived_or_unknown_project_never_gets_a_new_chat(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    pid = client.post("/api/projects", json={"name": "Old", "instructions": "Rispondi in rima."}).json()["project"]["project_id"]
    assert client.patch(f"/api/projects/{pid}", json={"archived": True}).status_code == 200
    done = _done(client, {"prompt": "ciao", "session_id": "a1", "project_id": pid})
    assert done["saved"] is True and done["project_id"] is None
    assert client.get("/api/sessions/a1").json()["project_id"] is None
    store = client.app.state.ctx.store
    assert store.project_for_turn("a2", pid) is None  # its instructions are not used for a chat it does not get
    done = _done(client, {"prompt": "ciao", "session_id": "a3", "project_id": "p_ffffffffffffffff"})
    assert done["saved"] is True and done["project_id"] is None
    # a chat already in a project that is archived later keeps it (and its instructions)
    live = client.post("/api/projects", json={"name": "Live", "instructions": "Sii breve."}).json()["project"]["project_id"]
    _done(client, {"prompt": "ciao", "session_id": "a4", "project_id": live})
    client.patch(f"/api/projects/{live}", json={"archived": True})
    assert _done(client, {"prompt": "di nuovo", "session_id": "a4"})["project_id"] == live
    assert store.project_for_turn("a4")["project_id"] == live


# -- media: the chat is created in the project when the job starts ---------------------------------
def test_media_chat_start_creates_the_chat_in_a_live_project_only(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "db.sqlite")
    pid = store.create_project("Foto")["project_id"]
    other = store.create_project("Altro")["project_id"]
    gone = store.create_project("Archiviato")["project_id"]
    store.update_project(gone, archived=True)

    assert media_chat.start(store, "m1", "image", "a red boat", pid)
    assert store.get_session("m1")["project_id"] == pid
    assert media_chat.start(store, "m1", "image", "again", other)  # an existing chat is not moved by a request
    assert store.get_session("m1")["project_id"] == pid
    assert media_chat.start(store, "m2", "video", "a wave", gone)
    assert store.get_session("m2")["project_id"] is None
    assert media_chat.start(store, "m3", "music", "a song", "p_ffffffffffffffff")
    assert store.get_session("m3")["project_id"] is None
    assert media_chat.start(store, "m4", "part", "a cube")
    assert store.get_session("m4")["project_id"] is None


class _Tenant:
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


class _Music(_Tenant):
    model = "acestep-v15-xl-turbo"

    def __init__(self, gate: threading.Event) -> None:
        super().__init__("music")
        self.gate = gate

    def generate_song(self, body):
        self.gate.wait(5)
        return b"ID3\x04fake-mp3", "audio/mpeg"

    def cancel(self):
        pass


def test_a_song_from_a_project_home_is_in_the_project_while_it_is_made(tmp_path: Path) -> None:
    """The chat is in the project from the moment the job starts: New chat or a reload meanwhile (the page that would
    have moved it is gone) changes nothing."""
    gate = threading.Event()
    gov = GpuGovernor({"llm": _Tenant("llm", loaded=True), "music": _Music(gate)}, "llm", min_default_s=0, quiet_s=0,
                      log=lambda m: None, background=False)
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov)
    app.state.ctx.music_writer = lambda p: {"title": "Estate", "caption": "pop", "lyrics": "[Instrumental]"}
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "Canzoni"}).json()["project"]["project_id"]
    r = client.post("/api/music", json={"prompt": "una canzone", "session_id": "song1", "project_id": pid})
    assert r.status_code == 200, r.text
    assert client.get("/api/sessions/song1").json()["project_id"] == pid  # before the job ends
    listed = client.get("/api/sessions", params={"project": pid}).json()["sessions"]
    assert [s["session_id"] for s in listed] == ["song1"]
    gate.set()
    mid = r.json()["id"]
    for _ in range(200):
        if client.get(f"/api/music/{mid}").json()["status"] == "completed":
            break
        time.sleep(0.02)
    assert client.get("/api/sessions/song1").json()["project_id"] == pid


# -- voice -----------------------------------------------------------------------------------------
class _Piper:
    def voices(self) -> list[str]:
        return ["it_IT-paola-medium"]

    def voice_for(self, lang: str):
        return "it_IT-paola-medium" if lang == "it" else None

    def synthesize(self, text: str, voice: str) -> bytes:
        return b"RIFF" + text.encode()


def _voice(client: TestClient, **body) -> dict:
    with client.stream("POST", "/api/voice/turn", json=body) as r:
        assert r.status_code == 200, r.read()
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert events[-1]["type"] == "done", events
    return events[-1]


def test_a_voice_turn_from_a_project_home_creates_the_chat_in_the_project(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=_Piper()))
    pid = client.post("/api/projects", json={"name": "Voce"}).json()["project"]["project_id"]
    done = _voice(client, text="Ciao, come stai?", lang="it", session_id="v1", project_id=pid)
    assert done["saved"] is True and done["project_id"] == pid
    assert client.get("/api/sessions/v1").json()["project_id"] == pid
    # the done event says the chat's real project: an archived one is not applied, and the page must not claim it
    client.patch(f"/api/projects/{pid}", json={"archived": True})
    done = _voice(client, text="Ciao", lang="it", session_id="v2", project_id=pid)
    assert done["saved"] is True and done["project_id"] is None
    assert client.get("/api/sessions/v2").json()["project_id"] is None
    assert _voice(client, text="Ciao", lang="it", session_id="v3")["project_id"] is None


def test_a_voice_turn_gets_the_instructions_of_the_project_it_is_born_in(tmp_path: Path, monkeypatch) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=_Piper()))
    pid = client.post("/api/projects", json={"name": "Rime", "instructions": "Rispondi sempre in rima."}).json()[
        "project"]["project_id"]
    store = client.app.state.ctx.store
    seen: list = []
    real = store.project_for_turn

    def spy(session_id, project_id=None):
        out = real(session_id, project_id)
        seen.append(out)
        return out

    monkeypatch.setattr(store, "project_for_turn", spy)
    _voice(client, text="Ciao", lang="it", session_id="vi1", project_id=pid)
    assert seen and seen[0] is not None and seen[0]["instructions"] == "Rispondi sempre in rima."
