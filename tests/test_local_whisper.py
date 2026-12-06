"""Local Whisper: when installed it transcribes the voice mode and /v1/audio/transcriptions instead of Speaches."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.routes_voice import _stt_prompt
from localmesh.runtime.whisper import LocalWhisper, default_threads


class FakeWhisper:
    model_id = "whisper-large-v3-turbo"

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[dict] = []
        self.fail = fail

    def installed(self) -> bool:
        return True

    def warm(self) -> None:
        pass

    def transcribe(self, audio: bytes, *, language=None, prompt: str = "") -> str:
        if self.fail:
            raise RuntimeError("worker crashed")
        self.calls.append({"audio": audio, "language": language, "prompt": prompt})
        return "Allora Claudia, come stai oggi?"


class FakeSpeech:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def status(self):
        return {"transcription": "Systran/faster-whisper-small", "speech": None}

    def transcribe(self, audio, filename, ctype, fields):
        self.calls.append(dict(fields))
        return httpx.Response(200, json={"text": "from speaches"})


def _client(tmp_path: Path, whisper=None, speech=None) -> tuple[TestClient, object]:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", whisper_stt=whisper)
    app.state.ctx.speech = speech
    return TestClient(app), app.state.ctx


def _voice_turn(client: TestClient, **data) -> list[dict]:
    files = {"file": ("voice.webm", b"\x1aE\xdf\xa3fake", "audio/webm")}
    with client.stream("POST", "/api/voice/turn", files=files, data={"lang": "it", **data}) as r:
        return [json.loads(line) for line in r.iter_lines() if line]


def test_the_voice_mode_uses_the_local_whisper_first(tmp_path: Path) -> None:
    whisper, speech = FakeWhisper(), FakeSpeech()
    client, _ = _client(tmp_path, whisper, speech)
    events = _voice_turn(client)
    assert events[0] == {**events[0], "type": "transcript", "text": "Allora Claudia, come stai oggi?"}
    assert whisper.calls[0]["language"] == "it" and whisper.calls[0]["audio"].startswith(b"\x1aE")
    assert speech.calls == []
    media = client.get("/api/media").json()
    assert media["voice"]["stt"] == "whisper" and media["voice"]["transcription"] is True
    assert media["speech"]["transcription"] == "whisper-large-v3-turbo"  # dictation uses it too


def test_another_node_using_this_one_as_speech_server_gets_the_local_whisper(tmp_path: Path) -> None:
    from localmesh.runtime.media import SpeechService

    whisper, speech = FakeWhisper(), FakeSpeech()
    speech.models = lambda fresh=False: [{"id": "Systran/faster-whisper-small", "task": "automatic-speech-recognition"}]
    client, _ = _client(tmp_path, whisper, speech)
    asr = [m["id"] for m in client.get("/v1/models").json()["data"] if m.get("task") == "automatic-speech-recognition"]
    assert asr == ["whisper-large-v3-turbo", "Systran/faster-whisper-small"]
    remote = SpeechService("http://peer:8800")
    remote._models = (1e18, client.get("/v1/models").json()["data"])  # what the other node sees
    assert remote._pick("automatic-speech-recognition", None) == "whisper-large-v3-turbo"


def test_a_failing_local_whisper_falls_back_to_the_speech_server(tmp_path: Path) -> None:
    speech = FakeSpeech()
    client, _ = _client(tmp_path, FakeWhisper(fail=True), speech)
    events = _voice_turn(client)
    assert events[0]["text"] == "from speaches" and speech.calls[0]["language"] == "it"
    alone, _ = _client(tmp_path / "b", FakeWhisper(fail=True), None)
    assert _voice_turn(alone)[-1]["type"] == "error"


def test_openai_transcriptions_route_answers_locally_for_json_and_text(tmp_path: Path) -> None:
    whisper, speech = FakeWhisper(), FakeSpeech()
    client, _ = _client(tmp_path, whisper, speech)
    files = {"file": ("a.wav", b"RIFFxxxx", "audio/wav")}
    r = client.post("/v1/audio/transcriptions", files=files, data={"model": "whisper-1", "language": "it"})
    assert r.json() == {"text": "Allora Claudia, come stai oggi?"} and whisper.calls[-1]["language"] == "it"
    r = client.post("/v1/audio/transcriptions", files=files, data={"response_format": "text"})
    assert r.text == "Allora Claudia, come stai oggi?"
    # segments/subtitles, or a Speaches model asked by name: still the speech server
    client.post("/v1/audio/transcriptions", files=files, data={"response_format": "verbose_json"})
    client.post("/v1/audio/transcriptions", files=files, data={"model": "Systran/faster-whisper-small"})
    assert len(speech.calls) == 2 and len(whisper.calls) == 2
    # no speech server: the local Whisper alone serves json/text and refuses the rest clearly
    alone, _ = _client(tmp_path / "b", FakeWhisper(), None)
    assert alone.post("/v1/audio/transcriptions", files=files).status_code == 200
    assert alone.post("/v1/audio/transcriptions", files=files, data={"response_format": "srt"}).status_code == 400


def test_the_character_name_reaches_whisper_as_a_sentence(tmp_path: Path) -> None:
    assert _stt_prompt("it", "Claudia") == "Conversazione con Claudia."
    assert _stt_prompt("en", "Claudia") == "A conversation with Claudia."
    assert _stt_prompt("it", "") == ""


def test_not_installed_and_threads(tmp_path: Path, monkeypatch) -> None:
    w = LocalWhisper(home=tmp_path)
    assert not w.installed()
    monkeypatch.setenv("LOCALMESH_WHISPER_THREADS", "3")
    assert default_threads() == 3
    monkeypatch.setenv("LOCALMESH_WHISPER_THREADS", "x")
    assert 1 <= default_threads() <= 16
