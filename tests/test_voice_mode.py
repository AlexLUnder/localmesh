"""Voice mode: sentences cut from the token stream, spoken one by one, saved as an ordinary chat turn."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh import routes_voice
from localmesh.api import create_app
from localmesh.runtime.piper import PiperError, PiperTTS, voice_urls
from localmesh.runtime.voice_text import SentenceStream, speakable


def _stream(text: str, step: int = 3) -> list[str]:
    s = SentenceStream()
    out: list[str] = []
    for i in range(0, len(text), step):
        out += s.feed(text[i : i + step])
    return out + s.flush()


def test_sentences_come_out_as_they_end_and_abbreviations_do_not_split() -> None:
    got = _stream("Ciao! Sto bene, grazie. E tu come stai oggi? Il dott. Rossi arriva alle 3.30 di domani. Fine")
    assert got == ["Ciao! Sto bene, grazie.", "E tu come stai oggi?", "Il dott. Rossi arriva alle 3.30 di domani.", "Fine"]
    first = SentenceStream()
    assert first.feed("Certo, te lo spiego subito. E poi") == ["Certo, te lo spiego subito."]  # before the answer ends


def test_code_markdown_links_and_tags_are_not_spoken() -> None:
    got = _stream("Ecco il codice:\n```python\nprint('a. b. c.')\n```\nFatto, l'ho messo nella chat.")
    assert got == ["Ecco il codice: Fatto, l'ho messo nella chat."]
    assert speakable("**Certo!** Vedi [la guida](https://example.com) 😀 [happy] `x = 1`") == "Certo! Vedi la guida x = 1"
    long = _stream("parola " * 120)
    assert len(long) > 1 and all(len(p) <= 260 for p in long)  # a sentence that never ends is still cut


class FakePiper:
    def __init__(self, fail: bool = False) -> None:
        self.said: list[tuple[str, str]] = []
        self.fail = fail

    def voices(self) -> list[str]:
        return ["it_IT-paola-medium"]

    def voice_for(self, lang: str):
        return "it_IT-paola-medium" if lang == "it" else None

    def synthesize(self, text: str, voice: str) -> bytes:
        if self.fail:
            raise PiperError("voice crashed")
        self.said.append((voice, text))
        return b"RIFF" + text.encode()


def _turn(client: TestClient, **body) -> list[dict]:
    with client.stream("POST", "/api/voice/turn", json=body) as r:
        assert r.status_code == 200, r.read()
        return [json.loads(line) for line in r.iter_lines() if line]


def test_a_spoken_turn_streams_sentences_with_audio_and_is_a_chat_turn(tmp_path: Path) -> None:
    piper = FakePiper()
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=piper))
    assert client.get("/api/media").json()["voice"] == {"transcription": False, "tts": "piper", "voices": ["it_IT-paola-medium"]}
    events = _turn(client, text="Ciao, come stai?", lang="it", session_id="v1")
    kinds = [e["type"] for e in events]
    assert kinds[0] == "transcript" and kinds[-1] == "done" and kinds.count("sentence") >= 2
    sentences = [e for e in events if e["type"] == "sentence"]
    assert [e["index"] for e in sentences] == list(range(len(sentences))) and all(e["audio"] for e in sentences)
    assert [t for _v, t in piper.said] == [e["text"] for e in sentences]  # spoken in order, one by one
    done = events[-1]
    assert done["compaction"]["used_chars"] > 0 and "first_sentence_ms" in done["timing"] and not done["voice_failed"]
    saved = client.get("/api/sessions/v1").json()["messages"]
    assert saved[0]["content"] == "Ciao, come stai?"  # the person's words, without the "answer for speech" guidance
    assert saved[1]["role"] == "assistant" and saved[1]["content"] == done["reply"]


def test_a_voice_that_fails_still_gives_the_text(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=FakePiper(fail=True)))
    events = _turn(client, text="Ciao", lang="it", session_id="v2")
    assert all(e["audio"] is None for e in events if e["type"] == "sentence") and events[-1]["voice_failed"] is True


def test_empty_turns_and_missing_speech_server(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=FakePiper()))
    assert client.post("/api/voice/turn", json={"lang": "it"}).status_code == 400
    files = {"file": ("voice.webm", b"\x1aE\xdf\xa3fake", "audio/webm")}
    with client.stream("POST", "/api/voice/turn", files=files, data={"lang": "it"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert events[-1]["type"] == "error" and "speech server" in events[-1]["detail"]  # no --speech-url here


def test_let_me_think_is_said_only_when_the_model_is_late(tmp_path: Path, monkeypatch) -> None:
    piper = FakePiper()
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=piper))
    assert not [e for e in _turn(client, text="Ciao", lang="it") if e["type"] == "filler"]  # the mock answers at once
    monkeypatch.setattr(routes_voice, "FILLER_AFTER_S", 0.0)
    late = _turn(client, text="Ciao", lang="it")
    fillers = [e for e in late if e["type"] == "filler"]
    assert len(fillers) <= 1 and late[-1]["type"] == "done"
    assert not [e for e in _turn(client, text="Hello", lang="en") if e["type"] == "filler"]  # no local English voice


def test_piper_voice_names_and_missing_install(tmp_path: Path) -> None:
    model, config = voice_urls("it_IT-paola-medium")
    assert model.endswith("/it/it_IT/paola/medium/it_IT-paola-medium.onnx") and config == model + ".json"
    try:
        voice_urls("paola")
    except PiperError as exc:
        assert "not a Piper voice name" in str(exc)
    else:
        raise AssertionError("a bad voice name must be refused")
    tts = PiperTTS(tmp_path / "piper")
    assert tts.voices() == [] and tts.voice_for("it") is None


def test_speech_api_answers_with_a_local_voice_when_one_fits(tmp_path: Path) -> None:
    piper = FakePiper()
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=piper))
    by_lang = client.post("/v1/audio/speech", json={"input": "Buongiorno a tutti.", "response_format": "wav", "language": "it"})
    assert by_lang.status_code == 200 and by_lang.headers["content-type"] == "audio/wav" and by_lang.content.startswith(b"RIFF")
    by_name = client.post("/v1/audio/speech", json={"input": "Ciao.", "response_format": "wav", "voice": "it_IT-paola-medium"})
    assert by_name.status_code == 200 and piper.said[-1] == ("it_IT-paola-medium", "Ciao.")
    # no local voice for the language, or another format: the speech server's job (none configured here)
    assert client.post("/v1/audio/speech", json={"input": "Hello.", "response_format": "wav", "language": "en"}).status_code == 404
    assert client.post("/v1/audio/speech", json={"input": "Ciao.", "response_format": "mp3", "language": "it"}).status_code == 404
