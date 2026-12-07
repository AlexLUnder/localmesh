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
    assert client.get("/api/media").json()["voice"] == {"transcription": False, "stt": None, "tts": "piper",
                                                    "voices": ["it_IT-paola-medium"]}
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


class TimedPiper(FakePiper):
    """Answers like the real worker: WAV with half a second of voice between silences, and the phonemes."""

    def synthesize_timed(self, text: str, voice: str) -> dict:
        import io
        import struct
        import wave

        rate = 1000
        frames = [0] * 100 + [8000] * 500 + [0] * 100
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(struct.pack(f"<{len(frames)}h", *frames))
        self.said.append((voice, text))
        return {"wav": buf.getvalue(), "phonemes": ["m", "ˈ", "a", ",", " ", "s", "i"], "aligned": None}


def test_visemes_follow_the_phonemes_over_the_voiced_audio() -> None:
    from localmesh.runtime.visemes import timeline, viseme_of

    assert [viseme_of(p) for p in ["m", "a", "ɛ", "i", "o", "u", "f", "s", "ʃ", "k", "n", "r", ",", " "]] == [
        "PP", "aa", "E", "I", "O", "U", "FF", "SS", "CH", "kk", "nn", "RR", "sil", "sil"]
    samples = [0] * 100 + [8000] * 500 + [0] * 100
    tl = timeline(["m", "ˈ", "a", "a", ",", "s"], total_samples=700, sample_rate=1000, samples=samples)
    assert [x["v"] for x in tl] == ["PP", "aa", "sil", "SS"]  # stress marks skipped, same shapes merged
    assert tl[0]["t"] == 100 and abs(tl[-1]["t"] + tl[-1]["d"] - 600) <= 2  # over the voiced part only
    exact = timeline(["p", "a"], total_samples=300, sample_rate=1000, aligned=[100, 200])
    assert exact == [{"t": 0, "d": 100, "p": "p", "v": "PP"}, {"t": 100, "d": 200, "p": "a", "v": "aa"}]


def test_face_turns_carry_the_emotion_before_the_words_and_the_mouth_shapes(tmp_path: Path, monkeypatch) -> None:
    from localmesh.runtime.voice_text import emotion_of, strip_emotions

    assert emotion_of("[Happy] Che bello!") == "happy" and emotion_of("niente") is None
    assert strip_emotions("[happy] Che bello! [surprised] Davvero?") == "Che bello! Davvero?"
    piper = TimedPiper()
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=piper))
    # the mock model does not tag, so feed tagged tokens through the real sentence path
    import localmesh.routes_voice as rv

    orig = rv.SentenceStream

    class Tagged(orig):
        def feed(self, token: str) -> list[str]:
            if not getattr(self, "_tagged", False):
                self._tagged = True
                token = "[happy] " + token
            return super().feed(token)

    monkeypatch.setattr(rv, "SentenceStream", Tagged)
    events = _turn(client, text="Ciao", lang="it", session_id="f1", face="1")
    sentences = [e for e in events if e["type"] == "sentence"]
    assert sentences[0]["emotion"] == "happy" and all(e["emotion"] for e in sentences)
    first = sentences[0]
    assert first["timing_source"] == "estimated" and first["duration_ms"] == 700
    assert [v["v"] for v in first["visemes"]] == ["PP", "aa", "sil", "SS", "I"]
    plain = _turn(client, text="Ciao", lang="it", session_id="f2")
    assert all("visemes" not in e and "emotion" not in e for e in plain if e["type"] == "sentence")


def test_hands_free_utterance_uses_the_transcription_and_answer_started_at_the_pause(tmp_path: Path, monkeypatch) -> None:
    import localmesh.routes_voice as rv
    from localmesh import api as api_mod

    seen = {}
    piper = FakePiper()
    app = api_mod.create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=piper)
    client = TestClient(app)
    seen["ctx"] = app.state.ctx  # give the voice routes a speech server (mock mode has none)
    import httpx

    class FakeSpeech:
        calls = 0

        def status(self):
            return {"transcription": "fake-whisper", "speech": None}

        def transcribe(self, audio, filename, ctype, fields):
            FakeSpeech.calls += 1
            assert audio.startswith(b"RIFF")  # PCM wrapped in a WAV header
            return httpx.Response(200, json={"text": "Ciao, come stai?"})

    seen["ctx"].speech = FakeSpeech()
    monkeypatch.setattr(rv, "FILLER_AFTER_S", 99)

    def run(speak_again: bool) -> list[dict]:
        uid = client.post("/api/voice/live", json={"lang": "it", "session_id": "live1"}).json()["id"]
        pcm = b"\x10\x00" * 16000
        assert client.post(f"/api/voice/live/{uid}/audio", content=pcm).json()["bytes"] == len(pcm)
        client.post(f"/api/voice/live/{uid}/pause")
        if speak_again:  # went on talking after the pause: what was started there is dropped
            import time as _t

            _t.sleep(0.3)
            client.post(f"/api/voice/live/{uid}/audio", content=pcm)
        with client.stream("POST", f"/api/voice/live/{uid}/end") as r:
            events = [json.loads(line) for line in r.iter_lines() if line]
        assert client.post(f"/api/voice/live/{uid}/pause").status_code == 404  # an ended utterance is gone
        return events

    first = run(False)
    assert first[0]["type"] == "transcript" and first[0]["text"] == "Ciao, come stai?" and first[0]["early"] == "answer"
    assert first[-1]["type"] == "done" and any(e["type"] == "sentence" for e in first)
    second = run(True)
    assert second[0]["early"] is False and second[-1]["type"] == "done"  # transcribed again over all the audio
    import time as _t

    _t.sleep(0.5)  # a dropped early answer must not leave a turn behind
    saved = client.get("/api/sessions/live1").json()["messages"]
    assert len(saved) == 4  # two questions, two answers: no duplicate from the dropped early answer


def test_the_voice_guidance_is_in_the_conversations_language() -> None:
    from localmesh.routes_voice import _guidance

    it = _guidance("it", face=True)
    assert it.startswith("CONVERSAZIONE A VOCE") and "Rispondi solo in italiano" in it and "[happy]" in it
    assert "Answer in" not in it  # an English guidance pulled Italian answers into English
    en = _guidance("en", face=False)
    assert en.startswith("VOICE CONVERSATION") and "English" in en and "[happy]" not in en


def test_whisper_phantoms_count_as_silence() -> None:
    from localmesh.routes_voice import is_whisper_phantom

    for phantom in ["Sottotitoli e revisione a cura di QTSS", "Sottotitoli creati dalla comunità Amara.org",
                    "Grazie per la visione!", "Thank you for watching.", "Subtitles by the Amara.org community"]:
        assert is_whisper_phantom(phantom), phantom
    for real in ["Ciao, come ti chiami?", "Mi piacciono i sottotitoli dei film in lingua originale, tu li usi?",
                 "Grazie, sei gentile"]:
        assert not is_whisper_phantom(real), real


def test_reasoning_written_as_the_answer_is_never_spoken(tmp_path: Path, monkeypatch) -> None:
    """Qwen4 sometimes thinks aloud in English instead of answering: retried once, then a request to repeat."""
    from localmesh.runtime.voice_text import looks_like_reasoning

    leak = 'The user wrote "Sá komist það í." which appears to be Icelandic, not Italian. '
    assert looks_like_reasoning(leak, "it") and looks_like_reasoning("Okay, the user is asking about Ferrari.", "en")
    assert not looks_like_reasoning("La canzone si chiama I Will Always Love You, la conosci?", "it")
    assert not looks_like_reasoning("Let me tell you a story.", "en")
    assert not looks_like_reasoning("Ah, il Gran Premio. Io in DOWNFORCE guidavo di notte.", "it")

    import localmesh.routes_voice as rv

    orig = rv.SentenceStream
    leaks = {"left": 1}

    class Leaky(orig):
        def feed(self, token: str) -> list[str]:
            if not getattr(self, "_started", False):
                self._started = True
                if leaks["left"] > 0:
                    leaks["left"] -= 1
                    token = leak + token
            return super().feed(token)

    monkeypatch.setattr(rv, "SentenceStream", Leaky)
    piper = FakePiper()
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", piper=piper))
    events = _turn(client, text="Cosa non hai capito?", lang="it", session_id="r1")
    said = [e["text"] for e in events if e["type"] == "sentence"]
    assert said and not any("user" in s for s in said) and not any("user" in t for _v, t in piper.said)
    assert events[-1]["type"] == "done" and events[-1]["timing"]["reasoning_retry"] is True
    saved = client.get("/api/sessions/r1").json()["messages"]
    assert [m["role"] for m in saved] == ["user", "assistant"] and "user" not in saved[1]["content"]

    leaks["left"] = 99  # it does it again: she asks to hear it again instead
    events = _turn(client, text="Cosa non hai capito?", lang="it", session_id="r2")
    said = [e["text"] for e in events if e["type"] == "sentence"]
    assert said == [rv._ASK_AGAIN["it"]] and events[-1]["type"] == "done"
