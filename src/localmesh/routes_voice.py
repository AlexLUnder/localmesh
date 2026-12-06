"""Voice mode: a spoken turn of a chat (registered by register(app, ctx)).

POST /api/voice/turn takes the person's audio (or text) and streams the answer as NDJSON: the transcript, then
each sentence as text and audio as soon as the model has written it, so the voice starts while the answer is
still being generated. The turn is an ordinary chat turn: same session, memory, mesh and GPU queue.

With ``face=1`` (a client that shows a face) each sentence also carries ``emotion`` (the model tags its tone
before the sentence, so the face changes before the words, not after) and, with a Piper voice, ``visemes``:
mouth shapes with start and duration in ms, exact when the voice gives phoneme alignments, else estimated.
"""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import asyncio
import base64
import json
import queue
import random
import threading
import time
from typing import Any, Iterator, Optional

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from localmesh.api import StreamRunRequest, _log  # noqa: F401  (api is loaded: create_app calls register)
from localmesh.runtime.media import MediaError, parse_multipart
from localmesh.runtime.visemes import timeline
from localmesh.runtime.voice_text import EMOTIONS, SentenceStream, emotion_of, strip_emotions

#: a spoken answer is short; a written part asked on purpose (code, a table) still fits
VOICE_MAX_TOKENS = 1500
#: when the model has not started to answer after this long (a queue, a GPU turn), a short "let me think" is
#: said (only with a fast local voice)
FILLER_AFTER_S = 1.2
_LANG_NAMES = {"it": "Italian", "en": "English", "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese"}
_FILLERS = {"it": ["Mmh, fammi pensare.", "Vediamo un po'."], "en": ["Hmm, let me think.", "Let's see."]}
_GUIDANCE = (
    "VOICE CONVERSATION. Your answer will be read aloud by a speech synthesizer. Answer in {language}, the way a "
    "person talks: one to three short sentences, plain words, no lists, no markdown, no emoji, no web addresses. "
    "Write numbers and abbreviations the way they are spoken. Only if the request really needs something written "
    "(code, a table, a long text), say in one spoken sentence what it is and then give it in the usual written form."
)


_FACE_GUIDANCE = (
    " Begin the answer with one tag that tells the expression of your face: " + ", ".join(f"[{e}]" for e in EMOTIONS)
    + ". Put a new tag at the start of a sentence only where your tone changes. The tags are not read aloud."
)


def _wav_samples(wav: bytes) -> tuple[list[int], int]:
    """The int16 samples and rate of a mono WAV (for timings estimated over the voiced part)."""
    import array
    import io
    import wave

    with wave.open(io.BytesIO(wav)) as w:
        rate, frames = w.getframerate(), w.readframes(w.getnframes())
        width, channels = w.getsampwidth(), w.getnchannels()
    if width != 2:
        return [], rate
    samples = array.array("h", frames)
    return list(samples[::channels]), rate


def voice_status(ctx) -> dict[str, Any]:
    """What the voice mode can do on this node (part of GET /api/media)."""
    voices = ctx.piper_tts.voices() if ctx.piper_tts is not None else []
    speech = ctx.speech.status() if ctx.speech is not None else {}
    tts = "piper" if voices else ("speaches" if speech.get("speech") else None)
    return {"transcription": bool(speech.get("transcription")), "tts": tts, "voices": voices}


def register(app, ctx) -> None:
    filler_cache: dict[tuple[str, str], bytes] = {}

    def _speak(text: str, lang: str, *, face: bool = False) -> Optional[bytes]:
        """One sentence as WAV: the local Piper voice of the language, else the speech server, else nothing."""
        return (_speak_timed(text, lang, face=face) or {}).get("wav")

    def _speak_timed(text: str, lang: str, *, face: bool = False) -> Optional[dict]:
        """{"wav", "visemes"?, "duration_ms"?}: with `face`, the mouth shapes and their times (a Piper voice only)."""
        voice = ctx.piper_tts.voice_for(lang) if ctx.piper_tts is not None else None
        if voice:
            out = ctx.piper_tts.synthesize_timed(text, voice) if face else {"wav": ctx.piper_tts.synthesize(text, voice)}
            if face and out.get("phonemes"):
                samples, rate = _wav_samples(out["wav"])
                out["visemes"] = timeline(out["phonemes"], total_samples=len(samples), sample_rate=rate or 22050,
                                          samples=samples, aligned=out.get("aligned"))
                out["duration_ms"] = round(len(samples) / (rate or 22050) * 1000)
                out["timing_source"] = "exact" if out.get("aligned") else "estimated"
            return out
        if ctx.speech is not None:
            # `language` lets a speech server that is another LocalMesh node answer with its own Piper voice
            resp = ctx.speech.speech({"input": text, "response_format": "wav", "language": lang})
            if resp.status_code < 400:
                return {"wav": resp.content}
            raise MediaError(resp.status_code, f"speech server: HTTP {resp.status_code}")
        return None

    def _filler(lang: str) -> Optional[tuple[str, bytes]]:
        voice = ctx.piper_tts.voice_for(lang) if ctx.piper_tts is not None else None
        texts = _FILLERS.get(lang)
        if not voice or not texts:
            return None  # only a fast local voice: a slow one would delay the answer it announces
        text = random.choice(texts)
        if (voice, text) not in filler_cache:
            filler_cache[(voice, text)] = ctx.piper_tts.synthesize(text, voice)
        return text, filler_cache[(voice, text)]

    def _transcribe(audio: tuple[str, str, str, bytes], lang: str) -> str:
        if ctx.speech is None:
            raise MediaError(404, "No speech server is configured on this node (serve --speech-url URL).")
        fields = {"response_format": "json"}
        if lang in _LANG_NAMES:
            fields["language"] = lang
        resp = ctx.speech.transcribe(audio[3], audio[1], audio[2], fields)
        if resp.status_code >= 400:
            raise MediaError(resp.status_code, f"transcription: HTTP {resp.status_code}")
        return str(resp.json().get("text") or "").strip()

    def _turn(text: str, audio: Optional[tuple[str, str, str, bytes]], lang: str, session_id: Optional[str],
              face: bool = False) -> Iterator[str]:
        def line(**event: Any) -> str:
            return json.dumps(event, ensure_ascii=False) + "\n"

        t0 = time.perf_counter()
        ms = lambda: round((time.perf_counter() - t0) * 1000)  # noqa: E731
        timing: dict[str, Any] = {}
        try:
            if audio is not None:
                text = _transcribe(audio, lang)
                timing["transcription_ms"] = ms()
        except Exception as exc:
            _log.warning("voice turn: transcription failed: %s", exc)
            yield line(type="error", detail=f"Transcription failed: {exc}")
            return
        if not text:
            yield line(type="error", code="no_speech", detail="No speech was heard.")
            return
        yield line(type="transcript", text=text, ms=timing.get("transcription_ms", 0))

        req = StreamRunRequest(prompt=text, session_id=session_id, roles=["writer"], think_mode="fast",
                               max_tokens=VOICE_MAX_TOKENS)
        guidance = _GUIDANCE.format(language=_LANG_NAMES.get(lang, "the language of the request"))
        if face:
            guidance += _FACE_GUIDANCE
        events, cancel = ctx._run_stream(req, guidance=guidance, answer_filter=strip_emotions if face else None)
        pumped: queue.Queue[Optional[str]] = queue.Queue()

        def pump() -> None:  # the run goes on to its end (and cleans up) even if the listener leaves
            try:
                for chunk in events:
                    pumped.put(chunk)
            finally:
                pumped.put(None)

        threading.Thread(target=pump, name="voice-turn", daemon=True).start()
        sentences = SentenceStream()
        index = 0
        got_tokens = False
        tts_failed = False
        finished = False
        filler_at: Optional[float] = time.perf_counter() + FILLER_AFTER_S
        emotion = "neutral"

        def spoken(piece: str, raw: str = "") -> str:
            nonlocal index, tts_failed, emotion
            audio_b64 = None
            extra: dict[str, Any] = {}
            if face:
                emotion = emotion_of(raw) or emotion  # the expression holds until the model changes it
                extra["emotion"] = emotion
            if not tts_failed:
                try:
                    said = _speak_timed(piece, lang, face=face) or {}
                    audio_b64 = base64.b64encode(said["wav"]).decode() if said.get("wav") else None
                    for k in ("visemes", "duration_ms", "timing_source"):
                        if k in said:
                            extra[k] = said[k]
                except Exception as exc:  # the text still reaches the person; say once that the voice failed
                    tts_failed = True
                    _log.warning("voice turn: speech failed: %s", exc)
            if index == 0:
                timing["first_sentence_ms"] = ms()
            index += 1
            return line(type="sentence", index=index - 1, text=piece, audio=audio_b64, mime="audio/wav", **extra)

        try:
            while True:
                try:
                    wait = None if filler_at is None else max(0.01, filler_at - time.perf_counter())
                    chunk = pumped.get(timeout=wait)
                except queue.Empty:
                    filler_at = None
                    try:
                        found = _filler(lang)
                    except Exception:
                        found = None
                    if found:
                        yield line(type="filler", text=found[0], audio=base64.b64encode(found[1]).decode(), mime="audio/wav")
                    continue
                if chunk is None:
                    break
                head, _, data_line = chunk.partition("\n")
                event = head.removeprefix("event: ").strip()
                try:
                    data = json.loads(data_line.removeprefix("data: ").strip() or "{}")
                except ValueError:
                    continue
                if event == "token":
                    if not got_tokens:
                        timing["first_token_ms"] = ms()
                    got_tokens = True
                    filler_at = None  # the answer is being written: its first sentence is about to be spoken
                    pieces = sentences.feed(str(data.get("text") or ""))
                    for piece, raw in zip(pieces, sentences.raw):
                        yield spoken(piece, raw)
                elif event == "step_start":
                    yield line(type="status", model=data.get("model_id"))
                elif event == "done":
                    final = str(data.get("final_answer") or "")
                    tail = sentences
                    rest = tail.flush()
                    raws = list(tail.raw)
                    if not got_tokens:  # a step that did not stream: speak the whole answer now
                        tail = SentenceStream()
                        rest, raws = tail.feed(final), list(tail.raw)
                        rest_end = tail.flush()
                        rest, raws = rest + rest_end, raws + list(tail.raw)
                    for piece, raw in zip(rest, raws):
                        yield spoken(piece, raw)
                    timing["total_ms"] = ms()
                    finished = True
                    yield line(type="done", reply=final, compaction=data.get("compaction"), timing=timing,
                               voice_failed=tts_failed)
                elif event in {"error", "cancelled"}:
                    finished = True
                    yield line(type=event, detail=data.get("message") or "")
        finally:
            if not finished:
                cancel.set()  # the listener left or interrupted: stop generating

    @app.post("/api/voice/turn")
    async def voice_turn(request: Request) -> StreamingResponse:
        ctype = request.headers.get("content-type", "")
        body = await request.body()
        if len(body) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio larger than 25 MB.")
        audio = None
        if ctype.startswith("application/json"):
            try:
                fields = {k: str(v) for k, v in (json.loads(body or b"{}") or {}).items() if v is not None}
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid JSON.") from None
        else:
            try:
                fields, files = await asyncio.to_thread(parse_multipart, body, ctype)
            except MediaError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            audio = next((f for f in files if f[0] == "file"), None)
        text = (fields.get("text") or "").strip()
        if audio is None and not text:
            raise HTTPException(status_code=400, detail="Send the audio as 'file' or the words as 'text'.")
        lang = (fields.get("lang") or "en").lower()[:2]
        face = (fields.get("face") or "").lower() in {"1", "true", "yes"}  # a client with a face: expressions + mouth
        return StreamingResponse(
            _turn(text, audio, lang, (fields.get("session_id") or "").strip() or None, face),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )
