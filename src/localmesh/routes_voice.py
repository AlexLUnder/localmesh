"""Voice mode: a spoken turn of a chat (registered by register(app, ctx)).

POST /api/voice/turn takes the person's audio (or text) and streams the answer as NDJSON: the transcript, then
each sentence as text and audio as soon as the model has written it, so the voice starts while the answer is
still being generated. The turn is an ordinary chat turn: same session, memory, mesh and GPU queue.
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
from localmesh.runtime.voice_text import SentenceStream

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


def voice_status(ctx) -> dict[str, Any]:
    """What the voice mode can do on this node (part of GET /api/media)."""
    voices = ctx.piper_tts.voices() if ctx.piper_tts is not None else []
    speech = ctx.speech.status() if ctx.speech is not None else {}
    tts = "piper" if voices else ("speaches" if speech.get("speech") else None)
    return {"transcription": bool(speech.get("transcription")), "tts": tts, "voices": voices}


def register(app, ctx) -> None:
    filler_cache: dict[tuple[str, str], bytes] = {}

    def _speak(text: str, lang: str) -> Optional[bytes]:
        """One sentence as WAV: the local Piper voice of the language, else the speech server, else nothing."""
        voice = ctx.piper_tts.voice_for(lang) if ctx.piper_tts is not None else None
        if voice:
            return ctx.piper_tts.synthesize(text, voice)
        if ctx.speech is not None:
            # `language` lets a speech server that is another LocalMesh node answer with its own Piper voice
            resp = ctx.speech.speech({"input": text, "response_format": "wav", "language": lang})
            if resp.status_code < 400:
                return resp.content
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

    def _turn(text: str, audio: Optional[tuple[str, str, str, bytes]], lang: str, session_id: Optional[str]) -> Iterator[str]:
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
        events, cancel = ctx._run_stream(req, guidance=guidance)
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

        def spoken(piece: str) -> str:
            nonlocal index, tts_failed
            audio_b64 = None
            if not tts_failed:
                try:
                    wav = _speak(piece, lang)
                    audio_b64 = base64.b64encode(wav).decode() if wav else None
                except Exception as exc:  # the text still reaches the person; say once that the voice failed
                    tts_failed = True
                    _log.warning("voice turn: speech failed: %s", exc)
            if index == 0:
                timing["first_sentence_ms"] = ms()
            index += 1
            return line(type="sentence", index=index - 1, text=piece, audio=audio_b64, mime="audio/wav")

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
                    for piece in sentences.feed(str(data.get("text") or "")):
                        yield spoken(piece)
                elif event == "step_start":
                    yield line(type="status", model=data.get("model_id"))
                elif event == "done":
                    final = str(data.get("final_answer") or "")
                    rest = sentences.flush()
                    if not got_tokens:  # a step that did not stream: speak the whole answer now
                        tail = SentenceStream()
                        rest = tail.feed(final) + tail.flush()
                    for piece in rest:
                        yield spoken(piece)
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
        return StreamingResponse(
            _turn(text, audio, lang, (fields.get("session_id") or "").strip() or None),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )
