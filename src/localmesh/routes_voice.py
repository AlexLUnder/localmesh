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
import re
import threading
import time
import uuid
from collections import deque
from typing import Any, Iterator, Optional

from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from localmesh.api import StreamRunRequest, _log  # noqa: F401  (api is loaded: create_app calls register)
from localmesh.runtime.media import MediaError, parse_multipart
from localmesh.runtime.visemes import timeline
from localmesh.runtime.voice_text import EMOTIONS, SentenceStream, emotion_of, looks_like_reasoning, strip_emotions

#: a spoken answer is short; a written part asked on purpose (code, a table) still fits
VOICE_MAX_TOKENS = 1500
#: when the model has not started to answer after this long (a queue, a GPU turn), a short "let me think" is
#: said (only with a fast local voice)
FILLER_AFTER_S = 1.2
_LANG_NAMES = {"it": "Italian", "en": "English", "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese"}
#: added to the guidance after the model wrote its reasoning instead of an answer (see looks_like_reasoning)
_NO_REASONING = {
    "it": " Rispondi subito con le parole da dire alla persona, in italiano: niente ragionamenti, niente commenti "
          "su quello che ha scritto l'utente o sulle regole.",
    "en": " Answer at once with the words to say to the person: no reasoning, no comments about what the user wrote "
          "or about the rules.",
}
_ASK_AGAIN = {"it": "Scusa, mi sono persa un attimo. Me lo ripeti?", "en": "Sorry, I lost my thread. Could you say that again?"}
_FILLERS = {"it": ["Mmh, fammi pensare.", "Vediamo un po'."], "en": ["Hmm, let me think.", "Let's see."]}
_GUIDANCE = (
    "VOICE CONVERSATION. Your answer will be read aloud by a speech synthesizer. Answer in {language}, the way a "
    "person talks: one to three short sentences, plain words, no lists, no markdown, no emoji, no web addresses. "
    "Write numbers and abbreviations the way they are spoken. Only if the request really needs something written "
    "(code, a table, a long text), say in one spoken sentence what it is and then give it in the usual written form. "
    "What you are told comes from speech recognition, which sometimes mishears: if a sentence makes no sense or "
    "sounds cut off, do not guess, ask naturally to hear it again."
)


_FACE_GUIDANCE = (
    " Begin the answer with one tag that tells the expression of your face: " + ", ".join(f"[{e}]" for e in EMOTIONS)
    + ". Put a new tag at the start of a sentence only where your tone changes. The tags are not read aloud."
)


#: the guidance in the conversation's own language: written in English it pulled Qwen4 into English halfway
#: through Italian answers ("Sì, indeed it's a beautiful day."), most of all with the face tags added
_GUIDANCE_IT = (
    "CONVERSAZIONE A VOCE. La tua risposta sarà letta ad alta voce da una sintesi vocale. Rispondi solo in "
    "italiano, come parla una persona: da una a tre frasi brevi, parole semplici, niente elenchi, niente "
    "markdown, niente emoji, niente indirizzi web. Scrivi numeri e sigle come si pronunciano. Solo se la "
    "richiesta ha davvero bisogno di qualcosa di scritto (codice, una tabella, un testo lungo), di' in una frase "
    "che cosa è e poi scrivilo nella forma solita. Quello che ti dicono arriva da un riconoscimento vocale che a "
    "volte sbaglia: se una frase non ha senso o sembra tagliata, non indovinare, chiedi con naturalezza di ripeterla."
)
_FACE_GUIDANCE_IT = (
    " Comincia la risposta con un'etichetta per l'espressione del tuo viso, scritta così, in inglese: "
    + ", ".join(f"[{e}]" for e in EMOTIONS)
    + ". Scegli quella che corrisponde al tono: [happy] per una bella notizia, [sad] per una brutta, "
    "[surprised] per una sorpresa, [thinking] quando ragioni. Metti un'altra etichetta all'inizio di una frase "
    "solo dove il tono cambia. Le etichette non vengono lette."
)


def _guidance(lang: str, face: bool, persona: str = "") -> str:
    """The voice rules (and the face tags), after the character's persona when there is one."""
    head = f"{persona.strip()}\n\n" if persona.strip() else ""
    return head + _guidance_rules(lang, face)


def _guidance_rules(lang: str, face: bool) -> str:
    if lang == "it":
        return _GUIDANCE_IT + (_FACE_GUIDANCE_IT if face else "")
    text = _GUIDANCE.format(language=_LANG_NAMES.get(lang, "the language of the request"))
    if face:
        text += _FACE_GUIDANCE + (" Pick the tag that matches the tone: [happy] for good news, [sad] for bad "
                                  "news, [surprised] for a surprise, [thinking] while you reason.")
    return text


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


#: hands-free listening: an utterance that gets no audio for this long is dropped
LIVE_IDLE_S = 60.0
LIVE_MAX_BYTES = 16000 * 2 * 120  # two minutes of 16 kHz 16-bit mono
LIVE_RATE = 16000
#: at the end of an utterance, how long the server waits for chunks the page says it sent but that have not
#: arrived yet (a retry still on its way); after this they count as lost, and the page and the log say so
LIVE_END_WAIT_S = 2.0
#: how many recent turns /api/voice/stats keeps (numbers only: never audio or words)
VOICE_STATS_KEEP = 100
#: a turn whose page never reports how it sounded is logged anyway after this long
VOICE_REPORT_WAIT_S = 30.0

#: what a turn's record may hold: timings, counts and flags. Nothing the person said or heard.
_STAT_INTS = ("audio_ms", "transcript_ms", "first_token_ms", "first_sentence_ms", "total_ms", "chunks",
              "chunks_duplicate", "chunks_out_of_order", "chunks_lost", "chunks_retried", "upload_ms", "heard_ms",
              "first_audible_ms")
_STAT_FLAGS = ("barge_in", "false_barge_in")
_STAT_WORDS = {"mode": {"hands-free", "push"}, "outcome": {"answered", "no_speech", "error", "cancelled", "too_short",
                                                             "left"},
               "early": {"answer", "transcript", "none"}}
#: what the page may add to a turn after it played (it measures from the end of speech, the server cannot)
_CLIENT_FIELDS = ("upload_ms", "heard_ms", "first_audible_ms", "chunks_retried", "chunks_lost", "barge_in",
                  "false_barge_in", "outcome")


def _percentile(values: list[int], q: float) -> Optional[int]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


class VoiceStats:
    """Per-turn voice measurements (#157): latency to the first useful sentence, barge-ins, lost audio.

    Only numbers, flags and fixed words go in: a value that is not in the whitelist above is dropped, so no
    transcript, answer or audio can end up here or in the log line written once per turn."""

    def __init__(self, keep: int = VOICE_STATS_KEEP, report_wait_s: float = VOICE_REPORT_WAIT_S) -> None:
        self.turns: deque[dict[str, Any]] = deque(maxlen=keep)
        self.lock = threading.Lock()
        self.report_wait_s = report_wait_s

    @staticmethod
    def clean(fields: dict[str, Any], allowed: Optional[tuple[str, ...]] = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in fields.items():
            if allowed is not None and key not in allowed:
                continue
            if key in _STAT_INTS and isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = max(0, min(int(value), 3_600_000))
            elif key in _STAT_FLAGS and isinstance(value, bool):
                out[key] = value
            elif key in _STAT_WORDS and value in _STAT_WORDS[key]:
                out[key] = value
        return out

    def find(self, tid: str) -> Optional[dict[str, Any]]:
        return next((r for r in self.turns if r["id"] == tid), None)

    def record(self, tid: str, fields: dict[str, Any], *, wait_report: bool = True) -> dict[str, Any]:
        """A finished turn as the server saw it; logged when the page reports (or after a while without it)."""
        rec = {"id": tid, "at": round(time.time(), 3), **self.clean(fields), "reported": False, "logged": False}
        with self.lock:
            self.turns.append(rec)
        if wait_report and self.report_wait_s > 0:
            timer = threading.Timer(self.report_wait_s, self.log, args=(tid,))
            timer.daemon = True
            timer.start()
        elif not wait_report:
            self.log(tid)
        return rec

    def report(self, tid: str, fields: dict[str, Any]) -> Optional[dict[str, Any]]:
        """What the page measured (from the end of speech to the first audible sentence, barge-ins, retries)."""
        extra = self.clean(fields, _CLIENT_FIELDS)
        with self.lock:
            rec = self.find(tid)
            if rec is None:
                return None
            if "chunks_lost" in extra:  # the page and the server may each have seen part of it: keep the larger
                extra["chunks_lost"] = max(extra["chunks_lost"], rec.get("chunks_lost", 0))
            rec.update(extra)
            rec["reported"] = True
        self.log(tid)
        return rec

    def log(self, tid: str) -> None:
        """One line per turn, written once."""
        with self.lock:
            rec = self.find(tid)
            if rec is None or rec["logged"]:
                return
            rec["logged"] = True
            parts = [f"{k}={rec[k]}" for k in ("mode", "outcome", "early", "first_audible_ms", "heard_ms", "upload_ms",
                                                "transcript_ms", "first_token_ms", "first_sentence_ms", "total_ms",
                                                "audio_ms", "chunks", "chunks_retried", "chunks_lost",
                                                "chunks_duplicate", "chunks_out_of_order", "barge_in",
                                                "false_barge_in") if k in rec]
            lost = rec.get("chunks_lost", 0)
        line = "voice turn %s: %s" % (tid, " ".join(parts))
        if lost:
            _log.warning(line)
        else:
            _log.info(line)

    def snapshot(self, limit: int = 30) -> dict[str, Any]:
        with self.lock:
            turns = [{k: v for k, v in r.items() if k != "logged"} for r in self.turns]
        answered = [r for r in turns if r.get("outcome") == "answered"]
        # what the page heard when it reported it (the real measure), else when the server sent the first sentence;
        # never the two mixed in one median
        by_page = any("first_audible_ms" in r for r in answered)
        key = "first_audible_ms" if by_page else "first_sentence_ms"
        useful_ms = [r[key] for r in answered if isinstance(r.get(key), int)]
        return {
            "turns": turns[-limit:][::-1],
            "summary": {
                "turns": len(turns),
                "answered": len(answered),
                "first_useful_sentence_ms": {"median": _percentile(useful_ms, 0.5), "p95": _percentile(useful_ms, 0.95),
                                             "samples": len(useful_ms),
                                             "measured_by": "page" if by_page else "server"},
                "barge_ins": sum(1 for r in turns if r.get("barge_in")),
                "false_barge_ins": sum(1 for r in turns if r.get("false_barge_in")),
                "chunks": sum(r.get("chunks", 0) for r in turns),
                "chunks_retried": sum(r.get("chunks_retried", 0) for r in turns),
                "chunks_lost": sum(r.get("chunks_lost", 0) for r in turns),
                "turns_with_lost_audio": sum(1 for r in turns if r.get("chunks_lost")),
            },
        }


#: what Whisper "hears" in silence or noise: credits of the subtitled videos it was trained on. Such a transcript
#: means nobody spoke (answering it gave replies to "Sottotitoli e revisione a cura di QTSS").
_PHANTOM_RE = re.compile(
    r"(sottotitoli|sottotitolato|sottotitolazione|revisione)\b.{0,40}\b(a cura|creati|realizzati|di qtss|amara)"
    r"|amara\.org|\bqtss\b|grazie per la visione|iscriviti al canale|"
    r"thanks? (you )?for watching|subtitles? by|transcribed by|please subscribe",
    re.I,
)


def is_whisper_phantom(text: str) -> bool:
    t = text.strip().strip(".!… ")
    return bool(t) and len(t) < 120 and bool(_PHANTOM_RE.search(t))


def pcm_to_wav(pcm: bytes, rate: int = LIVE_RATE) -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _project_field(value: Any) -> Optional[str]:
    """The `project_id` of a voice request (#152): the project a new chat is born in, or None."""
    return (value.strip()[:64] or None) if isinstance(value, str) else None


class _Utterance:
    """Audio of one hands-free utterance as it arrives, with a transcription started at the first pause."""

    def __init__(self, lang: str, session_id: Optional[str], face: bool, character: Optional[str] = None,
                 project_id: Optional[str] = None) -> None:
        self.lang, self.session_id, self.face, self.character = lang, session_id, face, character
        self.project_id = project_id  # the project a chat this utterance creates is born in (#152)
        #: the audio in order: the chunks 0..next_seq-1 without a gap. A chunk that comes early (out of order) waits
        #: in `ahead` until the ones before it arrive; a chunk seen before (a retry) is ignored (#157).
        self.pcm = bytearray()
        self.next_seq = 0
        self.ahead: dict[int, bytes] = {}
        self.duplicates = 0
        self.out_of_order = 0
        self.arrived = threading.Condition()
        self.touched = time.monotonic()
        self.lock = threading.Lock()
        #: when the answer started at the pause got its first token (time.perf_counter), for the turn's timings
        self.marks: dict[str, float] = {}
        self.spec_len = -1  # audio length the running/finished early transcription covers
        self.spec_done = threading.Event()
        self.spec_text: Optional[str] = None
        self.spec_error: Optional[str] = None
        #: the answer started at the pause, held until the pause is confirmed as the end (or dropped)
        self.answer: Optional[queue.Queue] = None
        self.answer_len = -1
        self.answer_abort: Optional[threading.Event] = None
        self.answer_finished: Optional[threading.Event] = None
        #: called when an early answer that already reached its end is dropped (it was saved: take it back)
        self.on_dropped_finished = None

    def add_chunk(self, seq: Optional[int], chunk: bytes) -> bool:
        """Put a chunk in its place. True when it is new audio; False for a chunk already received (a retry whose
        first try did arrive). Call with `lock` held."""
        chunk = chunk[: len(chunk) - (len(chunk) % 2)]
        if seq is None:  # an older page without sequence numbers: in the order the chunks come
            seq = self.next_seq + len(self.ahead)
        if seq < self.next_seq or seq in self.ahead:
            self.duplicates += 1
            return False
        if seq > self.next_seq:
            self.out_of_order += 1
            self.ahead[seq] = chunk
            return True
        self.pcm += chunk
        self.next_seq += 1
        while self.next_seq in self.ahead:  # the gap is filled: what waited behind it follows
            self.pcm += self.ahead.pop(self.next_seq)
            self.next_seq += 1
        return True

    def missing(self, expected: int) -> list[int]:
        """The sequence numbers below `expected` that have not arrived. Call with `lock` held."""
        return [n for n in range(self.next_seq, expected) if n not in self.ahead]

    def close_gaps(self) -> None:
        """At the end: what arrived after a lost chunk is kept, in order (the hole is reported, not hidden)."""
        for n in sorted(self.ahead):
            self.pcm += self.ahead.pop(n)
            self.next_seq = n + 1

    def drop_answer(self) -> None:
        if self.answer_abort is not None:
            self.answer_abort.set()
            if self.answer_finished is not None and self.answer_finished.is_set() and self.on_dropped_finished:
                self.on_dropped_finished()
        self.answer, self.answer_len, self.answer_abort, self.answer_finished = None, -1, None, None
        self.marks.clear()  # its first token does not time the answer that replaces it


def _stt_prompt(lang: str, name: str) -> str:
    """A hint for Whisper with the character's name. A whole sentence: a bare name made it drop the words before it
    ("Allora Claudia, come stai?" came back as "Claudia, come stai?")."""
    if not name:
        return ""
    return f"Conversazione con {name}." if lang == "it" else f"A conversation with {name}."


def transcribe(ctx, audio: tuple[str, str, str, bytes], lang: Optional[str], prompt: str = "") -> str:
    """Speech to text: the local Whisper when installed (localmesh voice install whisper), else the speech server."""
    if ctx.whisper is not None and ctx.whisper.installed():
        try:
            return ctx.whisper.transcribe(audio[3], language=lang, prompt=prompt)
        except Exception as exc:  # noqa: BLE001  (the speech server, if any, still works)
            if ctx.speech is None:
                raise MediaError(503, f"transcription: {exc}") from exc
            _log.warning("local Whisper failed, using the speech server: %s", exc)
    if ctx.speech is None:
        raise MediaError(404, "No speech server is configured on this node (serve --speech-url URL).")
    fields = {"response_format": "json"}
    if lang:
        fields["language"] = lang
    if prompt:
        fields["prompt"] = prompt
    resp = ctx.speech.transcribe(audio[3], audio[1], audio[2], fields)
    if resp.status_code >= 400:
        raise MediaError(resp.status_code, f"transcription: HTTP {resp.status_code}")
    return str(resp.json().get("text") or "").strip()


def local_transcription(ctx) -> bool:
    return ctx.whisper is not None and ctx.whisper.installed()


def voice_status(ctx) -> dict[str, Any]:
    """What the voice mode can do on this node (part of GET /api/media)."""
    voices = ctx.piper_tts.voices() if ctx.piper_tts is not None else []
    speech = ctx.speech.status() if ctx.speech is not None else {}
    tts = "piper" if voices else ("speaches" if speech.get("speech") else None)
    stt = "whisper" if local_transcription(ctx) else ("speaches" if speech.get("transcription") else None)
    return {"transcription": bool(stt), "stt": stt, "tts": tts, "voices": voices}


def register(app, ctx) -> None:
    filler_cache: dict[tuple[str, str], bytes] = {}

    def _speak(text: str, lang: str, *, face: bool = False) -> Optional[bytes]:
        """One sentence as WAV: the local Piper voice of the language, else the speech server, else nothing."""
        return (_speak_timed(text, lang, face=face) or {}).get("wav")

    def _speak_timed(text: str, lang: str, *, face: bool = False, voice: Optional[str] = None) -> Optional[dict]:
        """{"wav", "visemes"?, "duration_ms"?}: with `face`, the mouth shapes and their times (a Piper voice only).
        `voice`: a character's own Piper voice, when installed."""
        if voice and (ctx.piper_tts is None or voice not in ctx.piper_tts.voices()):
            voice = None
        voice = voice or (ctx.piper_tts.voice_for(lang) if ctx.piper_tts is not None else None)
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

    def _transcribe(audio: tuple[str, str, str, bytes], lang: str, character: Optional[str] = None) -> str:
        char = ctx.characters.get(character) if character else None
        text = transcribe(ctx, audio, lang if lang in _LANG_NAMES else None, prompt=_stt_prompt(lang, char.name if char else ""))
        return "" if is_whisper_phantom(text) else text

    def _turn(text: str, audio: Optional[tuple[str, str, str, bytes]], lang: str, session_id: Optional[str],
              face: bool = False, abort: Optional[threading.Event] = None, character: Optional[str] = None,
              project_id: Optional[str] = None, marks: Optional[dict[str, float]] = None,
              provisional: bool = False) -> Iterator[str]:
        """`marks`: filled with time.perf_counter() of the first token, for the turn's measurements (#157).
        `provisional`: the early answer started at a pause, which the person may talk over: nothing of it is kept in
        the chat unless it completes (it is not kept with an interrupted mark when it is dropped)."""
        def line(**event: Any) -> str:
            return json.dumps(event, ensure_ascii=False) + "\n"

        t0 = time.perf_counter()
        ms = lambda: round((time.perf_counter() - t0) * 1000)  # noqa: E731
        timing: dict[str, Any] = {}
        try:
            if audio is not None:
                text = _transcribe(audio, lang, character)
                timing["transcription_ms"] = ms()
        except Exception as exc:
            _log.warning("voice turn: transcription failed: %s", exc)
            yield line(type="error", detail=f"Transcription failed: {exc}")
            return
        if not text:
            yield line(type="error", code="no_speech", detail="No speech was heard.")
            return
        yield line(type="transcript", text=text, ms=timing.get("transcription_ms", 0))

        # project_id (#152): a voice turn started from a project home creates its chat in the project (same rule as a
        # typed turn: only for a new chat, only a live project), with the project's instructions
        req = StreamRunRequest(prompt=text, session_id=session_id, roles=["writer"], think_mode="fast",
                               max_tokens=VOICE_MAX_TOKENS, project_id=project_id)
        char = ctx.characters.get(character) if character else None
        guidance = _guidance(lang, face, char.persona(lang) if char else "")
        char_voice = char.voice(lang) if char else None
        def start(extra: str = "") -> tuple[threading.Event, "queue.Queue[Optional[str]]"]:
            events, cancel = ctx._run_stream(req, guidance=guidance + extra,
                                             answer_filter=strip_emotions if face else None, provisional=provisional)
            pumped: queue.Queue[Optional[str]] = queue.Queue()

            def pump() -> None:  # the run goes on to its end (and cleans up) even if the listener leaves
                try:
                    for chunk in events:
                        pumped.put(chunk)
                finally:
                    pumped.put(None)

            threading.Thread(target=pump, name="voice-turn", daemon=True).start()
            return cancel, pumped

        try:
            cancel, pumped = start()
        except HTTPException as exc:  # e.g. pinned to a mesh node that cannot be used: said, not a silent end
            yield line(type="error", detail=str(exc.detail))
            return
        retried = False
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
                    said = _speak_timed(piece, lang, face=face, voice=char_voice) or {}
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
                if abort is not None and abort.is_set():
                    return  # a speculative answer the person talked over: `finally` stops the run
                try:
                    wait = None if filler_at is None else max(0.01, filler_at - time.perf_counter())
                    if abort is not None:
                        wait = 0.1 if wait is None else min(wait, 0.1)
                    chunk = pumped.get(timeout=wait)
                except queue.Empty:
                    if filler_at is None or time.perf_counter() < filler_at:
                        continue  # only the abort check woke us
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
                        if marks is not None:
                            marks.setdefault("first_token", time.perf_counter())
                    got_tokens = True
                    filler_at = None  # the answer is being written: its first sentence is about to be spoken
                    pieces = sentences.feed(str(data.get("text") or ""))
                    if index == 0 and pieces and looks_like_reasoning(pieces[0], lang):
                        # the model thinks aloud instead of answering: nothing of it is said (or saved, the run
                        # is cancelled); once more with a reminder, then a request to say it again
                        cancel.set()
                        _log.warning("voice turn: the model wrote its reasoning as the answer (%s...)", pieces[0][:80])
                        if retried:
                            ask = _ASK_AGAIN.get(lang, _ASK_AGAIN["en"])
                            yield spoken(ask, ask)
                            finished = True
                            yield line(type="done", reply=ask, compaction=None, timing=timing, voice_failed=tts_failed)
                            return
                        retried = True
                        timing["reasoning_retry"] = True
                        try:
                            cancel, pumped = start(_NO_REASONING.get(lang, _NO_REASONING["en"]))
                        except HTTPException as exc:
                            yield line(type="error", detail=str(exc.detail))
                            return
                        sentences, got_tokens = SentenceStream(), False
                        continue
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
                               voice_failed=tts_failed, saved=data.get("saved"), project_id=data.get("project_id"),
                               message_id=data.get("message_id"), context=data.get("context"),
                               has_context=data.get("has_context"))
                elif event in {"error", "cancelled"}:
                    finished = True
                    yield line(type=event, detail=data.get("message") or "")
        finally:
            if not finished:
                cancel.set()  # the listener left or interrupted: stop generating

    live: dict[str, _Utterance] = {}
    live_lock = threading.Lock()
    stats = VoiceStats()
    app.state.voice_stats = stats

    def _measured(rows: Iterator[str], tid: str, t0: float, marks: dict[str, float],
                  fields: dict[str, Any]) -> Iterator[str]:
        """Pass a turn's rows through, timing them from `t0` (the end of the utterance reaching the server) and
        recording the turn once it ends. The `done` row carries the numbers, for the page's ?debug=voice view."""
        since = lambda at: round((at - t0) * 1000)  # noqa: E731
        rec: dict[str, Any] = fields  # the stream fills in the chunk counts as it starts
        recorded = False
        try:
            for row in rows:
                kind = row[10:40].split('"', 1)[0] if row.startswith('{"type": "') else ""
                if kind == "transcript" and "transcript_ms" not in rec:
                    rec["transcript_ms"] = since(time.perf_counter())
                elif kind == "sentence" and "first_sentence_ms" not in rec:
                    rec["first_sentence_ms"] = since(time.perf_counter())
                elif kind in {"done", "error", "cancelled"}:
                    now = time.perf_counter()
                    rec["total_ms"] = since(now)
                    if "first_token" in marks:
                        rec["first_token_ms"] = max(0, since(marks["first_token"]))
                    if kind == "done":
                        rec["outcome"] = "answered"
                    else:
                        rec["outcome"] = "no_speech" if '"code": "no_speech"' in row else kind if kind == "cancelled" \
                            else "error"
                    event = json.loads(row)
                    event["measure"] = {"turn": tid, **VoiceStats.clean(rec)}
                    row = json.dumps(event, ensure_ascii=False) + "\n"
                    stats.record(tid, rec)  # before the page sees the end, so its report finds the turn
                    recorded = True
                yield row
        finally:
            if not recorded:  # the page went away (or talked over the answer) before the end
                rec.setdefault("total_ms", since(time.perf_counter()))
                if "first_token" in marks:
                    rec.setdefault("first_token_ms", max(0, since(marks["first_token"])))
                stats.record(tid, {**rec, "outcome": "left"})

    @app.get("/api/voice/stats")
    def voice_stats_get(request: Request, limit: int = 30) -> dict:
        """Recent voice turns, measured (#157): timings, barge-ins, lost or retried audio. Numbers only, never
        what was said; for the owner (this machine or a token)."""
        ctx._require_admin(request)
        return stats.snapshot(max(1, min(limit, VOICE_STATS_KEEP)))

    @app.post("/api/voice/stats")
    def voice_stats_report(body: dict) -> dict:
        """The page adds what only it can measure: end of speech to the first audible sentence, barge-ins, retries.
        A barge-in that never became a turn (too short to send) is recorded here too, by its utterance id."""
        tid = str(body.get("turn") or "")[:32]
        if not tid:
            raise HTTPException(status_code=400, detail="Missing 'turn'.")
        if stats.report(tid, body) is None:
            with live_lock:
                utt = live.pop(tid, None)
            if utt is None:
                raise HTTPException(status_code=404, detail="Unknown turn.")
            # an utterance dropped by the page (too short after a barge-in): it only counts
            stats.record(tid, {"mode": "hands-free", "outcome": "too_short", **VoiceStats.clean(body, _CLIENT_FIELDS)},
                         wait_report=False)
        return {"ok": True}

    def _live_get(uid: str) -> _Utterance:
        now = time.monotonic()
        with live_lock:
            for k in [k for k, u in live.items() if now - u.touched > LIVE_IDLE_S]:
                live.pop(k, None)
            utt = live.get(uid)
        if utt is None:
            raise HTTPException(status_code=404, detail="Unknown or expired utterance.")
        utt.touched = now
        return utt

    def _early_transcription(utt: _Utterance) -> None:
        """At a pause, transcribe what was said so far: if the pause turns out to be the end, the text is ready."""
        with utt.lock:
            if utt.spec_len == len(utt.pcm) or not utt.pcm:
                return
            utt.spec_len = len(utt.pcm)
            utt.spec_done.clear()
            utt.spec_text, utt.spec_error = None, None
            audio = ("file", "voice.wav", "audio/wav", pcm_to_wav(bytes(utt.pcm)))
            length = utt.spec_len

        def run() -> None:
            try:
                text = _transcribe(audio, utt.lang, utt.character)
                err = None
            except Exception as exc:
                text, err = None, str(exc)
            with utt.lock:
                if utt.spec_len != length:
                    return  # overtaken by newer audio
                utt.spec_text, utt.spec_error = text, err
                utt.spec_done.set()
                if not text or len(utt.pcm) != length:
                    return
                # still silent: start the answer now and hold it; the end only has to release it
                utt.drop_answer()
                held: queue.Queue = queue.Queue()
                abort = threading.Event()
                finished = threading.Event()
                utt.answer, utt.answer_len, utt.answer_abort, utt.answer_finished = held, length, abort, finished

            def answer() -> None:
                try:
                    for row in _turn(text, None, utt.lang, utt.session_id, utt.face, abort=abort, character=utt.character,
                                     project_id=utt.project_id, marks=utt.marks, provisional=True):
                        if '"type": "done"' in row[:30]:
                            finished.set()  # the turn is saved from here on
                        held.put(row)
                finally:
                    held.put(None)

            threading.Thread(target=answer, name="voice-early-answer", daemon=True).start()

        threading.Thread(target=run, name="voice-early-stt", daemon=True).start()

    @app.post("/api/voice/live")
    def live_start(body: dict) -> dict:
        """Start a hands-free utterance: the page then sends 16 kHz 16-bit mono PCM while the person speaks."""
        uid = uuid.uuid4().hex[:16]
        utt = _Utterance((str(body.get("lang") or "en")).lower()[:2], (str(body.get("session_id") or "").strip() or None),
                         str(body.get("face") or "").lower() in {"1", "true", "yes"},
                         (str(body.get("character") or "").strip() or None), _project_field(body.get("project_id")))
        if utt.session_id:
            sid = utt.session_id

            def take_back() -> None:  # an answer to half a sentence that was already saved: remove it
                ctx.memory.drop_last_turn(sid)
                if ctx.store is not None:
                    try:
                        ctx.store.remove_last_exchange(sid)
                    except Exception:
                        _log.warning("could not remove a dropped early voice answer from %s", sid)

            utt.on_dropped_finished = take_back
        with live_lock:
            live[uid] = utt
        return {"id": uid, "rate": LIVE_RATE}

    @app.post("/api/voice/live/{uid}/audio")
    async def live_audio(uid: str, request: Request, seq: Optional[int] = None) -> dict:
        """One chunk of the utterance. `seq` (0, 1, 2, ...) puts it in its place even when it comes late, and makes a
        retry harmless: a chunk received twice is kept once (#157)."""
        if seq is not None and not 0 <= seq < 100_000:
            raise HTTPException(status_code=400, detail="Invalid 'seq'.")
        utt = _live_get(uid)
        chunk = await request.body()
        with utt.lock:
            held = len(utt.pcm) + sum(len(c) for c in utt.ahead.values())
            if held + len(chunk) > LIVE_MAX_BYTES:
                raise HTTPException(status_code=413, detail="The utterance is too long.")
            new = utt.add_chunk(seq, chunk)
            if new and chunk:
                utt.drop_answer()  # the person went on talking: that early answer was for half a sentence
            size = len(utt.pcm)
        with utt.arrived:
            utt.arrived.notify_all()
        return {"bytes": size, "seq": seq, "duplicate": not new}

    @app.post("/api/voice/live/{uid}/pause")
    def live_pause(uid: str) -> dict:
        utt = _live_get(uid)
        if ctx.speech is not None:
            _early_transcription(utt)
        return {"ok": True}

    @app.post("/api/voice/live/{uid}/end")
    async def live_end(uid: str, request: Request) -> StreamingResponse:
        """The end of the utterance. The body may say how many chunks the page sent (`chunks`) and which it gave up
        on (`lost`): the server waits a moment for any still on the way, then answers over all the audio in order,
        and says so when some never arrived (#157)."""
        t0 = time.perf_counter()
        try:
            info = json.loads(await request.body() or b"{}")
        except ValueError:
            info = {}
        info = info if isinstance(info, dict) else {}
        utt = _live_get(uid)
        expected = info.get("chunks")
        expected = expected if isinstance(expected, int) and 0 <= expected < 100_000 else None
        given_up = {n for n in info.get("lost") or [] if isinstance(n, int)} if isinstance(info.get("lost"), list) else set()

        def gather() -> list[int]:
            """Wait (briefly) for chunks the page sent that are still on their way; the ones that never come are lost."""
            if expected is None:  # an older page: nothing to compare with
                with utt.lock:
                    utt.close_gaps()
                return []
            deadline = time.monotonic() + LIVE_END_WAIT_S
            while True:
                with utt.lock:
                    missing = utt.missing(expected)
                if not [n for n in missing if n not in given_up] or time.monotonic() >= deadline:
                    break
                with utt.arrived:
                    utt.arrived.wait(min(0.1, max(0.0, deadline - time.monotonic())))
            with utt.lock:
                lost = utt.missing(expected)
                utt.close_gaps()
            return lost

        def stream() -> Iterator[str]:
            try:
                lost = gather()  # the utterance takes chunks until here: a late one still finds it
            finally:
                with live_lock:
                    live.pop(uid, None)
            fields["chunks_lost"] = len(lost)
            with utt.lock:
                fields["chunks_duplicate"], fields["chunks_out_of_order"] = utt.duplicates, utt.out_of_order
                fields["audio_ms"] = round(len(utt.pcm) / (LIVE_RATE * 2) * 1000)
            if lost:  # never silent: the page tells the person, the log keeps it
                _log.warning("voice utterance %s: %d of %d audio chunks never arrived (%s)", uid, len(lost),
                             expected, ",".join(map(str, lost[:20])))
                yield json.dumps({"type": "audio_lost", "chunks": len(lost), "of": expected}) + "\n"
            with utt.lock:
                ready = utt.spec_len == len(utt.pcm)
                pcm = bytes(utt.pcm)
            if ready:
                utt.spec_done.wait(60)  # the transcription started at the pause (the answer starts right after it)
            with utt.lock:
                held = utt.answer if utt.answer_len == len(pcm) else None
                if held is None:
                    utt.drop_answer()  # never two answers for one question
            if held is not None:  # the answer started at the pause: release it
                fields["early"] = "answer"
                while True:
                    row = held.get()
                    if row is None:
                        return
                    if '"type": "transcript"' in row[:40]:
                        event = json.loads(row)
                        event["ms"] = round((time.perf_counter() - t0) * 1000)
                        event["early"] = "answer"
                        row = json.dumps(event, ensure_ascii=False) + "\n"
                    yield row
            text = None
            if ready and utt.spec_done.is_set():
                text = utt.spec_text  # the transcription started at the pause covers all the audio
            if text is None:
                try:
                    text = _transcribe(("file", "voice.wav", "audio/wav", pcm_to_wav(pcm)), utt.lang, utt.character)
                except Exception as exc:
                    yield json.dumps({"type": "error", "detail": f"Transcription failed: {exc}"}) + "\n"
                    return
            waited = round((time.perf_counter() - t0) * 1000)
            fields["early"] = "transcript" if ready else "none"
            for row in _turn(text, None, utt.lang, utt.session_id, utt.face, character=utt.character,
                             project_id=utt.project_id, marks=marks):
                if '"type": "transcript"' in row[:40]:
                    event = json.loads(row)
                    event["ms"] = waited
                    event["early"] = ready
                    row = json.dumps(event, ensure_ascii=False) + "\n"
                yield row

        fields: dict[str, Any] = {"mode": "hands-free", "chunks": expected if expected is not None else utt.next_seq}
        marks = utt.marks  # the answer started at the pause writes its first token here
        return StreamingResponse(_measured(stream(), uid, t0, marks, fields), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    @app.get("/api/characters")
    def characters_list() -> dict:
        """The characters installed on this node (~/.localmesh/characters), with the URL of each one's face."""
        return {"characters": [c.summary(ctx.characters.key) for c in ctx.characters.all()]}

    @app.get("/characters/{cid}/{key}/{path:path}")
    def character_file(cid: str, key: str, path: str) -> Response:
        """A character's face files. Public route (the page, images and relative imports load as plain files);
        the random key, handed out by the signed-in /api/characters, guards it."""
        import hmac

        from localmesh.characters import FACE_TYPES

        if not hmac.compare_digest(key.encode(), ctx.characters.key.encode()):
            raise HTTPException(status_code=404, detail="Not found.")
        char = ctx.characters.get(cid)
        target = char.file(path) if char else None
        ctype = FACE_TYPES.get(target.suffix.lower()) if target is not None else None
        if target is None or ctype is None:
            raise HTTPException(status_code=404, detail="Not found.")
        return Response(content=target.read_bytes(), media_type=ctype,
                        headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"})

    @app.post("/api/voice/turn")
    async def voice_turn(request: Request) -> StreamingResponse:
        t0 = time.perf_counter()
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
        character = (fields.get("character") or "").strip() or None
        marks: dict[str, float] = {}
        rows = _turn(text, audio, lang, (fields.get("session_id") or "").strip() or None, face, character=character,
                     project_id=_project_field(fields.get("project_id")), marks=marks)
        return StreamingResponse(
            _measured(rows, uuid.uuid4().hex[:16], t0, marks, {"mode": "push"}),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )
