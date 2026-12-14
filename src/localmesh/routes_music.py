"""Music: songs and instrumentals with ACE-Step 1.5 in LocalMesh's music worker (registered by register(app, ctx)).

A request is plain words ("a summer pop song in Italian about the sea"). The chat model turns it into what the
music model needs (an English style caption, lyrics with [Verse]/[Chorus] tags, the language, a length and a
tempo), then the song is composed in a governed GPU turn and kept in the media library. Asynchronous like
/v1/videos: POST /api/music, poll GET /api/music/{id}, download GET /api/music/{id}/content.

The studio (#156): POST /api/music/lyrics writes the lyrics without composing, so the person can read and edit them
first (GET /api/music/limits says what the worker accepts); POST /api/music/variants composes two takes (A/B) of the
same lyrics and style with different seeds; POST /api/music/{id}/again repeats a song's stored settings (same seed),
/restyle keeps its lyrics byte for byte with a new style, /keep keeps one take of an A/B pair and deletes the other.
Every song stores its effective parameters (lyrics, style, duration, seed, model and version, steps).
"""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import hashlib
import json
import logging
import re
import secrets
import threading
import time
import uuid
from typing import Any, Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from localmesh import media_chat
from localmesh.registry.catalog import SpecialistRole
from localmesh.runtime.media import evict_finished
from localmesh.mesh import forward as fwd_mod
from localmesh.storage.jobs import LoggedJob

_log = logging.getLogger("localmesh.music")

#: what the chat model is asked to write (measured with Qwen4 on 2026-12-08: 1-5 s per song)
WRITER_SYSTEM = """You write the inputs of the ACE-Step music generator. Answer ONLY with one JSON object:
{"title": "<short title in the user's language>",
 "caption": "<English: genre, mood, instruments, vocal type (e.g. female vocals), tempo feel; max 300 chars>",
 "lyrics": "<the lyrics, each section tag on its own line: [Verse], [Chorus], [Bridge], [Outro]; or exactly [Instrumental]>",
 "language": "<ISO 639-1 code of the lyrics, 'en' for an instrumental>",
 "duration": <seconds, 15-240; 60 when the user does not say>,
 "bpm": <beats per minute>}
Rules: lyrics in the language the user writes in unless they ask for another; original words, never an existing
song's; about 4 short lines per section and no more text than fits the duration (a 60 s song: two verses and a
chorus); names, brands and invented words written the way they are sung (e.g. "Lo-cal Mesh"); no lyrics at all
([Instrumental]) when the user asks for instrumental music, a beat, a background or a soundtrack."""

MAX_SECONDS = 240
MIN_SECONDS = 10
MAX_LYRICS_CHARS = 4096
MAX_CAPTION_CHARS = 512
#: the section tags ACE-Step knows; others are sung as written, so they are flagged, not refused
SECTION_TAGS = ("Intro", "Verse", "Pre-Chorus", "Chorus", "Post-Chorus", "Bridge", "Hook", "Interlude", "Break",
                "Solo", "Outro", "Instrumental")
#: about one sung line every 4 seconds: more lines than this do not fit the duration (a warning, not a refusal)
SECONDS_PER_LINE = 4.0
#: seeds the worker accepts (ACE-Step draws them below 2**31)
MAX_SEED = 2**31 - 1
#: the parameters stored with every song (#156): what "Same settings again" sends back
EFFECTIVE_KEYS = ("title", "caption", "lyrics", "instrumental", "language", "duration", "bpm", "seed", "steps",
                  "model", "model_version", "lm")
#: the A/B fields of a song made as one of two takes
VARIANT_KEYS = ("group_id", "variant")

_TAG_RE = re.compile(r"^\[([^\[\]]*)\]$")
#: a tag's name: its leading words in any script ("Pré-refrain", "Verse"), before a number, a colon, " - ", a bracket
#: or any other free-form suffix ("[Verse 1 - Rap]", "[Chorus x2]", "[Bridge (soft)]")
_TAG_NAME_RE = re.compile(r"^([^\W\d_]+(?:[ '’-][^\W\d_]+)*)(?!\w)")
GROUP_PATTERN = r"^grp_[0-9a-f]{8,32}$"
_GROUP_RE = re.compile(GROUP_PATTERN)


def _known_tag(name: str) -> bool:
    low = name.lower()
    return any(low == t.lower() or low.startswith(t.lower() + " ") for t in SECTION_TAGS)


def normalize_seed(seed: Optional[int]) -> Optional[int]:
    """Any int seed callers sent before (#156 must not refuse one): a negative one means "pick one", a larger one
    wraps into the worker's range. The stored seed is the one the worker really got."""
    if seed is None or isinstance(seed, bool):
        return None
    seed = int(seed)
    return None if seed < 0 else seed % (MAX_SEED + 1)


def check_lyrics(lyrics: str, duration: Optional[float] = None, *, required: bool = False) -> dict:
    """What the editor shows under the lyrics: characters, sung lines and sections against the worker's limits.
    `errors` are refused when composing, and only for input the worker cannot use: more than MAX_LYRICS_CHARS, or
    no lyrics at all when `required` (a song with words). Everything else is a `warning`: a tag that is not alone on
    its line or not closed, an empty tag, an unknown tag, no tags, more lines than fit the duration. Lyrics like
    these were always sung as written, so existing callers are never refused for them. The web app mirrors this."""
    text = lyrics or ""
    lines = [ln.strip() for ln in text.splitlines()]
    sections: list[str] = []
    sung = 0
    errors: list[dict] = []
    warnings: list[dict] = []
    unknown: list[str] = []
    for n, ln in enumerate(lines, 1):
        if not ln:
            continue
        m = _TAG_RE.match(ln)
        if m:
            inner = m.group(1).strip()
            if not inner:
                warnings.append({"code": "empty_tag", "line": n, "message": f"Line {n}: the section tag is empty."})
                continue
            name_m = _TAG_NAME_RE.match(inner)
            name = name_m.group(1).strip() if name_m else inner
            sections.append(name)
            if not _known_tag(name) and name not in unknown:
                unknown.append(name)
        elif ln.startswith("[") or (ln.endswith("]") and "[" not in ln):
            warnings.append({"code": "broken_tag", "line": n,
                             "message": f"Line {n}: a section tag is best alone on its line, like [Verse]."})
            sung += 1  # sung as written
        else:
            sung += 1
    chars = len(text)
    if required and not text.strip():
        errors.append({"code": "empty", "message": "Write the lyrics, or choose an instrumental."})
    if chars > MAX_LYRICS_CHARS:
        errors.append({"code": "too_long", "message": f"The lyrics are {chars} characters: the limit is "
                                                      f"{MAX_LYRICS_CHARS}."})
    instrumental = [s.lower() for s in sections] == ["instrumental"] and sung == 0
    max_lines = max_sung_lines(duration)
    if not instrumental and max_lines and sung > max_lines:
        warnings.append({"code": "too_many_lines", "message": f"{sung} sung lines may not fit {int(duration or 0)} "
                                                              f"seconds (about {max_lines})."})
    if sung and not sections:
        warnings.append({"code": "no_tags", "message": "No section tags: add [Verse], [Chorus]… so the song has a "
                                                       "shape."})
    for name in unknown:
        warnings.append({"code": "unknown_tag", "message": f"[{name}] is not a tag the music model knows."})
    return {"chars": chars, "max_chars": MAX_LYRICS_CHARS, "lines": sung, "max_lines": max_lines,
            "sections": sections, "instrumental": instrumental, "errors": errors, "warnings": warnings,
            "ok": not errors}


def max_sung_lines(duration: Optional[float]) -> int:
    """About how many sung lines fit a song of `duration` seconds (0 when the duration is unknown)."""
    try:
        d = float(duration or 0)
    except (TypeError, ValueError):
        return 0
    return int(d // SECONDS_PER_LINE) if d > 0 else 0


def limits() -> dict:
    """What the music worker accepts, for the lyrics editor."""
    return {"max_lyrics_chars": MAX_LYRICS_CHARS, "max_caption_chars": MAX_CAPTION_CHARS,
            "min_seconds": MIN_SECONDS, "max_seconds": MAX_SECONDS, "default_seconds": 60,
            "seconds_per_line": SECONDS_PER_LINE, "section_tags": list(SECTION_TAGS), "max_seed": MAX_SEED}


def new_seed() -> int:
    return secrets.randbelow(MAX_SEED) + 1


def variant_seeds(seed: Optional[int] = None, key: Optional[str] = None) -> tuple[int, int]:
    """Two different seeds for an A/B pair; the first is `seed` when given. With an Idempotency-Key they come from
    the key, so a request sent again after a partial failure makes the take it lacks with the seed it would have had."""
    if key:
        a = seed if seed is not None else _keyed_int(key, "A") % MAX_SEED + 1
        b = _keyed_int(key, "B") % MAX_SEED + 1
        return a, (b if b != a else b % MAX_SEED + 1)
    a = seed if seed is not None else new_seed()
    b = new_seed()
    while b == a:
        b = new_seed()
    return a, b


def _keyed_int(key: str, salt: str) -> int:
    return int(hashlib.sha256(f"music-ab:{key}#{salt}".encode()).hexdigest(), 16)


def pair_group(key: Optional[str] = None) -> str:
    """The group id of an A/B pair: from the Idempotency-Key when there is one (the same pair when sent again)."""
    if key:
        return f"grp_{hashlib.sha256(f'music-ab:{key}'.encode()).hexdigest()[:16]}"
    return f"grp_{uuid.uuid4().hex[:16]}"


#: what the planner settles once for both takes of a pair
PLANNED_KEYS = ("title", "caption", "lyrics", "instrumental", "language", "duration", "bpm")

#: shown with the song when the person asked for words and the chat model could not write them
NO_LYRICS_NOTICE = "The lyrics could not be written: composed as an instrumental"

#: words that ask for music without singing (English and Italian)
_INSTRUMENTAL_RE = re.compile(
    r"\b(instrumentals?|strumental[ei]|beats?|backgrounds?|soundtracks?|colonna sonora|sottofondo|lo-?fi|ambient|"
    r"no (lyrics|vocals|words|singing)|without (lyrics|vocals|words|singing)|senza (parole|voce|testo|canto))\b",
    re.IGNORECASE)


def wants_instrumental(req: "MusicRequest") -> bool:
    """True when the request clearly asks for music without words, so no lyrics are owed to the person."""
    if req.instrumental:
        return True
    if req.lyrics is not None:
        return not req.lyrics.strip() or req.lyrics.strip().lower() == "[instrumental]"
    return bool(_INSTRUMENTAL_RE.search(f"{req.prompt} {req.caption or ''}"))


class MusicRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt: str = Field(default="", max_length=2000)
    #: optional: what the music model gets directly (skips the chat model for that part)
    caption: Optional[str] = Field(default=None, max_length=512)
    lyrics: Optional[str] = Field(default=None, max_length=MAX_LYRICS_CHARS)
    instrumental: Optional[bool] = None
    language: Optional[str] = Field(default=None, max_length=8)
    duration: Optional[float] = None
    bpm: Optional[int] = None
    #: any int (as before #156): normalized to the worker's range, negative = LocalMesh picks one (see normalize_seed)
    seed: Optional[int] = None
    #: diffusion steps; None: the worker's default (reported back and stored)
    steps: Optional[int] = Field(default=None, ge=1, le=200)
    #: the song's title when the person set it (the lyrics editor); else the chat model's or the prompt
    title: Optional[str] = Field(default=None, max_length=120)
    #: A/B: the pair a take belongs to and which one it is (set by /api/music/variants)
    group_id: Optional[str] = Field(default=None, max_length=40, pattern=GROUP_PATTERN)
    variant: Optional[str] = Field(default=None, pattern=r"^[AB]$")
    session_id: Optional[str] = None

    @field_validator("seed")
    @classmethod
    def _seed_in_range(cls, v: Optional[int]) -> Optional[int]:
        return normalize_seed(v)


#: the request fields kept for Retry and passed on unchanged
STORED_FIELDS = {"prompt", "caption", "lyrics", "instrumental", "language", "duration", "bpm", "seed", "steps", "title",
                 "group_id", "variant"}


class LyricsRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    language: Optional[str] = Field(default=None, max_length=8)
    duration: Optional[float] = None
    instrumental: Optional[bool] = None


class RemakeRequest(BaseModel):
    """Again / another style from a finished song."""
    model_config = ConfigDict(extra="allow")

    #: the new style (restyle only); the lyrics are never taken from here
    caption: Optional[str] = Field(default=None, max_length=MAX_CAPTION_CHARS)
    #: 2: an A/B pair of takes with the new style
    variants: int = Field(default=1, ge=1, le=2)
    session_id: Optional[str] = None


def parse_song_json(text: str) -> dict:
    """The JSON object in a model reply (fenced, with a preamble or a <think> block around it)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    return data


def _clean(plan: dict, req: MusicRequest) -> dict:
    """The request's own fields win over the chat model's; everything bounded to what the worker accepts."""
    caption = (req.caption or plan.get("caption") or req.prompt or "").strip()[:512]
    lyrics = req.lyrics if req.lyrics is not None else str(plan.get("lyrics") or "")
    instrumental = req.instrumental if req.instrumental is not None else (
        not lyrics.strip() or lyrics.strip().lower() == "[instrumental]")
    if instrumental:
        lyrics = "[Instrumental]"
    try:
        duration = float(req.duration or plan.get("duration") or 60)
    except (TypeError, ValueError):
        duration = 60.0
    try:
        bpm = int(req.bpm or plan.get("bpm") or 0) or None
    except (TypeError, ValueError):
        bpm = None
    if bpm is not None and not 30 <= bpm <= 300:
        bpm = None
    language = str(req.language or plan.get("language") or "unknown").strip().lower()[:8] or "unknown"
    title = str(req.title or plan.get("title") or req.prompt or caption).strip()[:120]
    return {"title": title, "caption": caption, "lyrics": lyrics.strip()[:4096], "instrumental": bool(instrumental),
            "language": language, "duration": max(10.0, min(float(MAX_SECONDS), duration)), "bpm": bpm}


def effective_params(song: dict, body: dict, info: dict, mt: Any) -> dict:
    """What a song was really made with: the cleaned request, the seed and steps the worker reports (else what was
    sent), the model and its version. Stored with the song; "Same settings again" sends it back."""
    out: dict[str, Any] = {k: song[k] for k in ("title", "caption", "lyrics", "instrumental", "language", "duration",
                                                "bpm") if song.get(k) is not None}
    seed = info.get("seed", body.get("seed"))
    steps = info.get("steps", body.get("steps"))
    model = info.get("model") or getattr(mt, "model", None)
    extra = {"seed": seed, "steps": steps, "model": model, "model_version": info.get("model_version"),
             "lm": info.get("lm") or getattr(mt, "lm", None)}
    for k, v in extra.items():
        if v is None or v == "":
            continue
        if k in ("seed", "steps"):
            try:
                v = int(v)
            except (TypeError, ValueError):
                continue
        out[k] = v if k in ("seed", "steps") else str(v)[:80]
    return out


def _refuse_bad_lyrics(req: "MusicRequest", *, required: bool = False) -> None:
    """Lyrics are checked before anything starts, and refused only when the worker cannot use them (see
    check_lyrics): what /api/music, /again and /restyle accepted before #156 is still accepted. `required`: two
    takes asked for with words (instrumental false) and no lyrics."""
    if req.lyrics is None or req.instrumental:
        return
    report = check_lyrics(req.lyrics, req.duration, required=required and req.instrumental is False)
    if report["errors"]:
        raise HTTPException(status_code=400, detail=report["errors"][0]["message"])



def song_bucket(duration: Any, instrumental: bool, steps: Optional[int] = None) -> str:
    """The settings bucket songs are compared in for estimates (D12): the length to the nearest 30 s with explicit
    edges (15-44 s -> 30 s, 45-74 s -> 60 s; never Python's round, whose half-to-even puts both 45 s and 75 s in
    60 s), sung or instrumental, and the steps when the request sets them (the worker renders with them)."""
    secs = int((max(0.0, float(duration or 0)) + 15) // 30 * 30)
    out = f"{secs}s/{'instrumental' if instrumental else 'sung'}"
    return out + (f"/s{int(steps)}" if steps is not None else "")

def register(app: Any, ctx: Any) -> None:
    jobs: dict[str, dict] = ctx.music_jobs
    jobs_lock = threading.Lock()

    def _plan_once(req: MusicRequest, job: dict) -> dict:
        writer = getattr(ctx, "music_writer", None)  # tests swap it
        if writer is not None:
            return writer(req.prompt)
        cancel = job["_cancel"]
        ctx._wait_for_external(SpecialistRole.WRITER, cancel, lambda m: None)
        spec = ctx._resolve_direct_model("localmesh-writer", False)
        messages = [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": req.prompt}]
        payload = ctx._build_direct_payload(spec, messages, max_tokens=2000, temperature=0.7, tools=None,
                                            tool_choice=None, stop=None, thinking=False, default_system=False)
        reply = ctx._direct_completion(spec, payload)
        return parse_song_json(reply["choices"][0]["message"].get("content") or "")

    def _write_song(req: MusicRequest, job: dict) -> tuple[dict, bool]:
        """The chat model plans the song: (plan, planned). When it cannot (no model, a reply that is not JSON) the
        request itself becomes the style caption of an instrumental, so the user still gets music; a request that
        expects words gets a second try first, and the caller says so when that fails too."""
        if req.caption and (req.lyrics is not None or req.instrumental):
            return {}, True
        if isinstance(job, LoggedJob):
            job.phase("prompt", "the chat model writes the lyrics")
        tries = 1 if wants_instrumental(req) else 2
        for attempt in range(1, tries + 1):
            if job["_cancel"].is_set():
                break
            try:
                plan = _plan_once(req, job)
                if not isinstance(plan, dict):
                    raise ValueError("the plan is not a JSON object")
                return plan, True
            except Exception as exc:
                _log.warning("music: the chat model did not plan the song (try %d of %d: %s)", attempt, tries, exc)
        return {}, False

    def _snapshot(job: dict) -> dict:
        out = {k: v for k, v in job.items() if not k.startswith("_")}
        if isinstance(job, LoggedJob):  # the chat card says what the queue waits for
            view = job.phases_view()
            out["phase"], out["phase_detail"] = view["phase"], view["phase_detail"]
        return out

    def _run(job: dict, req: MusicRequest) -> None:
        from localmesh.runtime import gpu_governor as _gg

        mt = ctx._music_tenant()
        t0 = time.perf_counter()
        cancel = job["_cancel"]
        try:
            job["status"] = "writing"
            plan, planned = _write_song(req, job)
            song = _clean(plan, req)
            if not planned and song["instrumental"] and not wants_instrumental(req):
                # the person asked for a song with words: never hand back an instrumental without saying so
                song["notice"] = NO_LYRICS_NOTICE
            job.update(song)
            phase = job.phase if isinstance(job, LoggedJob) else None
            if isinstance(job, LoggedJob):  # songs of about the same length and kind are comparable
                job.set_bucket(song_bucket(song["duration"], song["instrumental"], req.steps))
                ctx._give_estimate("music", job)  # the song's length is known now: its estimate is shown from here
            if cancel.is_set():
                raise _gg.GpuBusy("cancelled")
            job["status"] = "queued"
            body = {k: song[k] for k in ("caption", "lyrics", "language", "duration", "bpm", "instrumental")}
            # LocalMesh picks the seed when the request has none, so every song knows the one it was made with
            body["seed"] = req.seed if req.seed is not None else new_seed()
            if req.steps is not None:
                body["steps"] = req.steps
            with ctx.gov.lease("music", timeout_s=3600, cancel=cancel, on_phase=phase):
                if cancel.is_set():
                    raise _gg.GpuBusy("cancelled")
                job["status"] = "in_progress"
                job["_t_render"] = time.perf_counter()
                ctx.job_log.set_worker(job["id"], getattr(getattr(mt, "proc", None), "pid", None))  # LocalMesh started it
                timed = ctx._with_phases(mt.generate_song, phase)
                if phase is not None and not timed:  # a worker that does not time itself: generate starts now
                    phase("generate", "")
                made = mt.generate_song(body, **timed)
            data, media_type = made[0], made[1]
            info = made[2] if len(made) > 2 and isinstance(made[2], dict) else {}  # what the worker says it used
            effective = effective_params(song, body, info, mt)
            job.update(effective)
            if cancel.is_set():
                raise _gg.GpuBusy("cancelled")
            if phase is not None:
                phase("save", "")
            name = "song.mp3" if media_type == "audio/mpeg" else "song.flac"
            stored = ctx._library_add("music", job["prompt"] or song["title"], {name: data}, item_id=job["id"],
                                      session_id=job.get("session_id"), origin=getattr(job, "_origin", None),
                                      extra={**effective, **{k: job[k] for k in VARIANT_KEYS if job.get(k)},
                                             **({"notice": song["notice"]} if song.get("notice") else {})})
            job["_audio"] = None if stored else (data, media_type)  # kept in memory only when the library failed
            job.update(status="completed", completed_at=int(time.time()), file=name, media_type=media_type,
                       render_s=round(time.perf_counter() - t0), library_id=job["id"] if stored else None)
            ctx._record_media(mt.model, "music", t0)
        except Exception as exc:
            if cancel.is_set():
                job.update(status="cancelled", error=None)
                return
            job.update(status="failed", error={"message": str(exc)[:500]})
            ctx._record_media(getattr(mt, "model", "music"), "music", t0, error=str(exc)[:200])

    def _run_in_chat(job: dict, req: MusicRequest) -> None:
        """The song, then its result (or why there is none) in the chat it was asked from."""
        _run(job, req)
        if job["status"] == "completed":
            media_chat.done(ctx.store, job.get("session_id"), "music", job.get("title") or job["prompt"],
                            [job.get("library_id")], notice=job.get("notice"))
        else:
            media_chat.failed(ctx.store, job.get("session_id"), "music", (job.get("error") or {}).get("message"),
                              cancelled=job["status"] == "cancelled")

    def _from_library(music_id: str) -> Optional[dict]:
        try:
            meta = ctx.library.get(music_id)
        except ctx.LibraryError:
            return None
        if meta is None or meta.get("kind") != "music":
            return None
        ex = meta.get("extra") or {}
        name = next((f for f in meta.get("files", []) if f.startswith("song.")), "song.mp3")
        return {"id": music_id, "object": "music", "status": "completed", "created_at": int(meta.get("created", 0)),
                "prompt": meta.get("prompt"), "file": name, "library_id": music_id, "error": None,
                **{k: ex.get(k) for k in ("title", "caption", "lyrics", "language", "duration", "notice")},
                **{k: ex[k] for k in (*EFFECTIVE_KEYS, *VARIANT_KEYS) if k in ex}}

    def _lookup(music_id: str) -> Optional[dict]:
        fj = ctx.forwarder.get(music_id, "music")  # made on another node (#151)
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        job = jobs.get(music_id)
        if job is not None:
            return _snapshot(job)
        return _from_library(music_id) or ctx._job_from_log(music_id, "music")

    @app.post("/api/music")
    def create_music(req: MusicRequest, request: Request) -> Any:
        """A song. The same Idempotency-Key (header or `idempotency_key`) sent again answers with the job it started."""
        ctx._drop_session(req, request)
        hop = fwd_mod.is_hop(request)
        return ctx._idempotent("music", ctx._idem_key(request, req.model_extra), _lookup,
                               lambda: _create_music(req, hop=hop), ctx._body_hash(req))

    def _create_music(req: MusicRequest, hop: bool = False) -> Any:
        if not req.prompt.strip() and not (req.caption or "").strip():
            raise HTTPException(status_code=400, detail="Describe the music you want.")
        _refuse_bad_lyrics(req)
        session_id = req.session_id or (req.model_extra or {}).get("session_id")
        stored = req.model_dump(include=STORED_FIELDS, exclude_none=True)
        stored["session_id"] = session_id
        # an allowed GPU node composes it (#151): the request goes there, the song comes back here
        fj, refused, notice = fwd_mod.route(ctx.forwarder, "music", hop=hop, fields=req.model_dump(),
                                            session_id=session_id, prompt=req.prompt.strip() or req.caption or "",
                                            # take B answers the same chat request as take A: recorded once
                                            stored=stored, in_retry=ctx._in_retry() or req.variant == "B",
                                            project_id=media_chat.project_of(req))
        if refused is not None:
            return refused
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        out = _create_music_here(req)
        if notice and isinstance(out, dict):
            out["localmesh_route_notice"] = notice  # "there, else here": made here, and the answer says so
        return out

    def _create_music_here(req: MusicRequest) -> Any:
        mt = ctx._music_tenant()
        if mt is None:
            raise HTTPException(status_code=404, detail="Music is not set up on this node (serve --gpu-governor with "
                                "LOCALMESH_MUSIC_PYTHON and LOCALMESH_MUSIC_DIR).")
        if not req.prompt.strip() and not (req.caption or "").strip():
            raise HTTPException(status_code=400, detail="Describe the music you want.")
        if req.duration is not None and not 10 <= req.duration <= MAX_SECONDS:
            raise HTTPException(status_code=400, detail=f"duration must be 10 to {MAX_SECONDS} seconds.")
        job = {"id": f"music_{uuid.uuid4().hex[:20]}", "object": "music", "model": mt.model, "status": "queued",
               "created_at": int(time.time()), "prompt": req.prompt.strip(), "error": None,
               "session_id": req.session_id or (req.model_extra or {}).get("session_id"),
               **{k: getattr(req, k) for k in VARIANT_KEYS if getattr(req, k)},
               "_cancel": threading.Event()}
        # what Retry sends again after a restart: the request's own fields (all of them are shown in the UI)
        stored = req.model_dump(include=STORED_FIELDS, exclude_none=True)
        stored["session_id"] = job["session_id"]
        job = ctx._track_job("music", job, stored)
        # the chat exists before the job: a first request in a new chat creates it (with the request in it); the
        # second take of an A/B pair answers the same request, so it is recorded once
        if not ctx._in_retry() and req.variant != "B":  # a retry: the request is already in its chat
            media_chat.start(ctx.store, job["session_id"], "music", job["prompt"] or req.caption or "",
                             media_chat.project_of(req))
        with jobs_lock:
            jobs[job["id"]] = job
            evict_finished(jobs, 100)
        threading.Thread(target=_run_in_chat, args=(job, req), daemon=True, name="music-job").start()
        return _snapshot(job)

    def _submit(stored: dict) -> Any:
        req = MusicRequest(**stored)
        return ctx._idempotent("music", ctx._idem_key(None, req.model_extra), _lookup, lambda: _create_music(req),
                               ctx._body_hash(req))

    ctx.job_submitters["music"] = _submit

    # -- the studio (#156): lyrics before composing, A/B takes, again, another style ---------------------------

    @app.get("/api/music/limits")
    def music_limits() -> dict:
        """What the lyrics editor checks against (the worker's limits)."""
        return limits()

    @app.post("/api/music/lyrics")
    def write_lyrics(body: LyricsRequest) -> dict:
        """The chat model writes title, style and lyrics, and nothing is composed: the editor shows them to the
        person first. When it cannot, the answer says so (`planned` false) and the person types the lyrics."""
        req = MusicRequest(prompt=body.prompt, language=body.language, duration=body.duration,
                           instrumental=body.instrumental)
        plan, planned = _write_song(req, {"_cancel": threading.Event()})
        song = _clean(plan, req)
        if not planned and not wants_instrumental(req):
            song["lyrics"], song["instrumental"] = "", False
            song["notice"] = "The lyrics could not be written: type them, or try again."
        return {**song, "planned": planned, "check": check_lyrics(song["lyrics"], song["duration"]),
                "limits": limits()}

    def _admission(hop: bool) -> Optional[Any]:
        """Where a new take would be made, asked once for both takes of a pair before either is queued: the
        forward rule's refusal (its own status and message), or 404 when this node would make it and cannot."""
        d = ctx.forwarder.decide("music", hop=hop, fetch=True)
        if d.action == "refuse":
            return ctx.forwarder.refusal_response(d)
        if d.action == "local" and ctx._music_tenant() is None:
            raise HTTPException(status_code=404, detail="Music is not set up on this node (serve --gpu-governor with "
                                "LOCALMESH_MUSIC_PYTHON and LOCALMESH_MUSIC_DIR).")
        return None

    def _planned_of(snap: dict) -> dict:
        """The settled fields take A was made with (its stored request; else its snapshot), for take B."""
        row = None
        try:
            row = ctx.job_log.get(str(snap["id"]))
        except Exception:
            row = None
        src = (row or {}).get("request") or {}
        if not src.get("lyrics") and not src.get("caption"):
            src = snap
        return {k: src[k] for k in PLANNED_KEYS if src.get(k) is not None}

    def _variants(req: MusicRequest, request: Optional[Request], hop: bool = False) -> Any:
        """Two takes of the same lyrics and style with different seeds, sharing a group id. The lyrics are settled
        first (written once by the chat model when the request has none), so A and B sing the same words.

        Atomic from the caller's view: where the takes go is checked for both before either is queued, so a refusal
        answers with its own status and nothing runs. When take B still fails after A was queued: with an
        Idempotency-Key, A keeps going and the answer (207) names it, and the same request sent again makes B in
        the same group with A's lyrics and style (the group and seeds come from the key, the settled fields from
        A's stored request); without a key, A is stopped and the answer says so. Never a 500."""
        if not req.prompt.strip() and not (req.caption or "").strip():
            raise HTTPException(status_code=400, detail="Describe the music you want.")
        _refuse_bad_lyrics(req, required=True)
        if req.duration is not None and not MIN_SECONDS <= req.duration <= MAX_SECONDS:
            raise HTTPException(status_code=400, detail=f"duration must be {MIN_SECONDS} to {MAX_SECONDS} seconds.")
        key = ctx._idem_key(request, req.model_extra)
        key_a, key_b = (f"{key}#A", f"{key}#B") if key else (None, None)
        if not (key_a and ctx.job_log.key_job("music", key_a)):  # a pair sent again may already have its take A
            refused = _admission(hop)
            if refused is not None:
                return refused
        group_id = pair_group(key)
        seeds = variant_seeds(req.seed, key)
        settled: dict[str, Any] = {}

        def fields() -> dict:  # once, and only when a take is really made (not for a key sent again)
            if "fields" not in settled:
                settled["fields"] = {}
                if req.caption is None or (req.lyrics is None and not req.instrumental):
                    plan, planned = _write_song(req, {"_cancel": threading.Event()})
                    if not planned and not wants_instrumental(req):
                        raise HTTPException(status_code=503, detail="The lyrics could not be written: open the lyrics "
                                                                    "editor and type them, then compose the two takes.")
                    song = _clean(plan, req)
                    settled["fields"] = {k: song[k] for k in PLANNED_KEYS}
            return settled["fields"]

        def take(letter: str, seed: int, k: Optional[str]) -> Any:
            def make() -> Any:
                return _create_music(req.model_copy(update={**fields(), "seed": seed, "group_id": group_id,
                                                            "variant": letter}), hop=hop)
            # the key's body is the request as sent (the seeds and the written lyrics are settled from it)
            return ctx._idempotent("music", k, _lookup, make, ctx._body_hash(req.model_copy(update={"variant": letter})))

        a = take("A", seeds[0], key_a)
        if not (isinstance(a, dict) and a.get("id")):
            return a  # refused (its own status): nothing was queued
        if a.get("idempotent_replay"):  # sent again: B sings what A sings, in A's group
            settled["fields"] = _planned_of(a)
            group_id = a.get("group_id") or group_id
        try:
            b = take("B", seeds[1], key_b)
        except HTTPException as exc:
            b = JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        except Exception as exc:  # never a 500 with take A left running unnamed
            _log.warning("music: take B of %s could not start: %s", group_id, exc)
            b = JSONResponse(status_code=502, content={"detail": f"{type(exc).__name__}: {exc}"[:300]})
        if isinstance(b, dict) and b.get("id"):
            return {"object": "music.variants", "group_id": group_id, "data": [a, b]}
        return _half_pair(a, b, key, group_id)

    def _half_pair(a: dict, b: Any, key: Optional[str], group_id: str) -> JSONResponse:
        """Take A was queued and take B was refused: never a 500, and A is never left running unnamed."""
        status = int(getattr(b, "status_code", 502) or 502)
        try:
            refusal = json.loads(bytes(b.body or b"{}"))
        except Exception:
            refusal = {}
        why = str(refusal.get("detail") or (refusal.get("error") or {}).get("message") or "Not started.")
        error = {"variant": "B", "status": status, "message": why, "code": (refusal.get("error") or {}).get("code")}
        if key:
            return JSONResponse(status_code=207, content={
                "object": "music.variants", "group_id": group_id, "partial": True, "data": [a], "error": error,
                "detail": f"Take A ({a['id']}) is being made; take B was not started: {why} Send the same request "
                          "again with the same Idempotency-Key to make take B with the same lyrics and style."})
        try:
            stop: Any = _stop(str(a["id"]))
            what = f"Take A ({a['id']}) was stopped, so no half pair is left."
        except HTTPException as exc:  # it finished already
            stop = {"status": "finished", "detail": exc.detail}
            what = f"Take A ({a['id']}) had already finished."
        return JSONResponse(status_code=status if 400 <= status < 600 and status != 500 else 502, content={
            "detail": f"Take B was not started: {why} {what}", "group_id": group_id, "error": error,
            "take_a": {"id": a["id"], "stop": stop}, "localmesh_route": refusal.get("localmesh_route")})

    @app.post("/api/music/variants")
    def create_variants(req: MusicRequest, request: Request) -> Any:
        """A/B: two songs from one request, same lyrics and style, different seeds."""
        ctx._drop_session(req, request)
        return _variants(req, request, hop=fwd_mod.is_hop(request))

    def _source(music_id: str) -> tuple[dict, dict]:
        """A finished song of the library and its stored parameters (404 when it is not one, or not the caller's)."""
        try:
            meta = ctx.library.get(music_id)
        except ctx.LibraryError:
            meta = None
        if meta is None or meta.get("kind") != "music" or ctx.origin_denied(meta.get("origin")):
            raise HTTPException(status_code=404, detail=f"Song '{music_id}' not found.")
        return meta, dict(meta.get("extra") or {})

    def _remake(meta: dict, fields: dict, body: RemakeRequest, request: Request) -> Any:
        session_id = body.session_id or (body.model_extra or {}).get("session_id") or meta.get("session_id")
        extra = {k: v for k, v in (body.model_extra or {}).items() if k in ("project_id", "idempotency_key")}
        req = MusicRequest(prompt=meta.get("prompt") or fields.get("title") or "", session_id=session_id,
                           **{k: v for k, v in fields.items() if v is not None}, **extra)
        ctx._drop_session(req, request)
        hop = fwd_mod.is_hop(request)
        if body.variants == 2:
            return _variants(req.model_copy(update={"seed": None}), request, hop=hop)
        return ctx._idempotent("music", ctx._idem_key(request, req.model_extra), _lookup,
                               lambda: _create_music(req, hop=hop), ctx._body_hash(req))

    @app.post("/api/music/{music_id}/again")
    def music_again(music_id: str, body: RemakeRequest, request: Request) -> Any:
        """Same settings again: the stored lyrics, style, duration, tempo, steps and seed, so the same model makes
        the same song. A song made before its settings were stored has no seed: refused, with the reason."""
        meta, ex = _source(music_id)
        if ex.get("seed") is None or not ex.get("caption"):
            raise HTTPException(status_code=409, detail="This song was made before its settings were stored: use "
                                                        "\"Same lyrics, another style\" instead.")
        fields = {k: ex.get(k) for k in ("title", "caption", "lyrics", "instrumental", "language", "duration", "bpm",
                                         "seed", "steps")}
        if body.variants == 2:
            raise HTTPException(status_code=400, detail="Same settings again makes one song.")
        return _remake(meta, fields, body, request)

    @app.post("/api/music/{music_id}/restyle")
    def music_restyle(music_id: str, body: RemakeRequest, request: Request) -> Any:
        """Same lyrics, another style: the song's lyrics byte for byte, a new style, a new seed (two with A/B)."""
        meta, ex = _source(music_id)
        caption = (body.caption or "").strip()
        if not caption:
            raise HTTPException(status_code=400, detail="Describe the new style.")
        if not isinstance(ex.get("lyrics"), str) or not ex["lyrics"]:
            raise HTTPException(status_code=409, detail="This song has no stored lyrics.")
        fields = {"title": ex.get("title"), "caption": caption, "lyrics": ex["lyrics"],
                  "instrumental": bool(ex.get("instrumental")) or ex["lyrics"].strip().lower() == "[instrumental]",
                  "language": ex.get("language"), "duration": ex.get("duration"), "steps": ex.get("steps")}
        return _remake(meta, fields, body, request)

    def _group_busy(group_id: str, music_id: str) -> bool:
        """Another take of the group is still queued, being made or coming back from a peer: here, forwarded, or
        in the job log (a forwarded take of an earlier run)."""
        if any(j.get("group_id") == group_id and j["id"] != music_id
               and j.get("status") in {"queued", "writing", "in_progress"} for j in list(jobs.values())):
            return True
        for fj in list(getattr(ctx.forwarder, "jobs", {}).values()):
            if fj.kind == "music" and fj.id != music_id and (fj.extra.get("group_id") == group_id
                                                              or fj.body.get("group_id") == group_id):
                if fj.public_status() in {"queued", "running", "copying"}:
                    return True
        try:
            rows = ctx.job_log.active("music")
        except Exception:
            rows = []
        return any(r.get("id") != music_id and (r.get("request") or {}).get("group_id") == group_id for r in rows)

    @app.post("/api/music/{music_id}/keep")
    def music_keep(music_id: str, request: Request) -> dict:
        """A/B: keep this take and delete the other one of its pair (only that one; the web app confirms first).
        Refused while the other take is still being made."""
        ctx._require_admin(request)
        meta, ex = _source(music_id)
        group_id = ex.get("group_id")
        if not isinstance(group_id, str) or not _GROUP_RE.match(group_id):
            raise HTTPException(status_code=409, detail="This song is not one of two takes.")
        if _group_busy(group_id, music_id):
            raise HTTPException(status_code=409, detail="The other take is still being made.")
        others = ctx.library.select(kind="music", match=lambda m: (m.get("extra") or {}).get("group_id") == group_id
                                    and m.get("id") != music_id and not ctx.origin_denied(m.get("origin")))
        deleted = []
        for other in others:
            try:
                if ctx.library.delete(other["id"]):
                    deleted.append(other["id"])
                    if ctx.store is not None:  # its filings go with it, as with any delete
                        ctx.store.delete_items_for_ref("media", other["id"])
            except ctx.LibraryError:
                continue
        return {"kept": music_id, "deleted": deleted, "group_id": group_id}

    @app.get("/api/music")
    def list_music() -> dict:
        return {"object": "list", "data": [_snapshot(j) for j in reversed(list(jobs.values()))]}

    @app.get("/api/music/{music_id}")
    def get_music(music_id: str) -> dict:
        fj = ctx.forwarder.get(music_id, "music")
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        job = jobs.get(music_id)
        if job is not None:
            return _snapshot(job)
        old = _from_library(music_id) or ctx._job_from_log(music_id, "music")
        if old is None:
            raise HTTPException(status_code=404, detail=f"Song '{music_id}' not found.")
        return old

    @app.get("/api/music/{music_id}/content")
    def music_content(music_id: str) -> Response:
        job = jobs.get(music_id) or _from_library(music_id)
        if job is None or job.get("status") != "completed":
            raise HTTPException(status_code=404, detail="The song is not ready.")
        if job.get("_audio"):
            data, media_type = job["_audio"]
            return Response(content=data, media_type=media_type)
        name = job.get("file") or "song.mp3"
        try:
            path = ctx.library.file_path(music_id, name)
        except ctx.LibraryError:
            path = None
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="The song file is gone.")
        return Response(content=path.read_bytes(), media_type=ctx._lib_media_type(name),
                        headers={"Content-Disposition": f'inline; filename="{name}"'})

    @app.post("/api/music/{music_id}/cancel")
    def cancel_music(music_id: str) -> dict:
        """Stop: answered with the stop state ("stop_requested", or "stop_failed" when the worker refused)."""
        return _stop(music_id)

    def _stop(music_id: str) -> dict:
        if ctx.forwarder.get(music_id, "music") is not None:
            from localmesh.storage.jobs import JobFinished

            try:
                out = ctx.forwarder.stop(music_id)
            except JobFinished as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
            return {**out, "cancelling": out["status"] == "stop_requested"}
        job = jobs.get(music_id)

        def tell_worker() -> Any:  # as in Activity: a song being composed is stopped on the worker too
            mt = ctx._music_tenant()
            return mt.cancel() if mt is not None and job is not None and job.get("status") == "in_progress" else None
        out = ctx._stop_job("music", job, music_id, tell_worker)
        return {**out, "cancelling": out["status"] == "stop_requested"}
