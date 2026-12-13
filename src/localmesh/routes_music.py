"""Music: songs and instrumentals with ACE-Step 1.5 in LocalMesh's music worker (registered by register(app, ctx)).

A request is plain words ("a summer pop song in Italian about the sea"). The chat model turns it into what the
music model needs (an English style caption, lyrics with [Verse]/[Chorus] tags, the language, a length and a
tempo), then the song is composed in a governed GPU turn and kept in the media library. Asynchronous like
/v1/videos: POST /api/music, poll GET /api/music/{id}, download GET /api/music/{id}/content.
"""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import json
import logging
import re
import threading
import time
import uuid
from typing import Any, Optional

from fastapi import HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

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
    lyrics: Optional[str] = Field(default=None, max_length=4096)
    instrumental: Optional[bool] = None
    language: Optional[str] = Field(default=None, max_length=8)
    duration: Optional[float] = None
    bpm: Optional[int] = None
    seed: Optional[int] = None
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
    title = str(plan.get("title") or req.prompt or caption).strip()[:120]
    return {"title": title, "caption": caption, "lyrics": lyrics.strip()[:4096], "instrumental": bool(instrumental),
            "language": language, "duration": max(10.0, min(float(MAX_SECONDS), duration)), "bpm": bpm}


def register(app, ctx) -> None:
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
                job.set_bucket(f"{int(round(song['duration'] / 30) * 30)}s/{'instrumental' if song['instrumental'] else 'sung'}")
            if cancel.is_set():
                raise _gg.GpuBusy("cancelled")
            job["status"] = "queued"
            body = {k: song[k] for k in ("caption", "lyrics", "language", "duration", "bpm", "instrumental")}
            body["seed"] = req.seed
            with ctx.gov.lease("music", timeout_s=3600, cancel=cancel, on_phase=phase):
                if cancel.is_set():
                    raise _gg.GpuBusy("cancelled")
                job["status"] = "in_progress"
                job["_t_render"] = time.perf_counter()
                ctx.job_log.set_worker(job["id"], getattr(getattr(mt, "proc", None), "pid", None))  # LocalMesh started it
                timed = ctx._with_phases(mt.generate_song, phase)
                if phase is not None and not timed:  # a worker that does not time itself: generate starts now
                    phase("generate", "")
                data, media_type = mt.generate_song(body, **timed)
            if cancel.is_set():
                raise _gg.GpuBusy("cancelled")
            if phase is not None:
                phase("save", "")
            name = "song.mp3" if media_type == "audio/mpeg" else "song.flac"
            stored = ctx._library_add("music", job["prompt"] or song["title"], {name: data}, item_id=job["id"],
                                      session_id=job.get("session_id"), origin=getattr(job, "_origin", None),
                                      extra={k: song[k] for k in ("title", "caption", "lyrics", "language", "duration",
                                                                  "notice") if k in song})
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
                **{k: ex.get(k) for k in ("title", "caption", "lyrics", "language", "duration", "notice")}}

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
        session_id = req.session_id or (req.model_extra or {}).get("session_id")
        stored = req.model_dump(include={"prompt", "caption", "lyrics", "instrumental", "language", "duration", "bpm",
                                         "seed"}, exclude_none=True)
        stored["session_id"] = session_id
        # an allowed GPU node composes it (#151): the request goes there, the song comes back here
        fj, refused, notice = fwd_mod.route(ctx.forwarder, "music", hop=hop, fields=req.model_dump(),
                                            session_id=session_id, prompt=req.prompt.strip() or req.caption or "",
                                            stored=stored, in_retry=ctx._in_retry(),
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
               "_cancel": threading.Event()}
        # what Retry sends again after a restart: the request's own fields (all of them are shown in the UI)
        stored = req.model_dump(include={"prompt", "caption", "lyrics", "instrumental", "language", "duration", "bpm",
                                         "seed"}, exclude_none=True)
        stored["session_id"] = job["session_id"]
        job = ctx._track_job("music", job, stored)
        # the chat exists before the job: a first request in a new chat creates it (with the request in it)
        if not ctx._in_retry():  # a retry: the request is already in its chat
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
