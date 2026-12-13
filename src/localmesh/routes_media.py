"""GPU turns, FLUX, video, images and speech routes (moved out of api.create_app; registered by register(app, ctx))."""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import asyncio
import base64
import os
import secrets
import sys
import threading
import time
import uuid
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response
from localmesh import media_chat
from localmesh.compat import openai_error
from localmesh.runtime.video_crop import (ASPECT_NAMES, QUALITIES, CropError, aspect_ratio, clip_size, first_frame,
                                          open_photo, quality_params)
from localmesh.runtime.media import MediaError, evict_finished, fit_size, parse_multipart
from localmesh.storage.jobs import kind_status
from typing import Any, Optional
from localmesh.api import ImagesRequest, SpeechRequest, VideoRequest, _log  # noqa: F401  (api is loaded: create_app calls register)
from localmesh.storage.jobs import LoggedJob
from localmesh.mesh import forward as fwd_mod


#: how long a resubmitted image request waits for the first one before answering "still running"
REPLAY_WAIT_S = 60.0

#: the 720p pixel budget the model is trained and measured at (704x1280); sides are multiples of 32
VIDEO_PIXELS = 704 * 1280


def video_size(w: int, h: int) -> tuple[int, int]:
    """The asked shape at about 720p (a 4:5 portrait is 832x1024, not stretched to 704x1280)."""
    return clip_size(max(1, w), max(1, h))


def register(app, ctx) -> None:
    @app.get("/api/gpu")
    def gpu_governor_status() -> dict:
        if ctx.gov is None:
            return {"governor": False}
        out = {"governor": True, **ctx.gov.status()}
        out["variant"] = ctx._variant_payload()
        if ctx.gov.janitor is not None:
            out["ollama"] = {"loaded": ctx.gov.janitor.loaded(), "unloaded": ctx.gov.janitor.unloaded[-10:]}
        if ctx.gpu_leases is not None:
            out["leases"] = ctx.gpu_leases.status()
        return out

    def _leases():
        if ctx.gpu_leases is None:
            raise HTTPException(status_code=404, detail="GPU leases need the GPU governor (serve --gpu-governor).")
        return ctx.gpu_leases

    @app.post("/api/gpu/leases")
    def gpu_lease_acquire(body: dict) -> Any:
        """A program outside LocalMesh takes the card: blocks until the governor frees it (up to wait_s)."""
        from localmesh.runtime.gpu_governor import GpuBusy

        try:
            return _leases().acquire(str(body.get("program") or ""), ttl_s=body.get("ttl_s"), wait_s=body.get("wait_s"))
        except GpuBusy as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.post("/api/gpu/leases/{lease_id}/renew")
    def gpu_lease_renew(lease_id: str, body: dict = None) -> dict:
        try:
            return _leases().renew(lease_id, (body or {}).get("ttl_s"))
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown or expired lease.") from None

    @app.delete("/api/gpu/leases/{lease_id}")
    def gpu_lease_release(lease_id: str) -> dict:
        if not _leases().release(lease_id):
            raise HTTPException(status_code=404, detail="Unknown or expired lease.")
        return {"released": True}

    # -- lend the card to another app from the web app (#197): owner only, it stops the chat model ---------
    def _lend(request: Optional[Request]) -> Any:
        ctx._require_owner(request)
        if ctx.gpu_lend is None:
            raise HTTPException(status_code=404, detail="Lending the GPU needs the GPU governor (serve --gpu-governor).")
        return ctx.gpu_lend

    def _lend_payload() -> dict:
        out = {"available": True, **ctx.gpu_lend.status()}
        out["stops"] = ctx.gov.default if ctx.gov is not None else None
        out["stops_label"] = (getattr(ctx.gov.tenants.get(ctx.gov.default), "name", None) or ctx.gov.default) \
            if ctx.gov is not None else None
        return out

    @app.get("/api/gpu/lend")
    def gpu_lend_status(request: Request) -> dict:
        """Who has the card lent, when it comes back, and which LocalMesh jobs wait for it."""
        ctx._require_owner(request)
        if ctx.gpu_lend is None:
            return {"available": False}
        return _lend_payload()

    @app.post("/api/gpu/lend")
    def gpu_lend_start(body: dict, request: Request) -> Any:
        """Lend the card for 30m, 1h, 2h or "until" (taken back by hand, at most 8 h). Returns at once: the lease
        waits in the background for a LocalMesh job that is running (never cut)."""
        from localmesh.runtime.gpu_governor import GpuBusy

        lend = _lend(request)
        program = body.get("program")
        if program is not None and not isinstance(program, str):
            raise HTTPException(status_code=400, detail="program must be text.")
        try:
            lend.start(program or "", str(body.get("duration") or ""))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except GpuBusy as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
        _log.info("GPU lent from the web app: %s", body.get("duration"))
        return JSONResponse(status_code=202, content=_lend_payload())

    @app.post("/api/gpu/lend/extend")
    def gpu_lend_extend(request: Request, body: Optional[dict] = None) -> dict:
        lend = _lend(request)
        try:
            minutes = float((body or {}).get("minutes") or 30)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="minutes must be a number.") from None
        if not 1 <= minutes <= 480:
            raise HTTPException(status_code=400, detail="minutes must be between 1 and 480.")
        try:
            lend.extend(minutes * 60)
        except KeyError:
            raise HTTPException(status_code=404, detail="The GPU is not lent.") from None
        return _lend_payload()

    @app.delete("/api/gpu/lend")
    def gpu_lend_stop(request: Request) -> dict:
        """Take the card back now: the chat model comes back on the next chat (or the governor's next check)."""
        _lend(request).stop()
        return _lend_payload()

    @app.get("/api/gpu/settings")
    def gpu_settings_get(request: Request) -> dict:
        ctx._require_owner(request)
        mins = ctx._load_gpu_settings().get("idle_release_min")
        return {"available": ctx.gov is not None, "idle_release_min": mins if isinstance(mins, int) and mins > 0 else None}

    @app.put("/api/gpu/settings")
    def gpu_settings_put(body: dict, request: Request) -> dict:
        """Release the card after N minutes without chats (null: never, the default)."""
        ctx._require_owner(request)
        if ctx.gov is None:
            raise HTTPException(status_code=404, detail="GPU settings need the GPU governor (serve --gpu-governor).")
        mins = body.get("idle_release_min")
        if mins is not None and (isinstance(mins, bool) or not isinstance(mins, int) or not 1 <= mins <= 1440):
            raise HTTPException(status_code=400, detail="idle_release_min must be null or 1-1440 minutes.")
        data = ctx._load_gpu_settings()
        data["idle_release_min"] = mins
        ctx._save_gpu_settings(data)
        ctx._apply_gpu_settings(data)
        return {"available": True, "idle_release_min": mins}

    @app.post("/api/gpu/variant")
    def gpu_set_variant(body: dict, request: Request = None) -> dict:
        """Which chat model answers API requests for the main one: "main" or "alt" (e.g. the abliterated variant)."""
        ctx._require_admin(request)
        want = str(body.get("default") or "").lower()
        if want not in {"main", "alt"}:
            raise HTTPException(status_code=400, detail='default must be "main" or "alt".')
        if want == "alt" and not ctx.alt_filenames:
            raise HTTPException(status_code=400, detail="No alternate chat model is configured (LOCALMESH_GPU_ALT).")
        ctx.alt_default["on"] = want == "alt"
        _log.info("chat model variant: %s", want)
        return ctx._variant_payload()

    @app.get("/flux/health")
    def flux_health() -> Any:
        if ctx.images is None:
            return JSONResponse(status_code=503, content={"detail": "no image worker configured"})
        h = ctx.images.health()
        if h is None:
            return JSONResponse(status_code=503, content={"detail": "worker not ready"})
        return {**h, "turn": ctx._flux_turn_label(), "governed_by": "localmesh" if ctx.gov is not None else None}

    @app.post("/flux/unload")
    def flux_unload() -> Any:
        if ctx.images is None:
            return JSONResponse(status_code=503, content={"detail": "no image worker configured"})
        r = ctx._httpx.post(f"{ctx.images.url}/unload", headers=ctx.images._headers(), timeout=30.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    @app.post("/flux/generate")
    async def flux_generate(request: Request) -> Any:
        """The worker's /generate. Outside a flux turn: 503 + Retry-After at once while LocalMesh prepares the
        turn in the background (the protocol the worker itself used, so callers' retry loops keep working)."""
        if ctx.images is None:
            return JSONResponse(status_code=503, content={"detail": "no image worker configured"})
        body = await request.body()
        if ctx.gov is not None and "flux" in ctx.gov.tenants and (ctx.gov.holder != "flux" or ctx.gov.switching):
            def prepare() -> None:
                try:
                    with ctx.gov.lease("flux", timeout_s=900):
                        pass  # the turn stays with flux until it has been idle for a while
                except Exception as exc:
                    print(f"[LocalMesh GPU] flux turn not prepared: {exc}", file=sys.stderr)
            if not ctx.gov.waiting.get("flux"):
                threading.Thread(target=prepare, daemon=True).start()
            return JSONResponse(status_code=503, content={"detail": "LLM server turn in progress, retry later"},
                                headers={"Retry-After": "20", "X-Turn-Wait": "preparing"})

        def forward() -> ctx._httpx.Response:
            with ctx._flux_lease():
                return ctx._httpx.post(f"{ctx.images.url}/generate", content=body, headers={**ctx.images._headers(),
                                   "Content-Type": "application/json"}, timeout=600.0)
        try:
            r = await asyncio.to_thread(forward)
        except ctx._gg.GpuBusy as exc:
            return JSONResponse(status_code=503, content={"detail": str(exc)}, headers={"Retry-After": "30"})
        except ctx._httpx.HTTPError as exc:
            return JSONResponse(status_code=503, content={"detail": f"image worker unreachable: {exc}"})
        headers = {k: v for k, v in r.headers.items() if k.lower() in {"retry-after", "x-turn-wait"}}
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers=headers)

    def _run_video_in_chat(job: dict, body: dict) -> None:
        """The clip, then its result (or why there is none) in the chat it was asked from."""
        ctx._run_video(job, body)
        if job["status"] == "completed":
            media_chat.done(ctx.store, job.get("session_id"), "video", job["prompt"], [job.get("library_id")])
        else:
            media_chat.failed(ctx.store, job.get("session_id"), "video", (job.get("error") or {}).get("message"),
                              cancelled=job["status"] == "cancelled")

    def _from_job_log(job_id: str, kind: str) -> Optional[dict]:
        """A job of an earlier run that is not in memory (interrupted, failed, stopped): its last known state."""
        row = ctx.job_log.get(job_id)
        if row is None or row["kind"] != kind:
            return None
        lib = (row.get("result") or {}).get("library_ids") or []
        return {"id": job_id, "object": kind, "status": kind_status(kind, row["state"], row.get("phase") or ""),
                "created_at": int(row["created_at"]),
                "prompt": (row.get("request") or {}).get("prompt") or row.get("title"),
                "session_id": row.get("session_id"), "library_id": lib[0] if lib else None,
                "error": {"message": row["error"]} if row.get("error") else None}

    ctx._job_from_log = _from_job_log

    def _video_lookup(video_id: str) -> Optional[dict]:
        fj = ctx.forwarder.get(video_id, "video")  # made on another node (#151)
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        job = ctx.video_jobs.get(video_id)
        if job is not None:
            return ctx._video_snapshot(job)
        return ctx._video_from_library(video_id) or _from_job_log(video_id, "video")

    @app.post("/v1/videos")
    def create_video(req: VideoRequest, request: Request) -> Any:
        """A clip from a prompt (and optionally a first image), rendered when LocalMesh gives video the GPU.
        Asynchronous like OpenAI's video API: poll GET /v1/videos/{id}, download /v1/videos/{id}/content.
        An Idempotency-Key (header or `idempotency_key`) sent again answers with the job it started."""
        ctx._drop_session(req, request)
        key = ctx._idem_key(request, req.model_extra)
        hop = fwd_mod.is_hop(request)
        return ctx._idempotent("video", key, _video_lookup, lambda: _create_video(req, hop=hop),
                               ctx._body_hash(req))

    def _video_error(msg: str, status: int = 400) -> JSONResponse:
        return JSONResponse(status_code=status, content=openai_error(msg, status=status))

    def _video_max_seconds() -> int:
        # 720p clips longer than ~5 s run out of memory on a 24 GB card (measured on gpu-node, 2026-12-05: 8 s and 10 s
        # failed at the first denoising step), so the default ceiling is 5 s; a bigger GPU can raise it
        return max(1, min(10, int(os.environ.get("LOCALMESH_VIDEO_MAX_SECONDS") or 5)))

    def _reference_bytes(req: VideoRequest) -> tuple[Optional[bytes], Optional[str]]:
        """The photo a clip starts from (raw bytes) and the Library image it came from, if any (#155). At most one
        source: a photo sent inline, a Library image, or a photo kept for an earlier clip."""
        sources = [x for x in (req.input_reference_base64, req.input_reference_library_id, req.input_reference_id) if x]
        if len(sources) > 1:
            raise CropError("Send one reference: input_reference_base64, input_reference_library_id or input_reference_id.")
        if req.input_reference_base64:
            raw = req.input_reference_base64
            if raw.startswith("data:") and "," in raw:
                raw = raw.split(",", 1)[1]  # a data URL as the browser gives it
            try:
                return base64.b64decode("".join(raw.split()), validate=True), None  # line-wrapped Base64 too
            except (ValueError, TypeError):
                raise CropError("input_reference_base64 is not valid Base64.") from None
        if req.input_reference_library_id:
            lib_id = req.input_reference_library_id
            try:
                meta = ctx.library.get(lib_id)
                if meta is None or meta.get("kind") != "image" or (ctx.request_origin() and ctx.origin_denied(meta.get("origin"))):
                    raise ctx.LibraryError("missing")
                return ctx.library.file_path(lib_id, "image.png").read_bytes(), lib_id
            except (ctx.LibraryError, OSError):
                raise CropError("No such image in the library.") from None
        if req.input_reference_id:
            source = (req.model_extra or {}).get("source_library_id")
            return ctx.video_refs.get(req.input_reference_id), source if isinstance(source, str) else None
        return None, None

    def _video_plan(req: VideoRequest) -> Any:
        """The effective parameters of a clip (#155), or the 400 that refuses it: format, crop applied to the
        photo, quality as steps and size, an effective seed (so Retry and "same settings again" give the same clip).
        Nothing here needs the GPU, so bad input is refused before anything is queued."""
        try:
            steps, native, quality = quality_params(req.quality)
            aspect = (req.aspect or "").strip().lower() or None
            if aspect == "original":
                aspect = "source"
            if aspect is not None and aspect not in ASPECT_NAMES:
                raise CropError("aspect must be 16:9, 9:16, 1:1 or source.")
            if req.crop is not None and aspect is None:
                raise CropError("A crop needs its format (aspect).")
            data, source_library_id = _reference_bytes(req)
            if data is None and req.crop is not None:
                raise CropError("A crop needs a photo.")
            if data is None and aspect == "source":
                raise CropError("The photo's own format needs a photo.")
            if data is not None and len(data) > 12 * 1024 * 1024:
                raise CropError("The photo is larger than 12 MB.")
            frame: Optional[bytes] = data
            applied: dict = {}
            if data is not None and aspect is not None:
                frame, applied = first_frame(data, aspect, req.crop)  # the part of the photo the preview showed
            elif data is not None:
                open_photo(data)  # a reference that is not an image is refused here, not by the GPU worker
        except CropError as exc:
            return _video_error(str(exc))
        if applied:
            width, height = clip_size(applied["crop_px"][0], applied["crop_px"][1], native)
        elif aspect is not None:
            r = aspect_ratio(aspect)
            assert r is not None
            width, height = clip_size(r, 1, native)
        elif req.size:
            try:
                w, h = (int(x) for x in req.size.lower().split("x"))
                if w <= 0 or h <= 0:
                    raise ValueError
            except ValueError:
                return _video_error("size must look like 1280x720.")
            width, height = clip_size(w, h, native)
        else:
            width, height = (native[1], native[0])  # the model's native landscape size
        ref_id: Optional[str] = None
        if data is not None:
            try:
                ref_id = ctx.video_refs.put(data)
            except OSError:
                ref_id = None  # not kept: the clip is still made, without Retry
        seed = req.seed if req.seed is not None else secrets.randbelow(2**31)
        negative = (req.model_extra or {}).get("negative_prompt")
        negative = negative.strip()[:2000] if isinstance(negative, str) and negative.strip() else None
        settings = {"prompt": req.prompt, "aspect": aspect, "crop": applied.get("crop"), "seconds": None,
                    "quality": quality, "steps": steps, "seed": seed, "size": f"{width}x{height}",
                    "model": "wan2.2-ti2v-5b", "input_reference_id": ref_id, "source_library_id": source_library_id}
        if negative:
            settings["negative_prompt"] = negative
        return {"width": width, "height": height, "steps": steps, "seed": seed, "negative": negative,
                "frame_b64": base64.b64encode(frame).decode() if frame is not None else None,
                "had_reference": data is not None, "ref_id": ref_id, "settings": settings}

    def _stored_video_request(req: VideoRequest, plan: dict, secs: Any, session_id: Any) -> dict:
        """What Retry sends again: the request as asked, with the effective seed and crop and the kept photo."""
        st = plan["settings"]
        stored = {"prompt": req.prompt, "seconds": secs, "size": req.size, "quality": req.quality, "seed": plan["seed"],
                  "session_id": session_id}
        if st["aspect"]:
            stored["aspect"] = st["aspect"]
        if st["crop"]:
            stored["crop"] = st["crop"]
        if plan["ref_id"]:
            stored["input_reference_id"] = plan["ref_id"]
            if st["source_library_id"]:
                stored["source_library_id"] = st["source_library_id"]
        if plan["negative"]:
            stored["negative_prompt"] = plan["negative"]
        return stored

    def _create_video(req: VideoRequest, hop: bool = False) -> Any:
        session_id = (req.model_extra or {}).get("session_id")
        plan = _video_plan(req)
        if not isinstance(plan, dict):
            return plan
        retryable = not plan["had_reference"] or bool(plan["ref_id"])
        reason = "" if retryable else "The first image is not kept: start it again from the chat."
        # an allowed GPU node makes it (#151): the request as asked goes there, with the photo already cropped and
        # the size it gives; its own limits apply
        stored = _stored_video_request(req, plan, req.seconds, session_id)
        fields = {k: v for k, v in req.model_dump().items()
                  if k not in ("aspect", "crop", "input_reference_library_id", "input_reference_id", "source_library_id")}
        fields.update(seed=plan["seed"], negative_prompt=plan["negative"], input_reference_base64=plan["frame_b64"])
        if plan["settings"]["aspect"] or plan["had_reference"]:
            fields["size"] = f"{plan['width']}x{plan['height']}"
        fj, refused, notice = fwd_mod.route(
            ctx.forwarder, "video", hop=hop, fields=fields,
            session_id=session_id, prompt=req.prompt, stored=stored, retryable=retryable,
            not_retryable_reason=reason, in_retry=ctx._in_retry(), project_id=media_chat.project_of(req))
        if refused is not None:
            return refused
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        out = _create_video_here(req, plan)
        if notice and isinstance(out, dict):
            out["localmesh_route_notice"] = notice  # "there, else here": made here, and the answer says so
        return out

    def _create_video_here(req: VideoRequest, plan: dict) -> Any:
        if ctx._video_tenant() is None:
            return _video_error("Video is not set up on this node (serve --gpu-governor with LOCALMESH_VIDEO_PYTHON and "
                                "LOCALMESH_VIDEO_MODEL).", status=404)
        max_secs = _video_max_seconds()
        try:
            secs = int(str(req.seconds).strip() or 5)
        except ValueError:
            return _video_error(f"seconds must be a number from 1 to {max_secs}.")
        if not 1 <= secs <= max_secs:
            return _video_error(
                f"Clips can last 1 to {max_secs} seconds on this node (longer 720p clips do not fit in its GPU memory).")
        width, height, steps = plan["width"], plan["height"], plan["steps"]
        body = {"prompt": req.prompt, "width": width, "height": height, "num_frames": 24 * secs + 1, "steps": steps,
                "seed": plan["seed"], "image_base64": plan["frame_b64"]}
        if plan["negative"]:
            # what the clip must not show, as its own list (the model follows it far better than "no X" in the prompt)
            from localmesh.runtime.video_worker import NEGATIVE

            body["negative_prompt"] = f"{plan['negative']}, {NEGATIVE}"  # on top of the usual quality list
        settings = {**plan["settings"], "seconds": secs}
        job = {"id": f"video_{uuid.uuid4().hex[:20]}", "object": "video", "model": "wan2.2-ti2v-5b", "status": "queued",
               "progress": 0, "created_at": int(time.time()), "seconds": str(secs), "size": f"{width}x{height}",
               "prompt": req.prompt, "error": None, "session_id": (req.model_extra or {}).get("session_id"),
               "settings": settings}
        retryable = not plan["had_reference"] or bool(plan["ref_id"])
        stored = _stored_video_request(req, plan, secs, job["session_id"])
        job = ctx._track_job("video", job, stored, bucket=f"{width}x{height}/{secs}s/{steps}steps",
                             retryable=retryable,
                             not_retryable_reason="" if retryable else "The first image is not kept: start it again from the chat.")
        if not ctx._in_retry():  # a retry: the request is already in its chat
            # a new chat is created here, in the project it was asked from (#152)
            media_chat.start(ctx.store, job["session_id"], "video", req.prompt, media_chat.project_of(req))
        with ctx._video_lock:
            ctx.video_jobs[job["id"]] = job
            evict_finished(ctx.video_jobs, 100)
        threading.Thread(target=_run_video_in_chat, args=(job, body), daemon=True).start()
        return ctx._video_snapshot(job)

    def _video_hidden(video_id: str) -> bool:
        """Another node (a peer-scope token) sees only the videos it started here (#151)."""
        if not ctx.request_origin():
            return False
        job = ctx.video_jobs.get(video_id)
        if job is not None:
            return ctx.origin_denied(getattr(job, "_origin", None))
        if ctx.forwarder.get(video_id) is not None:
            return True
        try:
            meta = ctx.library.get(video_id)
        except ctx.LibraryError:
            meta = None
        if meta is not None:
            return ctx.origin_denied(meta.get("origin"))
        row = ctx.job_log.get(video_id)
        return row is None or ctx.origin_denied(row.get("origin"))

    @app.get("/v1/videos")
    def list_videos() -> dict:
        return {"object": "list", "data": [ctx._video_snapshot(j) for j in reversed(list(ctx.video_jobs.values()))
                                           if not _video_hidden(str(j.get("id")))]}

    @app.get("/v1/videos/{video_id}")
    def get_video(video_id: str) -> Any:
        if _video_hidden(video_id):
            return JSONResponse(status_code=404, content=openai_error(f"Video '{video_id}' not found.", status=404))
        fj = ctx.forwarder.get(video_id, "video")
        if fj is not None:
            return ctx.forwarder.kind_snapshot(fj)
        job = ctx.video_jobs.get(video_id)
        if job is None:
            old = ctx._video_from_library(video_id) or _from_job_log(video_id, "video")
            if old is not None:
                return old
            return JSONResponse(status_code=404, content=openai_error(f"Video '{video_id}' not found.", status=404))
        return ctx._video_snapshot(job)

    @app.get("/v1/videos/{video_id}/content")
    def video_content(video_id: str) -> Any:
        if _video_hidden(video_id):
            return JSONResponse(status_code=404, content=openai_error("The video is not ready.", status=404))
        job = ctx.video_jobs.get(video_id) or ctx._video_from_library(video_id)
        path = ctx.video_dir / f"{video_id}.mp4"
        if job is not None and job.get("library_id"):
            try:
                path = ctx.library.file_path(video_id, "video.mp4")
            except ctx.LibraryError:
                pass
        if job is None or job["status"] != "completed" or not path.is_file():
            return JSONResponse(status_code=404, content=openai_error("The video is not ready.", status=404))
        return Response(content=path.read_bytes(), media_type="video/mp4",
                        headers={"Content-Disposition": f'attachment; filename="{video_id}.mp4"'})

    @app.get("/api/media")
    def media_status() -> dict:
        out: dict[str, Any] = {"images": None, "speech": None}
        if ctx.images is not None:
            h = ctx.images.health()
            out["images"] = {"url": ctx.images.url, "reachable": h is not None, "busy": bool(h and h.get("busy")),
                             "turn": (h or {}).get("turn"), "last_error": ctx.images.last_error}
        if ctx.speech is not None:
            out["speech"] = ctx.speech.status()
        if ctx.whisper is not None and ctx.whisper.installed():  # dictation also uses the local Whisper
            out["speech"] = {**(out["speech"] or {}), "transcription": ctx.whisper.model_id}
        # what the photo-to-clip sheet offers (#155): the formats, the qualities and the longest clip this GPU can make
        out["video"] = {"model": "wan2.2-ti2v-5b", "max_seconds": _video_max_seconds(), "aspects": list(ASPECT_NAMES),
                        "qualities": {q: {"steps": v["steps"], "size": "x".join(map(str, v["native"][::-1]))}
                                      for q, v in QUALITIES.items()}} if ctx._video_tenant() is not None else None
        mt = ctx._music_tenant()
        out["music"] = {"model": mt.model} if mt is not None else None
        from localmesh.routes_voice import voice_status

        out["voice"] = voice_status(ctx)  # the voice mode: transcription + a voice (Piper or the speech server)
        return out

    def _image_result(job: dict, lib_ids: list, error: Optional[str]) -> None:
        """The images made (the ones made before a failure or a Stop count), or why there are none, in the chat."""
        if lib_ids or job["status"] == "completed":
            media_chat.done(ctx.store, job.get("session_id"), "image", job["prompt"], lib_ids)
        else:
            media_chat.failed(ctx.store, job.get("session_id"), "image", error, cancelled=job["status"] == "cancelled")

    def _start_images(req: ImagesRequest) -> Any:
        """Validate and register an image job: (job, width, height, steps), or the error response."""
        if ctx.images is None:
            return JSONResponse(status_code=404, content=openai_error(
                "No image worker is configured on this node (serve --image-worker URL).", status=404))
        try:
            width, height = fit_size(req.size)
        except MediaError as exc:
            return ctx._media_error(exc)
        steps = req.steps or {"low": 10, "high": 28, "hd": 28}.get((req.quality or "").lower(), 18)
        session_id = (req.model_extra or {}).get("session_id")
        job: dict[str, Any] = {"id": f"img_{uuid.uuid4().hex[:16]}", "kind": "image", "status": "running", "prompt": req.prompt,
               "created_at": int(time.time()), "n": req.n, "done": 0, "session_id": session_id,
               "library_ids": [], "_cancel": threading.Event()}
        # what Retry sends again after a restart (reference images are not kept: no Retry for those)
        stored = {"prompt": req.prompt, "n": req.n, "size": req.size, "quality": req.quality, "seed": req.seed,
                  "steps": req.steps, "guidance_scale": req.guidance_scale, "session_id": session_id}
        job = ctx._track_job("image", job, stored, bucket=f"{width}x{height}/{steps}steps/n{req.n}",
                             retryable=not req.reference_images_base64,
                             not_retryable_reason="The reference images are not kept: start it again from the chat."
                             if req.reference_images_base64 else "")
        ctx.image_jobs[job["id"]] = job
        if not ctx._in_retry():  # a retry: the request is already in its chat
            # a first request in a new chat creates it, in the project it was asked from (#152)
            media_chat.start(ctx.store, session_id, "image", req.prompt, media_chat.project_of(req))
        evict_finished(ctx.image_jobs, 50)
        return job, width, height, steps

    def _render_images(job: dict, req: ImagesRequest, width: int, height: int, steps: int) -> Any:
        """The images of a registered job, one GPU turn each; the answer of /v1/images/generations."""
        data = []
        session_id = job.get("session_id")
        lib_ids: list[str] = job["library_ids"]
        for i in range(req.n):
            t0 = time.perf_counter()
            if job["_cancel"].is_set():  # Stop in Activity: the images already made stay
                job["status"] = "cancelled"
                break
            phase = job.phase if isinstance(job, LoggedJob) else None
            try:
                with ctx._flux_lease(job["_cancel"], phase):
                    timed = ctx._with_phases(ctx.images.generate, phase)
                    if phase is not None and not timed:  # a worker that does not time itself: generate starts now
                        phase("generate", "")
                    out = ctx.images.generate(req.prompt, width=width, height=height, steps=steps,
                                          guidance=req.guidance_scale if req.guidance_scale is not None else 3.5,
                                          seed=None if req.seed is None else req.seed + i,
                                          references_b64=req.reference_images_base64,
                                          **timed)
            except ctx._gg.GpuBusy as exc:
                if job["_cancel"].is_set():
                    job["status"] = "cancelled"
                    break
                job.update(status="failed", error=str(exc))
                _image_result(job, lib_ids, str(exc))
                return ctx._media_error(MediaError(503, str(exc), retry_after_s=60))
            except MediaError as exc:
                job.update(status="failed", error=exc.message)
                ctx._record_media("flux", "image", t0, error=exc.message)
                _image_result(job, lib_ids, exc.message)
                return ctx._media_error(exc)
            except Exception as exc:  # anything else: the job must not stay "running" nor the chat unanswered
                reason = f"{type(exc).__name__}: {exc}"[:300]
                job.update(status="failed", error=reason)
                _image_result(job, lib_ids, reason)
                raise
            ctx._record_media("flux", "image", t0, wait_ms=max(0.0, out["waited_s"]) * 1000)
            b64 = base64.b64encode(out["png"]).decode("ascii")
            item: dict[str, Any] = {"revised_prompt": None}
            if phase is not None:
                phase("save", "")
            stored = ctx._library_add("image", req.prompt, {"image.png": out["png"]}, session_id=session_id,
                                  origin=getattr(job, "_origin", None), extra={"width": width, "height": height, "steps": steps})
            if stored is not None:
                item["localmesh_library_id"] = stored["id"]  # kept: the client can show it again after a reload
                lib_ids.append(stored["id"])
            job["done"] = i + 1
            if (req.response_format or "b64_json") == "url":
                item["url"] = f"data:image/png;base64,{b64}"  # no file hosting here: a data URL
            else:
                item["b64_json"] = b64
            data.append(item)
        if job["status"] != "cancelled":
            job["status"] = "completed"
        _image_result(job, lib_ids, None)
        if job["status"] == "cancelled" and not data:
            return JSONResponse(status_code=499, content=openai_error("The image was cancelled.", status=499))
        return {"created": int(time.time()), "data": data, "size": f"{width}x{height}", "output_format": "png"}

    def _start_images_once(req: ImagesRequest, key: Optional[str]) -> tuple[Optional[str], Any]:
        """(the job an earlier submit with this key started, None) or (None, what _start_images gave)."""
        if not key:
            return None, _start_images(req)
        body_hash = ctx._body_hash(req)
        prev = ctx._idem_reserve("image", key, body_hash)
        if prev is not None:
            return prev, None
        job_id: Optional[str] = None
        try:
            started = _start_images(req)
            if isinstance(started, tuple):
                job_id = started[0]["id"]
            return None, started
        finally:
            ctx._idem_settle("image", key, job_id, body_hash)

    def _image_replay(job_id: str, req: ImagesRequest) -> Any:
        """A second submit with the same key: the first job's images (waiting for it while it still runs)."""
        job = ctx.image_jobs.get(job_id)
        deadline = time.monotonic() + REPLAY_WAIT_S  # a reconnect waits a little, not the whole render
        while job is not None and job.get("status") == "running" and time.monotonic() < deadline:
            time.sleep(0.5)
        if job is not None:
            state, ids, error = job.get("status"), list(job.get("library_ids") or []), job.get("error")
        else:
            row = ctx.job_log.get(job_id)
            if row is None:
                return JSONResponse(status_code=404, content=openai_error("That request is no longer known.", status=404))
            state, ids, error = row["state"], (row.get("result") or {}).get("library_ids") or [], row.get("error")
        if state == "running":
            return JSONResponse(status_code=409, content={**openai_error(
                f"The first request is still running (job {job_id}): its images will be in the library.", status=409),
                "localmesh_job_id": job_id})
        if state == "interrupted":
            return JSONResponse(status_code=409, content=openai_error(
                "This request was interrupted by a restart: use Retry in Activity.", status=409))
        data = []
        for lib_id in ids:
            try:
                png = ctx.library.file_path(lib_id, "image.png").read_bytes()
            except (ctx.LibraryError, OSError):
                continue
            b64 = base64.b64encode(png).decode("ascii")
            item: dict[str, Any] = {"revised_prompt": None, "localmesh_library_id": lib_id}
            if (req.response_format or "b64_json") == "url":
                item["url"] = f"data:image/png;base64,{b64}"
            else:
                item["b64_json"] = b64
            data.append(item)
        if not data:
            if state == "cancelled":
                return JSONResponse(status_code=499, content=openai_error("The image was cancelled.", status=499))
            return JSONResponse(status_code=502, content=openai_error(str(error or "No image was made."), status=502))
        try:
            w, h = fit_size(req.size)
        except MediaError:
            w, h = 0, 0
        return {"created": int(time.time()), "data": data, "size": f"{w}x{h}", "output_format": "png",
                "localmesh_job_id": job_id, "idempotent_replay": True}

    def _forward_images(req: ImagesRequest, key: Optional[str], hop: bool, wait: bool = True) -> tuple[Any, Optional[str]]:
        """Images on an allowed GPU node (#151): (the answer, None), or (None, notice) to make them here."""
        d = ctx.forwarder.decide("image", hop=hop, fetch=True)
        if d.action == "local":
            return None, d.notice
        if d.action == "refuse":
            return ctx.forwarder.refusal_response(d), None
        session_id = (req.model_extra or {}).get("session_id")
        stored = {"prompt": req.prompt, "n": req.n, "size": req.size, "quality": req.quality, "seed": req.seed,
                  "steps": req.steps, "guidance_scale": req.guidance_scale, "session_id": session_id}
        body_hash = ctx._body_hash(req)
        replay = False
        # the key is reserved under the lock; the peer is asked outside it (a slow node never holds other submits)
        prev = ctx._idem_reserve("image", key, body_hash) if key else None
        if prev is None:
            started_id: Optional[str] = None
            try:
                fj, resp = ctx.forwarder.start(
                    "image", d, req.model_dump(), session_id=session_id, prompt=req.prompt, stored=stored,
                    retryable=not req.reference_images_base64,
                    not_retryable_reason="The reference images are not kept: start it again from the chat."
                    if req.reference_images_base64 else "", in_retry=ctx._in_retry(),
                    project_id=media_chat.project_of(req))
                if isinstance(resp, fwd_mod.Decision):
                    return None, resp.notice
                if resp is not None:
                    return resp, None
                assert fj is not None
                job_id = started_id = fj.id
            finally:
                if key:
                    ctx._idem_settle("image", key, started_id, body_hash)
        else:
            job_id, replay = prev, True
        if not wait:
            return {"id": job_id, "idempotent_replay": replay, "forwarded": True}, None
        fj = ctx.forwarder.get(job_id, "image")
        if fj is not None:
            fj.done.wait(900.0)  # as long as a local image may wait for its GPU turn
        out = _image_replay(job_id, req)
        if isinstance(out, dict):
            out["idempotent_replay"] = replay
            if fj is not None:
                out["localmesh_node"] = fj.peer
        return out, None

    def _images_in_background(req: ImagesRequest, key: Optional[str]) -> Any:
        """The job, answered at once and drawn in the background: what a node forwarding images here uses
        (X-LocalMesh-Async: 1), and Retry. Followed with GET /api/jobs/image/{id}."""
        prev, started = _start_images_once(req, key)
        if prev is not None:
            row = ctx.job_log.get(prev) or {}
            return {"id": prev, "idempotent_replay": True, "status": row.get("state")}
        if not isinstance(started, tuple):
            return started
        job, width, height, steps = started
        threading.Thread(target=_render_images, args=(job, req, width, height, steps), daemon=True,
                         name="image-background").start()
        return {k: v for k, v in job.items() if not k.startswith("_")}

    @app.post("/v1/images/generations")
    def images_generations(req: ImagesRequest, request: Request) -> Any:
        """OpenAI image generation on the FLUX worker. Waits while the GPU changes hands (up to 15 min). The same
        Idempotency-Key sent again (a reconnect) answers with the first request's images, never a second render.
        With an allowed GPU node for images (#151) they are made there and copied here."""
        ctx._drop_session(req, request)
        key = ctx._idem_key(request, req.model_extra)
        if request.headers.get("x-localmesh-async") == "1":
            return _images_in_background(req, key)
        forwarded, notice = _forward_images(req, key, fwd_mod.is_hop(request))
        if forwarded is not None:
            return forwarded
        prev, started = _start_images_once(req, key)
        if prev is not None:
            return _image_replay(prev, req)
        if not isinstance(started, tuple):
            return started
        job, width, height, steps = started
        out = _render_images(job, req, width, height, steps)
        if notice and isinstance(out, dict):
            out["localmesh_route_notice"] = notice  # "there, else here": made here, and the answer says so
        return out

    def _submit_images(stored: dict) -> Any:
        """Retry: the same request through the same steps, rendered in the background (nobody waits on HTTP)."""
        req = ImagesRequest(**stored)
        forwarded, _notice = _forward_images(req, ctx._idem_key(None, req.model_extra), False, wait=False)
        if forwarded is not None:
            return forwarded
        prev, started = _start_images_once(req, ctx._idem_key(None, req.model_extra))
        if prev is not None:
            return {"id": prev, "idempotent_replay": True}
        if not isinstance(started, tuple):
            return started
        job, width, height, steps = started
        threading.Thread(target=_render_images, args=(job, req, width, height, steps), daemon=True,
                         name="image-retry").start()
        return {k: v for k, v in job.items() if not k.startswith("_")}

    def _submit_video(stored: dict) -> Any:
        req = VideoRequest(**stored)
        return ctx._idempotent("video", ctx._idem_key(None, req.model_extra), _video_lookup, lambda: _create_video(req),
                               ctx._body_hash(req))

    ctx.job_submitters.update(image=_submit_images, video=_submit_video)

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request) -> Any:
        """OpenAI speech-to-text: the local Whisper when installed (json/text answers), else Speaches."""
        from localmesh.routes_voice import local_transcription

        local = local_transcription(ctx)
        if ctx.speech is None and not local:
            return JSONResponse(status_code=404, content=openai_error(
                "No speech server is configured on this node (serve --speech-url URL).", status=404))
        body = await request.body()
        if len(body) > 50 * 1024 * 1024:
            return JSONResponse(status_code=413, content=openai_error("Audio larger than 50 MB.", status=413))
        t0 = time.perf_counter()
        try:
            fields, files = parse_multipart(body, request.headers.get("content-type", ""))
            audio = next((f for f in files if f[0] == "file"), None)
            if audio is None:
                raise MediaError(400, "Missing the 'file' field with the audio.")
            fmt = (fields.get("response_format") or "json").lower()
            model = fields.get("model") or ""
            # a request naming another Speaches model, or wanting segments/subtitles, still goes to Speaches
            if local and fmt in ("json", "text") and ("/" not in model or ctx.speech is None):
                text = await asyncio.to_thread(ctx.whisper.transcribe, audio[3], language=fields.get("language") or None,
                                               prompt=fields.get("prompt") or "")
                ctx._record_media(ctx.whisper.model_id, "transcription", t0)
                if fmt == "text":
                    return Response(content=text, media_type="text/plain; charset=utf-8")
                return {"text": text}
            if ctx.speech is None:
                raise MediaError(400, f"response_format '{fmt}' needs a speech server (only json and text locally).")
            resp = await asyncio.to_thread(ctx.speech.transcribe, audio[3], audio[1], audio[2], fields)
        except MediaError as exc:
            return ctx._media_error(exc)
        except Exception as exc:  # the local Whisper
            return ctx._media_error(MediaError(503, f"transcription: {exc}"))
        ctx._record_media(fields.get("model") or "whisper", "transcription", t0,
                      error="" if resp.status_code < 400 else f"HTTP {resp.status_code}")
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))

    @app.post("/v1/audio/speech")
    def audio_speech(req: SpeechRequest) -> Any:
        """OpenAI text-to-speech: a local Piper voice when one fits, else Speaches (Kokoro on the CPU)."""
        t0 = time.perf_counter()
        body = req.model_dump(exclude_none=True)
        # a local Piper voice answers when the caller names one, or names a language it has a voice for, and takes
        # WAV (the voice mode of another node, the web app's read-aloud): 0.1-0.5 s instead of seconds
        language = str(body.pop("language", "") or "")
        if ctx.piper_tts is not None and (req.response_format or "").lower() == "wav":
            installed = ctx.piper_tts.voices()
            voice = req.voice if req.voice in installed else (ctx.piper_tts.voice_for(language) if language else None)
            if voice:
                try:
                    wav = ctx.piper_tts.synthesize(req.input, voice)
                    ctx._record_media(voice, "speech", t0)
                    return Response(content=wav, media_type="audio/wav")
                except Exception as exc:  # fall back to the speech server
                    _log.warning("Piper voice %s failed: %s", voice, exc)
        if ctx.speech is None:
            return JSONResponse(status_code=404, content=openai_error(
                "No speech server is configured on this node (serve --speech-url URL).", status=404))
        try:
            resp = ctx.speech.speech(body)
        except MediaError as exc:
            return ctx._media_error(exc)
        ctx._record_media(req.model or "tts", "speech", t0, error="" if resp.status_code < 400 else f"HTTP {resp.status_code}")
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "audio/mpeg"))
