"""LocalMesh's video worker: Wan 2.2 TI2V-5B (diffusers) behind a tiny HTTP API.

It runs in its own Python environment (torch + diffusers, see docs) and only while LocalMesh's GPU governor
gives it the card: LocalMesh starts it, it loads the model and takes the shared GPU lock, renders the clips it
is asked for, and exits on /unload so every byte of VRAM goes back. It imports nothing from LocalMesh.

    python video_worker.py --model <Wan2.2-TI2V-5B-Diffusers dir> --port 11437 [--lock C:\\...\\gpu.lock]

API (127.0.0.1 only):
    GET  /health    {ok, loaded, busy, progress, error}
    POST /generate  {prompt, negative_prompt?, image_base64?, width, height, num_frames, steps, guidance, seed?}
                    -> video/mp4 (one clip; 409 while another renders)
    POST /unload    exits the process (the VRAM is freed when it is gone)
"""

# no `from __future__ import annotations`: FastAPI must see the request model defined inside main()
import argparse
import base64
import io
import os
import secrets
import sys
import tempfile
import threading
import time
from pathlib import Path

# before torch loads, where the platform supports it (Linux; Windows ignores it with a warning): memory freed between
# the text encoder's visit and the transformer's return is reused instead of left as fragments
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

STATE = {"loaded": False, "busy": False, "progress": 0.0, "error": "", "pipe": None, "i2v": None, "text_encoder": None}
LOCK = {"path": None, "owner": None}
_render = threading.Lock()

NEGATIVE = ("blurry, low quality, distorted, deformed, extra limbs, watermark, text, subtitles, static, "
            "overexposed, worst quality, jpeg artifacts, ugly, bad anatomy")


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def _remove_stale_own_lock(path: str) -> None:
    """A lock left by an earlier video worker that died (crash, kill) would block the GPU forever."""
    try:
        content = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return
    parts = content.split("-")
    if content.startswith("localmesh-video-") and len(parts) > 2 and parts[2].isdigit() and not _pid_alive(int(parts[2])):
        try:
            if Path(path).read_text(encoding="utf-8").strip() == content:
                Path(path).unlink()
                print(f"removed a stale lock of a dead video worker: {content}", file=sys.stderr)
        except OSError:
            pass


def take_lock(path: str) -> None:
    _remove_stale_own_lock(path)
    owner = f"localmesh-video-{os.getpid()}-{secrets.token_hex(6)}-{int(time.time())}"
    deadline = time.time() + 120
    while True:
        try:
            with open(path, "x", encoding="utf-8") as fh:
                fh.write(owner)
            LOCK.update(path=path, owner=owner)
            return
        except FileExistsError:
            if time.time() > deadline:
                raise RuntimeError(f"the shared GPU lock {path} is held by someone else")
            time.sleep(2)


def release_lock() -> None:
    p, owner = LOCK["path"], LOCK["owner"]
    if not p:
        return
    try:
        if Path(p).read_text(encoding="utf-8") == owner:
            Path(p).unlink()
    except OSError:
        pass


def _mem(tag: str) -> None:
    try:
        import torch

        print(f"[mem] {tag}: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB, "
              f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GB", file=sys.stderr, flush=True)
    except Exception:
        pass


def _fit(img, width: int, height: int):
    """The first frame at the clip's size without distortion: scaled to cover it and cropped around the centre
    (a 4:5 portrait stretched to 9:16 made the face long and narrow in every frame)."""
    from PIL import Image

    scale = max(width / img.width, height / img.height)
    w, h = max(width, round(img.width * scale)), max(height, round(img.height * scale))
    img = img.resize((w, h), Image.LANCZOS)
    left, top = (w - width) // 2, (h - height) // 2
    return img.crop((left, top, left + width, top + height))


def load(model_dir: str) -> None:
    """Transformer (bf16, ~10 GB) and VAE stay on the GPU; the ~11 GB text encoder stays on the CPU and only
    encodes the prompt (the official recipe's t5_cpu). diffusers' enable_model_cpu_offload() was tried first:
    on gpu-node (32 GB RAM) it pushed the process to 115 GB of virtual memory and Windows killed it."""
    import torch
    from diffusers import AutoencoderKLWan, WanPipeline

    # an allocation that does not fit raises OutOfMemoryError instead of spilling into system RAM (Windows
    # "sysmem fallback" turned a 6 s step into minutes)
    torch.cuda.set_per_process_memory_fraction(0.94)
    vae = AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(model_dir, vae=vae, torch_dtype=torch.bfloat16)
    STATE["text_encoder"] = pipe.text_encoder
    pipe.text_encoder = None  # so the pipeline runs on the GPU device; prompts are encoded separately
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()  # 73+ frames at 720p decoded in tiles, not all at once
    _mem("loaded")
    STATE["pipe"] = pipe
    STATE["loaded"] = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=11437)
    ap.add_argument("--lock", default="")
    args = ap.parse_args()

    import uvicorn
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import Response
    from pydantic import BaseModel, Field

    class GenerateRequest(BaseModel):
        prompt: str = Field(min_length=1, max_length=4000)
        negative_prompt: str = NEGATIVE
        image_base64: str | None = None
        width: int = 1280
        height: int = 704
        num_frames: int = Field(default=121, ge=17, le=241)
        steps: int = Field(default=40, ge=4, le=80)
        guidance: float = Field(default=5.0, ge=0, le=12)
        seed: int | None = None
        fps: int = 24

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def loader() -> None:
        try:
            if args.lock:
                take_lock(args.lock)
            load(args.model)
        except Exception as exc:
            STATE["error"] = f"{type(exc).__name__}: {exc}"
            print(f"load failed: {STATE['error']}", file=sys.stderr)
            release_lock()

    threading.Thread(target=loader, daemon=True).start()

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "loaded": STATE["loaded"], "busy": STATE["busy"],
                "progress": round(STATE["progress"], 3), "error": STATE["error"]}

    @app.post("/generate")
    def generate(req: GenerateRequest) -> Response:
        if not STATE["loaded"]:
            raise HTTPException(status_code=503, detail=STATE["error"] or "model still loading")
        if not _render.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="a clip is already rendering")
        import torch
        from diffusers.utils import export_to_video

        try:
            STATE.update(busy=True, progress=0.0)
            frames = req.num_frames - (req.num_frames - 1) % 4  # Wan needs 4k+1 frames
            gen = torch.Generator("cpu").manual_seed(req.seed if req.seed is not None else secrets.randbelow(2**31))

            STATE["cancel"] = False

            def on_step(pipe, step, timestep, kwargs):
                STATE["progress"] = (step + 1) / req.steps
                if STATE.get("cancel"):
                    pipe._interrupt = True  # diffusers leaves the denoising loop at the next step
                return kwargs

            pipe = STATE["pipe"]
            # the prompt is encoded on the GPU (on the CPU bf16 took ~4.5 min on gpu-node): transformer and VAE step
            # aside while the ~11 GB text encoder visits, then everything goes back (seconds of transfers)
            te = STATE["text_encoder"]
            pipe.vae.to("cpu")
            pipe.transformer.to("cpu")  # 9.3 + 11.3 GB do not fit together on a 24 GB card
            torch.cuda.empty_cache()
            te.to("cuda")
            _mem("text encoder on the GPU")
            pipe.text_encoder = te
            try:
                with torch.no_grad():
                    pe, npe = pipe.encode_prompt(prompt=req.prompt, negative_prompt=req.negative_prompt,
                                                 do_classifier_free_guidance=req.guidance > 1.0, num_videos_per_prompt=1,
                                                 max_sequence_length=512, device=torch.device("cuda"), dtype=torch.bfloat16)
            finally:
                pipe.text_encoder = None
                te.to("cpu")
                torch.cuda.empty_cache()
                pipe.transformer.to("cuda")
                pipe.vae.to("cuda")
                _mem("back to transformer + VAE")
            pe = pe.to("cuda")
            npe = npe.to("cuda") if npe is not None else None
            common = dict(prompt_embeds=pe, negative_prompt_embeds=npe, height=req.height, width=req.width,
                          num_frames=frames, num_inference_steps=req.steps, guidance_scale=req.guidance,
                          generator=gen, callback_on_step_end=on_step)
            if req.image_base64:
                if STATE["i2v"] is None:  # built on first use only: it is not needed for text-to-video
                    try:
                        from diffusers import WanImageToVideoPipeline

                        # built from the very same modules. from_pipe() cast them again and kept a second copy of
                        # the transformer: 12.9 -> 22.8 GB allocated, so every image-to-video clip ran out of memory
                        # (measured on gpu-node; built this way a 73-frame 544x960 clip peaks at 15 GB)
                        STATE["i2v"] = WanImageToVideoPipeline(
                            tokenizer=pipe.tokenizer, text_encoder=None, vae=pipe.vae, scheduler=pipe.scheduler,
                            transformer=pipe.transformer,
                            expand_timesteps=bool(getattr(pipe.config, "expand_timesteps", True)))
                    except Exception as exc:
                        raise HTTPException(status_code=400, detail=f"image-to-video is not available: {exc}")
                from PIL import Image

                img = _fit(Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB"), req.width, req.height)
                out = STATE["i2v"](image=img, **common).frames[0]
            else:
                out = pipe(**common).frames[0]
            if STATE.get("cancel"):
                raise HTTPException(status_code=499, detail="cancelled")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "clip.mp4"
                export_to_video(out, str(path), fps=req.fps)
                data = path.read_bytes()
            return Response(content=data, media_type="video/mp4")
        except Exception as exc:
            if type(exc).__name__ == "OutOfMemoryError":
                # an out-of-memory render leaves ~10 GB allocated that nothing frees (seen on gpu-node: every later
                # clip then failed, even at a lower size). Answer, then exit: LocalMesh starts a fresh worker.
                STATE["restart"] = True
            raise
        finally:
            STATE.update(busy=False, progress=1.0)
            _render.release()
            # a failed render (out of memory) left ~2 GB referenced by the traceback and the prompt embeddings:
            # drop them so the next clip starts with the same free memory as the first
            pe = npe = out = common = None  # noqa: F841
            try:
                import gc

                gc.collect()
                torch.cuda.empty_cache()
                _mem("after render")
            except Exception:
                pass
            if STATE.get("restart"):
                def bye() -> None:
                    time.sleep(1.0)  # the error answer goes out first
                    release_lock()
                    os._exit(3)

                threading.Thread(target=bye, daemon=True).start()

    @app.post("/cancel")
    def cancel() -> dict:
        """Stop the clip being rendered (LocalMesh's Stop in Activity)."""
        STATE["cancel"] = bool(STATE["busy"])
        return {"cancelling": STATE["cancel"]}

    @app.post("/unload")
    def unload() -> dict:
        if STATE["busy"]:
            raise HTTPException(status_code=409, detail="a clip is rendering")

        def bye() -> None:
            time.sleep(0.5)
            release_lock()
            os._exit(0)

        threading.Thread(target=bye, daemon=True).start()
        return {"ok": True, "unloaded": True}

    try:
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        release_lock()


if __name__ == "__main__":
    main()
