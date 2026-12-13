"""LocalMesh's music worker: ACE-Step 1.5 (MIT) behind a tiny HTTP API.

It runs with ACE-Step's own Python environment (a checkout of https://github.com/ace-step/ACE-Step-1.5 after
`uv sync` and its checkpoints, see README) and only while LocalMesh's GPU governor gives it the card: LocalMesh
starts it, it loads the 5 Hz planner LM and the DiT and takes the shared GPU lock, composes the songs it is asked
for, and exits on /unload so every byte of VRAM goes back. It imports nothing from LocalMesh.

    <ACE-Step>/.venv/Scripts/python music_worker.py --ace <ACE-Step dir> [--model acestep-v15-xl-turbo]
        [--lm acestep-5Hz-lm-1.7B] --port 11438 [--lock C:\\...\\gpu.lock]

Measured on gpu-node (RTX 4090, 2026-12-08): XL turbo + 1.7B LM load in ~50 s and hold ~16 GB; a 60 s song takes
35-40 s, a 15 s jingle ~17 s, most of it the LM planning the song.

API (127.0.0.1 only):
    GET  /health    {ok, loaded, busy, progress, error}
    POST /generate  {caption, lyrics, language, duration, bpm?, instrumental, seed?, steps?} -> audio/mpeg or
                    audio/flac, with X-Seed, X-Steps, X-Model and X-Model-Version (what the song was made with)
    POST /unload    exits the process (the VRAM is freed when it is gone)
"""

# no `from __future__ import annotations`: FastAPI must see the request model defined inside main()
import argparse
import io
import os
import secrets
import sys
import tempfile
import threading
import time
from pathlib import Path

STATE = {"loaded": False, "busy": False, "progress": 0.0, "error": "", "dit": None, "llm": None, "cancel": False}
LOCK = {"path": None, "owner": None}
_render = threading.Lock()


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
    """A lock left by an earlier music worker that died (crash, kill) would block the GPU forever."""
    try:
        content = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return
    parts = content.split("-")
    if content.startswith("localmesh-music-") and len(parts) > 2 and parts[2].isdigit() and not _pid_alive(int(parts[2])):
        try:
            if Path(path).read_text(encoding="utf-8").strip() == content:
                Path(path).unlink()
                print(f"removed a stale lock of a dead music worker: {content}", file=sys.stderr)
        except OSError:
            pass


def take_lock(path: str) -> None:
    _remove_stale_own_lock(path)
    owner = f"localmesh-music-{os.getpid()}-{secrets.token_hex(6)}-{int(time.time())}"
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


def load(ace_dir: str, model: str, lm: str) -> None:
    sys.path.insert(0, ace_dir)
    os.chdir(ace_dir)  # ACE-Step finds its checkpoints and configs from its own folder
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler

    llm = LLMHandler()
    # "vllm" is ACE-Step's bundled nano-vllm (on Windows without Triton/flash-attn it runs without CUDA graphs);
    # plain PyTorch is the fallback
    msg, ok = llm.initialize(checkpoint_dir=os.path.join(ace_dir, "checkpoints"), lm_model_path=lm, backend="vllm",
                             device="cuda")
    if not ok:
        print(f"nano-vllm did not start ({msg[:300]}), using PyTorch", file=sys.stderr)
        msg, ok = llm.initialize(checkpoint_dir=os.path.join(ace_dir, "checkpoints"), lm_model_path=lm, backend="pt",
                                 device="cuda")
        if not ok:
            raise RuntimeError(f"the planner LM did not load: {msg[:500]}")
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=ace_dir, config_path=model, device="cuda")
    if not ok:
        raise RuntimeError(f"{model} did not load: {msg[-500:]}")
    STATE.update(dit=dit, llm=llm, loaded=True)


def engine_version() -> str:
    """ACE-Step's version as installed (its package metadata, else the module's own), "" when it does not say."""
    try:
        from importlib import metadata

        for name in ("ace-step", "acestep"):
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
    except Exception:
        pass
    try:
        import acestep

        return str(getattr(acestep, "__version__", "") or "")
    except Exception:
        return ""


def seed_everything(seed: int) -> None:
    """The same seed gives the same song: the planner LM samples too, so every generator is seeded, not only the
    diffusion's."""
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % 2**32)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _params_kwargs(cls, steps) -> dict:
    """inference_steps only when the installed GenerationParams has it (it does in ACE-Step 1.5)."""
    fields = getattr(cls, "__dataclass_fields__", None) or {}
    return {"inference_steps": steps} if steps is not None and "inference_steps" in fields else {}


def _encode(flac_path: Path) -> tuple[bytes, str]:
    """MP3 when libsndfile can write it (a tenth of the FLAC, plays everywhere), else the FLAC itself."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(flac_path), always_2d=True)
        buf = io.BytesIO()
        sf.write(buf, data, sr, format="MP3")
        if buf.tell() > 1000:
            return buf.getvalue(), "audio/mpeg"
    except Exception as exc:  # an older libsndfile without MPEG support
        print(f"mp3 encoding not available ({exc}): sending FLAC", file=sys.stderr)
    return flac_path.read_bytes(), "audio/flac"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ace", required=True)
    ap.add_argument("--model", default="acestep-v15-xl-turbo")
    ap.add_argument("--lm", default="acestep-5Hz-lm-1.7B")
    ap.add_argument("--port", type=int, default=11438)
    ap.add_argument("--lock", default="")
    args = ap.parse_args()

    import uvicorn
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import Response
    from pydantic import BaseModel, Field

    class GenerateRequest(BaseModel):
        caption: str = Field(min_length=1, max_length=512)
        lyrics: str = Field(default="", max_length=4096)
        language: str = "unknown"
        duration: float = Field(default=60.0, ge=10, le=600)
        bpm: int | None = Field(default=None, ge=30, le=300)
        instrumental: bool = False
        seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
        steps: int | None = Field(default=None, ge=1, le=200)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def loader() -> None:
        try:
            if args.lock:
                take_lock(args.lock)
            load(args.ace, args.model, args.lm)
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
            raise HTTPException(status_code=409, detail="a song is already being composed")
        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        try:
            STATE.update(busy=True, progress=0.0, cancel=False)
            lyrics = "[Instrumental]" if req.instrumental or not req.lyrics.strip() else req.lyrics
            params = GenerationParams(caption=req.caption, lyrics=lyrics, vocal_language=req.language or "unknown",
                                      duration=req.duration, bpm=req.bpm, instrumental=lyrics == "[Instrumental]",
                                      **_params_kwargs(GenerationParams, req.steps))
            seed = req.seed if req.seed is not None else secrets.randbelow(2**31)
            config = GenerationConfig(batch_size=1, audio_format="flac", use_random_seed=False, seeds=[seed])
            seed_everything(seed)
            steps = getattr(params, "inference_steps", None)
            with tempfile.TemporaryDirectory() as tmp:
                result = generate_music(STATE["dit"], STATE["llm"], params, config, save_dir=tmp)
                if STATE["cancel"]:
                    raise HTTPException(status_code=499, detail="cancelled")
                if not result.success or not result.audios:
                    raise HTTPException(status_code=500, detail=str(result.error or "no audio")[:500])
                path = Path(result.audios[0].get("path") or "")
                if not path.is_file():
                    found = sorted(Path(tmp).rglob("*.flac"))
                    if not found:
                        raise HTTPException(status_code=500, detail="the song was composed but not saved")
                    path = found[0]
                data, media_type = _encode(path)
            made = {"X-Seed": str(seed), "X-Model": args.model, "X-Model-Version": engine_version()}
            if isinstance(steps, int):
                made["X-Steps"] = str(steps)
            return Response(content=data, media_type=media_type, headers={k: v for k, v in made.items() if v})
        except Exception as exc:
            if type(exc).__name__ == "OutOfMemoryError":
                STATE["restart"] = True  # memory left allocated after an OOM: LocalMesh starts a fresh worker
            raise
        finally:
            STATE.update(busy=False, progress=1.0)
            _render.release()
            try:
                import gc

                import torch

                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
            if STATE.get("restart"):
                def bye() -> None:
                    time.sleep(1.0)
                    release_lock()
                    os._exit(3)

                threading.Thread(target=bye, daemon=True).start()

    @app.post("/cancel")
    def cancel() -> dict:
        """A song cannot be stopped halfway: it is dropped when it ends (a minute at most)."""
        STATE["cancel"] = bool(STATE["busy"])
        return {"cancelling": STATE["cancel"]}

    @app.post("/unload")
    def unload() -> dict:
        if STATE["busy"]:
            raise HTTPException(status_code=409, detail="a song is being composed")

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
