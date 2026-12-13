"""This node's capabilities: what `GET /api/node/capabilities` publishes to the other mesh nodes.

Functions (chat models with roles and context, images, video, music, parts, speech, embeddings), formats and
limits, and the readiness of each: ready, busy (another job holds the GPU, from the governor), configured (set up
but not ready now), missing (a dependency is missing; `missing` says which) or off (not set up). Never a secret:
no token, no URL of a worker, no path on disk.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional

from localmesh.mesh.catalogue import PROTOCOL_VERSION
from localmesh.registry.catalog import SpecialistRole

#: chat roles published (router/summarizer are internal helpers; the embedder has its own function)
_CHAT_ROLES = (SpecialistRole.CODER, SpecialistRole.REASONER, SpecialistRole.WRITER, SpecialistRole.VISION)

#: the longest side of an image the image worker renders (routes_media.fit_size)
IMAGE_MAX_PX = 1280


def _gpu_busy_for(gov: Any, tenant_prefix: str) -> bool:
    """Another tenant (or a program outside LocalMesh) holds the card and is working: a new job would wait."""
    if gov is None:
        return False
    try:
        if gov.foreign_lock():
            return True
        holder = gov.holder
        return holder is not None and not str(holder).startswith(tenant_prefix) and gov.holder_busy()
    except Exception:
        return False


def _video_max_seconds() -> int:
    return max(1, min(10, int(os.environ.get("LOCALMESH_VIDEO_MAX_SECONDS") or 5)))


def build_node_capabilities(ctx: Any) -> dict[str, Any]:
    from localmesh import __version__
    from localmesh.routes_music import MAX_SECONDS as MUSIC_MAX_SECONDS
    from localmesh.runtime import cad as cad_mod
    from localmesh.runtime.downloader import find_llama_server
    from localmesh.runtime.local_import import model_files_present

    gov = getattr(ctx, "gov", None)
    registry = ctx.registry
    profile = ctx.state["profile"]
    external_map = getattr(ctx, "external_map", None) or {}
    mock = bool(getattr(ctx, "mock", False))

    # -- chat ----------------------------------------------------------------------------------------
    by_id: dict[str, dict[str, Any]] = {}
    any_ready = False
    for role in _CHAT_ROLES:
        try:
            m = registry.select_best_model(role, profile, prefer_available=True)
        except (RuntimeError, ValueError):
            continue
        present = mock or m.filename in external_map or model_files_present(ctx.resolved_models_dir, m)
        if role != SpecialistRole.VISION and present:
            any_ready = True
        item = by_id.setdefault(m.id, {"id": m.id, "name": m.name, "roles": [], "context": int(m.ctx_size),
                                       "vision": bool(m.mmproj_filename), "downloaded": bool(present)})
        item["roles"].append(role.value)
    try:
        engine = mock or bool(external_map) or find_llama_server(ctx.resolved_bin_dir) is not None
    except OSError:
        engine = False
    chat: dict[str, Any] = {"models": list(by_id.values())}
    if not engine:
        chat.update(state="missing", missing="the llama.cpp engine is not installed")
    elif not any_ready:
        chat.update(state="missing", missing="no chat model downloaded")
    elif _gpu_busy_for(gov, "llm"):
        chat["state"] = "busy"
    else:
        chat["state"] = "ready"

    # -- images --------------------------------------------------------------------------------------
    images: dict[str, Any] = {"state": "off"}
    if getattr(ctx, "images", None) is not None:
        h = ctx.images.health()
        if h is None:
            images = {"state": "configured", "missing": "the image worker does not answer"}
        else:
            busy = bool(h.get("busy")) or _gpu_busy_for(gov, "flux")
            images = {"state": "busy" if busy else "ready"}
        images.update(model="FLUX", max_size=f"{IMAGE_MAX_PX}x{IMAGE_MAX_PX}")

    # -- video / music -------------------------------------------------------------------------------
    video: dict[str, Any] = {"state": "off"}
    if ctx._video_tenant() is not None:
        video = {"state": "busy" if _gpu_busy_for(gov, "video") else "ready", "model": "wan2.2-ti2v-5b",
                 "max_seconds": _video_max_seconds()}
    music: dict[str, Any] = {"state": "off"}
    mt = ctx._music_tenant()
    if mt is not None:
        music = {"state": "busy" if _gpu_busy_for(gov, "music") else "ready",
                 "model": str(getattr(mt, "model", "") or "ACE-Step"), "max_seconds": int(MUSIC_MAX_SECONDS)}

    # -- parts (OpenSCAD in Node.js; the engine installs itself on first use) -----------------------------
    try:
        cad = cad_mod.cad_status(ctx.resolved_bin_dir)
    except Exception:
        cad = {"node": False}
    if cad.get("available") or cad.get("node"):
        parts: dict[str, Any] = {"state": "ready"}  # with Node.js the engine installs itself on the first part
    else:
        parts = {"state": "missing", "missing": "Node.js"}

    # -- speech --------------------------------------------------------------------------------------
    try:
        from localmesh.routes_voice import voice_status

        vs = voice_status(ctx)
    except Exception:
        vs = {}
    speech: dict[str, Any] = {"state": "ready" if (vs.get("transcription") or vs.get("tts")) else "off",
                              "transcription": bool(vs.get("transcription")), "voice": bool(vs.get("tts"))}

    # -- embeddings ----------------------------------------------------------------------------------
    emb = getattr(ctx, "embedder", None)
    embeddings: dict[str, Any] = {"state": "off"}
    if emb is not None:
        m = emb.model()
        if m is None:
            embeddings = {"state": "off"}
        elif emb.available():
            embeddings = {"state": "ready", "model": m.name}
        else:
            embeddings = {"state": "missing", "model": m.name, "missing": "the embedding model is not downloaded"}

    limits: dict[str, Any] = {"image_max_px": IMAGE_MAX_PX, "video_max_seconds": _video_max_seconds(),
                              "music_max_seconds": int(MUSIC_MAX_SECONDS)}
    try:
        budget = ctx._local_budget()
        limits["max_output_tokens"] = int(budget.max_output_tokens)
        limits["max_history_chars"] = int(budget.max_history_chars)
        limits["max_doc_chars"] = int(budget.max_doc_chars)
    except Exception:
        pass

    import platform

    status = "ready" if chat["state"] == "ready" else "busy" if chat["state"] == "busy" else "not_ready"
    return {
        "protocol": PROTOCOL_VERSION,
        "app_version": __version__,
        "node_name": (platform.node() or "").split(".")[0][:40],
        "status": status,
        "mode": "mock" if mock else "real",
        "tier": int(profile.tier),
        "functions": {"chat": chat, "images": images, "video": video, "music": music, "parts": parts,
                      "speech": speech, "embeddings": embeddings},
        "formats": {
            "images_in": ["png", "jpeg", "webp", "gif"],
            "images_out": ["png"],
            "video_out": ["mp4"] if video["state"] != "off" else [],
            "music_out": ["mp3"] if music["state"] != "off" else [],
            "parts_out": ["stl", "scad"] if parts["state"] != "missing" else [],
            "documents_in": ["txt", "md", "csv", "pdf", "xlsx", "json", "yaml", "html", "py", "js", "ts", "sql", "log"],
        },
        "limits": limits,
        # GET /api/jobs/{kind}/{id} and background images: another node can forward media jobs here (#151)
        "features": ["job_status"],
        "checked_at": time.time(),
    }


class CachedCapabilities:
    """The same answer for a few seconds (a route preview per keystroke must not probe the image worker)."""

    def __init__(self, ctx_getter: Callable[[], Any], ttl_s: float = 5.0) -> None:
        self._get_ctx = ctx_getter
        self.ttl_s = ttl_s
        self._value: Optional[dict[str, Any]] = None
        self._at = 0.0

    def __call__(self, *, cached: bool = True) -> dict[str, Any]:
        if cached and self._value is not None and time.time() - self._at < self.ttl_s:
            return self._value
        self._value = build_node_capabilities(self._get_ctx())
        self._at = time.time()
        return self._value
