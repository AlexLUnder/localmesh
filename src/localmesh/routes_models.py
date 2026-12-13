"""Models on this node: import local GGUF files, custom models from Hugging Face, the files on disk, the hardware tier
and context preset, and the download manager (one job per GGUF file, resumable, cancellable; /api/models/pull streams
one). Moved out of api.create_app (#159)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from localmesh.api_models import (
    ContextConfigRequest,
    CustomModelAddRequest,
    CustomModelInspectRequest,
    PullModelRequest,
    TierSwitchRequest,
)
from localmesh.chat_stream import _format_sse
from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.runtime.downloader import DownloadCancelled, download_model


def register(app: Any, ctx: Any) -> None:
    @app.post("/api/models/import-local")
    def import_local_models() -> dict:
        from localmesh.runtime.local_import import discover_and_link_local_models

        report = discover_and_link_local_models(ctx.registry, models_dir=ctx.resolved_models_dir)
        return {
            "report": report,
            "system": ctx._build_system_payload(),
        }

    # ---- Custom models: any public GGUF from Hugging Face, added next to the bundled catalog ----
    from localmesh.registry import custom as custom_mod

    def _custom_payload() -> dict:
        from localmesh.runtime.local_import import model_files_present

        results = ctx.bench_store.all()
        cur = ctx.state["profile"]
        items = []
        for m in ctx.registry.models:
            if m.family != custom_mod.CUSTOM_FAMILY:
                continue
            items.append(
                {
                    "model_id": m.id, "name": m.name, "role": m.role.value, "hf_repo": m.hf_repo, "filename": m.filename,
                    "parts": len(m.part_filenames()), "quantization": m.quantization, "params_b": m.params_b,
                    "est_memory_gb": m.estimated_memory_gb(cur.use_gpu),
                    "fits": m.estimated_memory_gb(cur.use_gpu) <= cur.safe_memory_budget_gb,
                    "downloaded": (not ctx.mock) and model_files_present(ctx.resolved_models_dir, m),
                    "bench": ctx._bench_summary(results.get(m.filename)),
                }
            )
        return {"models": items, "roles": list(custom_mod.CUSTOM_ROLES)}

    def _hf_files(source: str) -> tuple[str, Optional[str], list[dict]]:
        try:
            repo, path = custom_mod.parse_hf_source(source)
            return repo, path, custom_mod.list_repo_ggufs(repo)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach Hugging Face: {exc}") from exc

    @app.get("/api/models/custom")
    def custom_models_list() -> dict:
        return _custom_payload()

    @app.post("/api/models/custom/inspect")
    def custom_models_inspect(req: CustomModelInspectRequest, request: Request = None) -> dict:
        """List the GGUF files of a Hugging Face repository with size and whether each fits this machine."""
        ctx._require_admin(request)
        repo, path, files = _hf_files(req.source)
        cur = ctx.state["profile"]
        out = []
        for f in files:
            size_gb = f["size_bytes"] / (1024**3)
            est = round(size_gb * 1.05 + 1.5, 1)
            out.append({"path": f["path"], "size_gb": round(size_gb, 2), "parts": f["parts"], "est_memory_gb": est,
                        "fits": est <= cur.safe_memory_budget_gb, "selected": path is not None and f["path"] == path})
        fitting = [f for f in out if f["fits"]]
        if fitting and not any(f["selected"] for f in out):
            # suggest the usual balance: Q4_K_M when it fits, else the largest file that fits. When nothing fits
            # nothing is suggested: the smallest file of a repository is often a helper, not a model.
            pick = next((f for f in fitting if "q4_k_m" in f["path"].lower()), None) or fitting[-1]
            pick["selected"] = True
        return {"repo": repo, "files": out, "budget_gb": cur.safe_memory_budget_gb}

    @app.post("/api/models/custom")
    def custom_models_add(req: CustomModelAddRequest, request: Request = None) -> dict:
        """Add a GGUF from Hugging Face as an opt-in model for the given roles (download it afterwards as usual)."""
        ctx._require_admin(request)
        repo, link_path, files = _hf_files(req.source)
        path = (req.path or link_path or "").strip()
        match = next((f for f in files if f["path"] == path), None)
        if match is None:
            raise HTTPException(status_code=400, detail="That file is not a GGUF model of the repository.")
        try:
            specs = custom_mod.build_custom_specs(repo, match["path"], match["size_bytes"], req.roles, ctx.registry)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        added = [s for s in specs if ctx.registry.add_model(s)]
        if added and not ctx.mock:
            custom_mod.save_custom_specs([m for m in ctx.registry.models if m.family == custom_mod.CUSTOM_FAMILY])
        return {**_custom_payload(), "added": [s.id for s in added]}

    @app.delete("/api/models/custom/{model_id}")
    def custom_models_remove(model_id: str, request: Request = None) -> dict:
        """Remove a custom model from the catalog (its file stays on disk until deleted from the disk list)."""
        ctx._require_admin(request)
        try:
            spec = ctx.registry.get(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model_id}") from exc
        if spec.family != custom_mod.CUSTOM_FAMILY:
            raise HTTPException(status_code=400, detail="Only custom models can be removed.")
        if model_id in ctx.state["pool"].stats().loaded_model_ids:
            ctx.state["pool"]._evict_stale(model_id)
        ctx.registry.remove_model(model_id)
        if not ctx.mock:
            custom_mod.save_custom_specs([m for m in ctx.registry.models if m.family == custom_mod.CUSTOM_FAMILY])
        return _custom_payload()

    @app.get("/api/models/disk")
    def list_disk_models() -> dict:
        catalog_files: dict[str, list[str]] = {}
        for m in ctx.registry.models:
            for part in m.part_filenames():  # every part of a split GGUF belongs to the model, not just the first
                catalog_files.setdefault(part, []).append(m.id)
            local_mm = m.local_mmproj_filename()
            if local_mm:
                catalog_files.setdefault(local_mm, []).append(m.id)

        items: list[dict[str, Any]] = []
        total_bytes = 0
        if ctx.resolved_models_dir.exists():
            for p in sorted(ctx.resolved_models_dir.iterdir(), key=lambda x: x.name.lower()):
                if not p.is_file():
                    continue
                if not (p.name.endswith(".gguf") or p.name.endswith(".part")):
                    continue
                sz = p.stat().st_size
                total_bytes += sz
                linked_ids = catalog_files.get(p.name, [])
                items.append(
                    {
                        "filename": p.name,
                        "size_gb": round(sz / (1024**3), 2),
                        "size_mb": round(sz / (1024**2), 1),
                        "in_catalog": bool(linked_ids),
                        "model_ids": linked_ids,
                    }
                )
        items.sort(key=lambda x: (x["in_catalog"], -x["size_mb"]))
        return {
            "models_dir": str(ctx.resolved_models_dir),
            "total_gb": round(total_bytes / (1024**3), 2),
            "files": items,
        }

    @app.delete("/api/models/disk/{filename}")
    def delete_disk_model(filename: str, request: Request = None) -> dict:
        ctx._require_admin(request)
        if not filename or Path(filename).name != filename or ".." in filename or "/" in filename or "\\" in filename:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        if not (filename.endswith(".gguf") or filename.endswith(".part")):
            raise HTTPException(status_code=400, detail="Only .gguf and .part model files can be deleted.")
        target = ctx.resolved_models_dir / filename
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Model file '{filename}' not found.")

        # Unload any active model in VRAM before deleting to avoid file locks on Windows
        ctx.state["pool"].unload_all()
        from localmesh.runtime.gguf_meta import sha256_sidecar, split_part_names

        # a split GGUF is one model: deleting any part removes all of them
        names = split_part_names(filename) if filename.endswith(".gguf") else [filename]
        size_bytes = 0
        for name in names:
            part = ctx.resolved_models_dir / name
            if part.is_file():
                size_bytes += part.stat().st_size
                part.unlink()
            sha256_sidecar(part).unlink(missing_ok=True)
        return {
            "status": "deleted",
            "filename": filename,
            "freed_gb": round(size_bytes / (1024**3), 2),
        }

    @app.post("/api/tier")
    def switch_tier(req: TierSwitchRequest) -> dict:
        new_tier = HardwareTier(req.tier) if req.tier is not None else None
        # Unload our own models first: the budget follows the VRAM that is free once they are gone.
        ctx.state["pool"].unload_all()
        if not ctx.mock:
            time.sleep(1.0)
        _install_profile(ctx._reserve_for_external(HardwareProfiler.detect(override_tier=new_tier)))
        return ctx._build_system_payload()

    def _install_profile(new_profile) -> None:
        ctx.state["profile"] = new_profile
        ctx.state["pool"] = ctx._new_pool(new_profile)
        ctx.state["pipeline"] = CollaborationPipeline(
            ctx.registry,
            new_profile,
            ctx.state["pool"],
            mesh=ctx.state["mesh"],
            mcp_client=ctx.mcp_mgr,
            allow_code_exec=ctx.allow_code_exec,
            external_waiter=ctx._wait_for_external,
            html_smoke_test=ctx._html_smoke,
            metrics_hook=ctx._record_metric,
        )
        new_budget = ctx._context_budget_for(new_profile, ctx.state["context_preset"])
        ctx.state["context_budget"] = new_budget
        ctx.memory.apply_budget(
            max_turns=new_budget.max_turns,
            max_history_chars=new_budget.max_history_chars,
            max_doc_chars=new_budget.max_doc_chars,
        )

    def _ensure_external_reservation() -> None:
        """The external server came (back) up after the budget was measured: shrink the budget and unload our
        own models, which would otherwise share its VRAM. Skipped while a request is running."""
        cur = ctx.state["profile"]
        fixed = ctx._reserve_for_external(cur)
        if fixed is cur:
            return
        with ctx.active_jobs_lock:
            if ctx.state["active_jobs"] > 0:
                return
        ctx.state["pool"].unload_all()
        _install_profile(fixed)

    @app.post("/api/context")
    def switch_context_preset(req: ContextConfigRequest) -> dict:
        ctx.state["context_preset"] = req.preset
        if hasattr(ctx.backend, "context_preset"):
            ctx.backend.context_preset = req.preset
        ctx.state["pool"].unload_all()
        new_budget = ctx._context_budget_for(ctx.state["profile"], req.preset)
        ctx.state["context_budget"] = new_budget
        ctx.memory.apply_budget(
            max_turns=new_budget.max_turns,
            max_history_chars=new_budget.max_history_chars,
            max_doc_chars=new_budget.max_doc_chars,
        )
        return ctx._build_system_payload()

    # ---- Download manager: one job per GGUF file, survives page reloads, resumable, cancellable ----
    download_jobs: dict[str, dict[str, Any]] = {}
    download_jobs_lock = threading.Lock()

    def _job_view(job: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in job.items() if k not in {"cancel", "thread", "_samples"}}

    def _start_download_job(model) -> dict[str, Any]:
        key = model.filename  # roles sharing a GGUF share the job (and the .part file)
        with download_jobs_lock:
            job = download_jobs.get(key)
            if job is not None and job["status"] == "running":
                job["model_ids"] = sorted(set(job["model_ids"]) | {model.id})
                return job
            job = {
                "key": key,
                "model_id": model.id,
                "model_ids": [model.id],
                "status": "running",
                "bytes_done": 0,
                "bytes_total": 0,
                "speed_bps": 0.0,
                "eta_s": None,
                "error": None,
                "started_at": time.time(),
                "updated_at": time.time(),
                "cancel": threading.Event(),
                "_samples": [],
            }
            download_jobs[key] = job

        def _progress(done: int, total: int) -> None:
            now = time.time()
            samples = job["_samples"]
            samples.append((now, done))
            while samples and now - samples[0][0] > 5.0:  # 5 s sliding window for a stable speed
                samples.pop(0)
            if len(samples) >= 2 and samples[-1][0] > samples[0][0]:
                job["speed_bps"] = round((samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0]), 1)
            job["bytes_done"], job["bytes_total"], job["updated_at"] = done, total, now
            if job["speed_bps"] > 0 and total > done:
                job["eta_s"] = round((total - done) / job["speed_bps"])

        def _run() -> None:
            try:
                dl = download_model(model, models_dir=ctx.resolved_models_dir, progress_callback=_progress, cancel_event=job["cancel"])
                job["status"] = "done"
                job["already_downloaded"] = dl.already_downloaded
                job["size_mb"] = round(dl.size_bytes / (1024**2), 1)
            except DownloadCancelled:
                job["status"] = "cancelled"
            except Exception as exc:
                job["status"] = "error"
                job["error"] = str(exc)
            finally:
                job["updated_at"] = time.time()
                job["eta_s"] = None

        job["thread"] = threading.Thread(target=_run, daemon=True)
        job["thread"].start()
        return job

    @app.get("/api/models/downloads")
    def list_downloads() -> dict:
        """Running and recent downloads (the UI re-attaches to these after a reload)."""
        with download_jobs_lock:
            return {"downloads": [_job_view(j) for j in download_jobs.values()]}

    @app.post("/api/models/downloads/{model_id}/cancel")
    def cancel_download(model_id: str, request: Request = None) -> dict:
        ctx._require_admin(request)
        with download_jobs_lock:
            jobs = [j for j in download_jobs.values() if model_id in j["model_ids"] and j["status"] == "running"]
        for j in jobs:
            j["cancel"].set()
        return {"status": "ok", "cancelled": len(jobs)}

    @app.post("/api/models/pull")
    def pull_model_stream(req: PullModelRequest, request: Request = None) -> StreamingResponse:
        """Start (or attach to) the download of a model and stream its progress as SSE."""
        ctx._require_admin(request)
        try:
            model = ctx.registry.get(req.model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown model: {req.model_id}") from exc
        job = _start_download_job(model)

        def _gen() -> Iterator[str]:
            last = None
            while True:
                status = job["status"]
                done, total = job["bytes_done"], job["bytes_total"]
                pct = int(done * 100 / total) if total else 0
                snapshot = (status, pct, int(done / (1024**2)))
                if status == "running" and snapshot != last:
                    last = snapshot
                    yield _format_sse(
                        "progress",
                        {
                            "model_id": model.id,
                            "percent": pct,
                            "mb_done": round(done / (1024**2), 1),
                            "mb_total": round(total / (1024**2), 1),
                            "speed_mbps": round(job["speed_bps"] / (1024**2), 2),
                            "eta_s": job["eta_s"],
                        },
                    )
                if status == "done":
                    yield _format_sse(
                        "done",
                        {"model_id": model.id, "already_downloaded": job.get("already_downloaded", False), "size_mb": job.get("size_mb", 0)},
                    )
                    return
                if status in {"error", "cancelled"}:
                    msg = job["error"] or "Download cancelled (it will resume where it stopped)."
                    yield _format_sse("error", {"model_id": model.id, "message": msg, "cancelled": status == "cancelled"})
                    return
                if status == "running" and snapshot == last:
                    yield ": keepalive\n\n" if int(time.time()) % 5 == 0 else ""
                time.sleep(0.5)

        return StreamingResponse((c for c in _gen() if c), media_type="text/event-stream")

    # what the rest of create_app and the other route modules use
    ctx._ensure_external_reservation = _ensure_external_reservation
