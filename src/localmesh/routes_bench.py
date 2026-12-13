"""The model benchmark: GET /api/bench, POST /api/bench/run and /api/bench/cancel. Measures every usable text model
once in a worker thread; the results are kept in BenchStore (created in create_app: model selection reads it).
Moved out of api.create_app (#159)."""

from __future__ import annotations

import threading
from typing import Any, Optional

from fastapi import HTTPException, Request

from localmesh.api_models import BenchRunRequest
from localmesh.benchmark.model_bench import bench_candidates, bench_model


def register(app: Any, ctx: Any) -> None:
    bench_job: dict[str, Any] = {"running": False, "progress": "", "done": 0, "total": 0, "error": "", "cancel": None}
    bench_lock = threading.Lock()

    def _bench_summary(res) -> Optional[dict]:
        if res is None or res.error:
            return None
        return {
            "tasks_passed": res.tasks_passed, "tasks_total": res.tasks_total, "write_tok_s": res.write_tok_s,
            "ttft_ms": res.ttft_ms, "read_tok_s": res.read_tok_s, "needle_ok": res.needle_ok,
            "timestamp_utc": res.timestamp_utc, "source": res.source,
        }

    def _bench_available(model) -> bool:
        avail = ctx.registry.availability
        return bool(avail(model)) if avail is not None else True

    def _bench_fits(model) -> bool:
        # a model another service serves costs nothing here; one LocalMesh must load has to fit the budget
        if bool(getattr(ctx.backend, "serves_externally", lambda m: False)(model)):
            return True
        cur = ctx.state["profile"]
        return model.estimated_memory_gb(cur.use_gpu) <= cur.safe_memory_budget_gb

    def _bench_worker(models: list, cancel: threading.Event) -> None:
        try:
            for i, model in enumerate(models):
                if cancel.is_set():
                    break
                with bench_lock:
                    bench_job.update(done=i, progress=f"{model.id}: starting")
                res = bench_model(ctx.state["pool"], model, cancel_event=cancel,
                                  on_progress=lambda text: bench_job.update(progress=text))
                if res.error != "cancelled":
                    ctx.bench_store.save(res)
            with bench_lock:
                bench_job.update(done=len(models) if not cancel.is_set() else bench_job["done"])
        except Exception as exc:
            with bench_lock:
                bench_job["error"] = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            with bench_lock:
                bench_job.update(running=False, progress="", cancel=None)

    def _bench_payload() -> dict:
        with bench_lock:
            job = {k: bench_job[k] for k in ("running", "progress", "done", "total", "error")}
        return {"job": job, "results": {k: v.model_dump() for k, v in ctx.bench_store.all().items()}}

    @app.get("/api/bench")
    def bench_status() -> dict:
        """Model benchmark results of this machine and the state of a running measurement."""
        return _bench_payload()

    @app.post("/api/bench/run")
    def bench_run(req: BenchRunRequest, request: Request = None) -> dict:
        """Measure the usable text models (or the ones named) in the background, queued with normal requests."""
        ctx._require_admin(request)
        app.state.ctx._ensure_external_reservation()
        models = bench_candidates(ctx.registry, _bench_available, model_ids=req.model_ids, fits=_bench_fits)
        if not models:
            raise HTTPException(
                status_code=400,
                detail="No model to measure: nothing is downloaded or served externally, or it does not fit the memory free now.",
            )
        with bench_lock:
            if bench_job["running"]:
                raise HTTPException(status_code=409, detail="A measurement is already running.")
            cancel = threading.Event()
            bench_job.update(running=True, progress="starting", done=0, total=len(models), error="", cancel=cancel)
        threading.Thread(target=_bench_worker, args=(models, cancel), daemon=True, name="localmesh-bench").start()
        return _bench_payload()

    @app.post("/api/bench/cancel")
    def bench_cancel(request: Request = None) -> dict:
        ctx._require_admin(request)
        with bench_lock:
            if bench_job["cancel"] is not None:
                bench_job["cancel"].set()
        return _bench_payload()

    # what the rest of create_app and the other route modules use
    ctx._bench_summary = _bench_summary
