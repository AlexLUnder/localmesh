"""Ollama-compatible API routes (moved out of api.create_app; registered by register(app, ctx))."""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures (Request) at runtime

import json
import os
import time
from typing import Any, Iterator, Optional

from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from localmesh import __version__


def register(app, ctx) -> None:
    # -- Ollama's API on top of the direct path (apps that only speak Ollama go through the governor too) ---
    from localmesh import ollama_api as _oll

    def _ollama_names() -> list[tuple[str, Any]]:
        from localmesh.runtime.external import _base_id

        seen: dict[str, Any] = {}
        for m in ctx.registry.models:
            if m.filename in ctx.external_map and (not m.explicit_only or m.filename in ctx.alt_filenames):
                seen.setdefault(m.id if m.explicit_only else _base_id(m.id), m)
        if not seen:  # no external server here: the role aliases still work
            for alias, role in ctx._direct_role_aliases.items():
                try:
                    seen[alias] = ctx.registry.select_best_model(role, ctx.state["profile"], prefer_available=True)
                except (RuntimeError, ValueError):
                    continue
        return list(seen.items())

    @app.get("/api/version")
    def ollama_version() -> dict:
        return {"version": "0.40.0", "localmesh": __version__}

    #: the Ollama server whose models LocalMesh forwards (the first LOCALMESH_GPU_OLLAMA URL, or LOCALMESH_OLLAMA_URL)
    ollama_upstream = (os.environ.get("LOCALMESH_OLLAMA_URL") or (ctx.gpu_ollama[0] if ctx.gpu_ollama else "") or "").rstrip("/")

    def _is_localmesh_model(name: str) -> bool:
        base = _oll.strip_tag(name)
        return any(base == n for n, _ in _ollama_names()) or not ollama_upstream

    def _ollama_lease_error() -> Optional[JSONResponse]:
        """Same rules as a chat: another program's GPU lock or a working holder answer 503 gpu_turn at once."""
        if ctx.gov is None or "ollama" not in ctx.gov.tenants:
            return None
        outsider = ctx.gov.foreign_lock()
        if outsider:
            return ctx._openai_upstream_response(ctx._UpstreamError(503, "The GPU is in use by another program.", err_type="gpu_turn",
                                                            extra={"holder": outsider.split()[0][:40], "retry_after_s": 300}))
        if ctx.gov.holder not in (None, "ollama") and ctx.gov.holder_busy():
            retry = 300 if ctx.gov.holder == "video" else 30 if (ctx.gov.holder == "llm" or str(ctx.gov.holder).startswith("llm-alt")) else 60
            return ctx._openai_upstream_response(ctx._UpstreamError(503, f"The GPU is in use by {ctx.gov.holder}. Retry in about {retry} s.",
                                                            err_type="gpu_turn", extra={"holder": ctx.gov.holder, "retry_after_s": retry}))
        return None

    def _ollama_forward(method: str, path: str, body: Optional[dict], *, gpu: bool, stream: bool) -> Any:
        """Pass a request to Ollama unchanged; GPU work first takes an 'ollama' lease from the governor."""
        if not ollama_upstream:
            return JSONResponse(status_code=404, content={"error": "no Ollama server is configured on this node"})
        leased = False
        if gpu and ctx.gov is not None and "ollama" in ctx.gov.tenants:
            err = _ollama_lease_error()
            if err is not None:
                return err
            ctx.gov.acquire("ollama", timeout_s=900)
            leased = True

        def done() -> None:
            if leased:
                ctx.gov.release("ollama")

        url = f"{ollama_upstream}{path}"
        try:
            if stream:
                client = ctx._httpx.Client(timeout=ctx._gen_timeout)
                req = client.build_request(method, url, json=body)
                resp = client.send(req, stream=True)

                def relay() -> Iterator[bytes]:
                    try:
                        yield from resp.iter_raw()
                    finally:
                        resp.close()
                        client.close()
                        done()

                return StreamingResponse(relay(), status_code=resp.status_code,
                                         media_type=resp.headers.get("content-type", "application/x-ndjson"))
            r = ctx._httpx.request(method, url, json=body, timeout=ctx._gen_timeout)
            done()
            return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))
        except ctx._httpx.HTTPError as exc:
            done()
            return JSONResponse(status_code=502, content={"error": f"Ollama at {ollama_upstream} is not reachable: {exc}"})

    @app.get("/api/tags")
    def ollama_tags() -> dict:
        models = [_oll.tag_entry(f"{name}:latest", spec) for name, spec in _ollama_names()]
        if ollama_upstream:  # plus Ollama's own models, forwarded through the governor
            try:
                theirs = ctx._httpx.get(f"{ollama_upstream}/api/tags", timeout=5.0).json().get("models", [])
                mine = {m["name"] for m in models}
                models += [m for m in theirs if m.get("name") not in mine]
            except (ctx._httpx.HTTPError, ValueError):
                pass
        return {"models": models}

    @app.get("/api/ps")
    def ollama_ps() -> Any:
        return _ollama_forward("GET", "/api/ps", None, gpu=False, stream=False)

    @app.post("/api/pull")
    def ollama_pull(body: dict, request: Request = None) -> Any:
        return _ollama_forward("POST", "/api/pull", body, gpu=False, stream=bool(body.get("stream", True)))

    @app.delete("/api/delete")
    def ollama_delete(body: dict, request: Request = None) -> Any:
        return _ollama_forward("DELETE", "/api/delete", body, gpu=False, stream=False)

    @app.post("/api/generate")
    def ollama_generate(body: dict) -> Any:
        unload_only = str(body.get("keep_alive")) in {"0", "0s"} and not body.get("prompt")
        return _ollama_forward("POST", "/api/generate", body, gpu=not unload_only, stream=bool(body.get("stream", True)) and not unload_only)

    @app.post("/api/embed")
    def ollama_embed(body: dict) -> Any:
        return _ollama_forward("POST", "/api/embed", body, gpu=True, stream=False)

    @app.post("/api/show")
    def ollama_show(body: dict) -> Any:
        if not _is_localmesh_model(str(body.get("model") or body.get("name") or "")):
            return _ollama_forward("POST", "/api/show", body, gpu=False, stream=False)
        name = _oll.strip_tag(str(body.get("model") or body.get("name") or ""))
        spec = ctx._named_spec(name) or dict(_ollama_names()).get(name)
        if spec is None:
            return JSONResponse(status_code=404, content={"error": f"model '{name}' not found"})
        n_ctx = spec.ctx_size
        srv = ctx.external_map.get(spec.filename)
        if srv is not None:
            try:
                n_ctx = srv.ctx_size() or n_ctx
            except Exception:
                pass
        entry = _oll.tag_entry(name, spec)
        return {"details": entry["details"], "model_info": {"general.architecture": spec.family, f"{spec.family}.context_length": n_ctx},
                "capabilities": ["completion", "tools"] + (["vision"] if spec.mmproj_filename else []) + ["thinking"]}

    @app.post("/api/chat")
    def ollama_chat(body: dict) -> Any:
        """Ollama /api/chat: NDJSON stream by default, tools, images, think; same 503 gpu_turn as /v1."""
        t0 = time.perf_counter()
        name = str(body.get("model") or "")
        if name and not _is_localmesh_model(name):  # an Ollama model: forwarded unchanged, through the governor
            return _ollama_forward("POST", "/api/chat", body, gpu=True, stream=bool(body.get("stream", True)))
        model_name = _oll.strip_tag(name) or "localmesh-coder"
        messages = _oll.messages_to_openai(body.get("messages") or [])
        if not messages:
            return JSONResponse(status_code=400, content={"error": "messages is required"})
        has_images = ctx._has_images(messages)
        turn = ctx._gpu_turn(model_name, has_images)
        if turn is not None:
            return ctx._openai_upstream_response(turn)
        model_spec = ctx._resolve_direct_model(model_name, has_images)
        thinking, effort = _oll.think_setting(body.get("think"))
        extra, max_tokens, temperature, stop = _oll.options_to_extra(body.get("options"), body.get("format"))
        if effort:
            extra["reasoning_effort"] = effort
        payload = ctx._build_direct_payload(model_spec, messages, max_tokens=max_tokens, temperature=temperature,
                                        tools=body.get("tools") or None, tool_choice=None, stop=stop,
                                        thinking=bool(thinking), extra=extra, default_system=False, default_temperature=0.2)
        try:
            if body.get("stream", True):
                chunks = ctx._open_stream(ctx._direct_stream(model_spec, payload))

                def lines() -> Iterator[str]:
                    try:
                        yield from _oll.chat_stream(chunks, name or model_name, t0)
                    except ctx._UpstreamError as exc:
                        yield json.dumps({"error": exc.message}) + "\n"

                return StreamingResponse(lines(), media_type="application/x-ndjson")
            data = ctx._direct_completion(model_spec, payload)
        except ctx._UpstreamError as exc:
            return ctx._openai_upstream_response(exc)
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content={"error": str(exc)})
        return _oll.chat_response(data, name or model_name, t0)

