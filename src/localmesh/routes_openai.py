"""OpenAI- and Anthropic-compatible front-ends (/v1) (moved out of api.create_app; registered by register(app, ctx))."""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import time
import uuid
from fastapi.responses import JSONResponse, StreamingResponse
from localmesh.runtime.embedder import EmbedderUnavailable
from localmesh.compat import UnsupportedContent, aggregate_chunks, anthropic_error, anthropic_error_type, anthropic_parallel_tools, anthropic_to_openai_messages, anthropic_tool_choice_to_openai, anthropic_tools_to_openai, apply_stop_sequences, estimate_message_tokens, estimate_tokens, flatten_text, is_context_overflow, openai_error, openai_to_anthropic_response
from localmesh.responses_api import ResponseStore, ResponsesInputError, ResponsesStreamTranslator, chat_to_response, input_to_messages, response_to_messages, text_format_to_chat, tool_choice_to_chat, tools_to_chat
from typing import Any, Iterator
from localmesh.api import AnthropicCountTokensRequest, AnthropicMessagesRequest, ChatCompletionRequest, CompletionRequest, EmbeddingsRequest, ResponsesRequest, _DIRECT_PASSTHROUGH, client_thinking  # noqa: F401  (api is loaded: create_app calls register)


def register(app, ctx) -> None:
    @app.get("/v1/models")
    def list_models() -> dict:
        now = int(time.time())
        data = [{"id": "localmesh-auto", "object": "model", "created": now, "owned_by": "localmesh"}]
        # Direct single-model aliases for IDEs / agents (full history, tools, streaming)
        for alias in ("localmesh-coder", "localmesh-writer", "localmesh-reasoner", "localmesh-vision"):
            data.append({"id": alias, "object": "model", "created": now, "owned_by": "localmesh"})
        for m in ctx.registry.models:
            if m.explicit_only and m.filename not in ctx.alt_filenames:
                continue  # an alternate variant is listed only where the governor can swap it in
            data.append({"id": m.id, "object": "model", "created": now, "owned_by": m.hf_repo})
        if ctx.whisper is not None and ctx.whisper.installed():  # first: another node using this one picks it
            data.append({"id": ctx.whisper.model_id, "object": "model", "created": now, "owned_by": "localmesh",
                         "task": "automatic-speech-recognition"})
        if ctx.speech is not None:  # lets another LocalMesh use this one as its speech server
            for m in ctx.speech.models():
                if m.get("task") in {"automatic-speech-recognition", "text-to-speech"}:
                    data.append({"id": m["id"], "object": "model", "created": now, "owned_by": "speaches", "task": m["task"]})
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Any:
        messages = [m.model_dump(exclude_none=True) for m in req.messages]
        roles = [m["role"] for m in messages]
        max_tokens = req.max_completion_tokens or req.max_tokens

        extra_keys = set(req.model_extra or {})
        needs_direct = (
            any(m["role"] in {"system", "developer"} and flatten_text(m.get("content")) for m in messages)
            or ctx._has_images(messages) or req.temperature is not None or bool(req.stop)
            or client_thinking(req.model_extra) is not None or bool(extra_keys & set(_DIRECT_PASSTHROUGH))
        )
        if ctx._wants_pipeline(req.model, roles, bool(req.tools), needs_direct):
            user_messages = [flatten_text(m.get("content")) for m in messages if m["role"] == "user"]
            prompt = user_messages[-1] if user_messages else ""
            if not prompt.strip():
                return JSONResponse(status_code=400, content=openai_error("At least one non-empty user message is required."))
            if req.stream:
                chunks = ctx._pipeline_stream_chunks(prompt, routing_prompt=None, model_name=req.model, max_tokens=max_tokens or 1024)
                return StreamingResponse(ctx._openai_sse(chunks, req.model), media_type="text/event-stream", headers=ctx._sse_headers)
            run_res = ctx._pipeline_run(prompt, routing_prompt=None, model_name=req.model, max_tokens=max_tokens or 1024)
            prompt_tokens = sum(s.prompt_tokens for s in run_res.steps)
            completion_tokens = sum(s.completion_tokens for s in run_res.steps)
            cur_profile = ctx.state["profile"]
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": run_res.final_answer}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "localmesh_telemetry": {
                    "tier": cur_profile.tier.label,
                    "steps": [
                        {
                            "role": s.role.value,
                            "model_id": s.model_id,
                            "swap_time_ms": s.swap_time_ms,
                            "tokens_per_second": s.tokens_per_second,
                        }
                        for s in run_res.steps
                    ],
                    "total_swap_time_ms": run_res.total_swap_time_ms,
                    "peak_memory_gb": run_res.pool_stats.peak_memory_gb,
                },
            }

        has_images = ctx._has_images(messages)
        turn = ctx._gpu_turn(req.model, has_images)
        if turn is not None:
            return ctx._openai_upstream_response(turn)
        model_spec = ctx._resolve_direct_model(req.model, has_images)
        payload = ctx._build_direct_payload(
            model_spec,
            messages,
            max_tokens=max_tokens,
            temperature=req.temperature,
            tools=req.tools,
            tool_choice=req.tool_choice,
            stop=req.stop,
            # reasoning is off unless the client asks for it (reasoning_effort, think, chat_template_kwargs)
            thinking=bool(client_thinking(req.model_extra)),
            extra=req.model_extra,
            default_system=req.model in ctx._direct_role_aliases or req.model == "localmesh-auto",
            default_temperature=0.2,
        )
        try:
            if req.stream:
                chunks = ctx._open_stream(ctx._direct_stream(model_spec, payload))
                return StreamingResponse(ctx._openai_sse(chunks, req.model), media_type="text/event-stream", headers=ctx._sse_headers)
            data = ctx._direct_completion(model_spec, payload)
        except ctx._UpstreamError as exc:
            return ctx._openai_upstream_response(exc)
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content=openai_error(str(exc), status=503, err_type="server_error"))
        data["model"] = req.model
        return data

    @app.post("/v1/completions")
    def text_completions(req: CompletionRequest) -> Any:
        """Legacy text completion (a raw prompt, no chat template): code completion in editors, FIM-less tools."""
        prompt = req.prompt
        if isinstance(prompt, list):
            if len(prompt) != 1 or not isinstance(prompt[0], str):
                return JSONResponse(status_code=400, content=openai_error("Send one prompt string per request."))
            prompt = prompt[0]
        turn = ctx._gpu_turn(req.model, False)
        if turn is not None:
            return ctx._openai_upstream_response(turn)
        model_spec = ctx._resolve_direct_model(req.model, False)
        payload: dict[str, Any] = {"model": model_spec.id, "prompt": prompt, "max_tokens": int(req.max_tokens or 256)}
        if req.temperature is not None:
            payload["temperature"] = float(req.temperature)
        if req.stop:
            payload["stop"] = req.stop
        extra = req.model_extra or {}
        for key in _DIRECT_PASSTHROUGH:
            if extra.get(key) is not None:
                payload[key] = extra[key]
        for key, value in model_spec.sampling.items():
            payload.setdefault(key, int(value) if key == "top_k" else value)
        try:
            if req.stream:
                chunks = ctx._open_stream(ctx._direct_stream(model_spec, payload, endpoint="completions"))
                return StreamingResponse(ctx._openai_sse(chunks, req.model, object_name="text_completion"),
                                         media_type="text/event-stream", headers=ctx._sse_headers)
            data = ctx._direct_completion(model_spec, payload, endpoint="completions")
        except ctx._UpstreamError as exc:
            return ctx._openai_upstream_response(exc)
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content=openai_error(str(exc), status=503, err_type="server_error"))
        data["model"] = req.model
        return data

    response_store = ResponseStore()

    @app.post("/v1/responses")
    def create_response(req: ResponsesRequest) -> Any:
        """OpenAI Responses API (Agents SDK, Codex CLI): input items, function tools, previous_response_id, typed events."""
        request = req.model_dump(exclude_none=True)
        try:
            conversation: list[dict[str, Any]] = []
            if req.previous_response_id:
                prev = response_store.get(req.previous_response_id)
                if prev is None:
                    return JSONResponse(status_code=404, content=openai_error(
                        f"Response '{req.previous_response_id}' not found: LocalMesh keeps the last 200 responses in "
                        "memory only (a restart forgets them). Send the whole conversation as input instead.", status=404))
                conversation = list(prev[1])
            conversation += input_to_messages(req.input)
        except ResponsesInputError as exc:
            return JSONResponse(status_code=400, content=openai_error(str(exc)))
        messages = ([{"role": "system", "content": req.instructions}] if req.instructions else []) + conversation
        has_images = ctx._has_images(messages)
        turn = ctx._gpu_turn(req.model, has_images)
        if turn is not None:
            return ctx._openai_upstream_response(turn)
        model_spec = ctx._resolve_direct_model(req.model, has_images)
        extra: dict[str, Any] = dict(req.model_extra or {})
        if req.top_p is not None:
            extra["top_p"] = req.top_p
        if req.parallel_tool_calls is not None:
            extra["parallel_tool_calls"] = req.parallel_tool_calls
        response_format = text_format_to_chat(req.text)
        if response_format:
            extra["response_format"] = response_format
        effort = (req.reasoning or {}).get("effort")
        if effort:
            extra["reasoning_effort"] = effort
        payload = ctx._build_direct_payload(
            model_spec,
            messages,
            max_tokens=req.max_output_tokens,
            temperature=req.temperature,
            tools=tools_to_chat(req.tools),
            tool_choice=tool_choice_to_chat(req.tool_choice),
            stop=None,
            thinking=bool(client_thinking(extra)),
            extra=extra,
            default_system=req.model in ctx._direct_role_aliases or req.model == "localmesh-auto",
        )
        resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        try:
            if req.stream:
                chunks = ctx._open_stream(ctx._direct_stream(model_spec, payload))

                def events() -> Iterator[str]:
                    tr = ResponsesStreamTranslator(resp_id=resp_id, model=req.model, request=request)
                    yield tr.start()
                    try:
                        for chunk in chunks:
                            out = tr.feed(chunk)
                            if out:
                                yield out
                    except ctx._UpstreamError as exc:
                        yield tr.fail(exc.message, code=exc.err_type or "server_error")
                        return
                    except Exception as exc:
                        yield tr.fail(str(exc))
                        return
                    yield tr.finish()
                    if req.store:
                        response_store.put(tr.resp, conversation + response_to_messages(tr.resp))

                return StreamingResponse(events(), media_type="text/event-stream", headers=ctx._sse_headers)
            data = ctx._direct_completion(model_spec, payload)
        except ctx._UpstreamError as exc:
            return ctx._openai_upstream_response(exc)
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content=openai_error(str(exc), status=503, err_type="server_error"))
        resp = chat_to_response(data, resp_id=resp_id, model=req.model, request=request)
        if req.store:
            response_store.put(resp, conversation + response_to_messages(resp))
        return resp

    @app.get("/v1/responses/{resp_id}")
    def get_response(resp_id: str) -> Any:
        found = response_store.get(resp_id)
        if found is None:
            return JSONResponse(status_code=404, content=openai_error(f"Response '{resp_id}' not found.", status=404))
        return found[0]

    @app.delete("/v1/responses/{resp_id}")
    def delete_response(resp_id: str) -> Any:
        if not response_store.delete(resp_id):
            return JSONResponse(status_code=404, content=openai_error(f"Response '{resp_id}' not found.", status=404))
        return {"id": resp_id, "object": "response.deleted", "deleted": True}

    @app.post("/v1/embeddings")
    def embeddings(req: EmbeddingsRequest) -> Any:
        """OpenAI embeddings: input is a string or a list of strings; `dimensions` cuts the vectors (default:
        the full length of the model). input_type "query" (or a list whose items are search queries) adds the
        model's query instruction; documents are embedded as they are."""
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        if not texts or any(not isinstance(t, str) for t in texts):
            return JSONResponse(status_code=400, content=openai_error("input must be a string or a list of strings."))
        if len(texts) > 512:
            return JSONResponse(status_code=400, content=openai_error("At most 512 inputs per request."))
        if ctx.embedder is None:
            # mock mode: deterministic small vectors so clients can be tested without a model
            import hashlib as _hl

            vecs = [[(b - 127.5) / 127.5 for b in _hl.sha256(t.encode()).digest()[: (req.dimensions or 32)]] for t in texts]
            tokens = sum(estimate_tokens(t) for t in texts)
        else:
            t0 = time.perf_counter()
            try:
                vecs, tokens = ctx.embedder.embed(texts, query=(req.input_type == "query"), dims=req.dimensions or 0)
            except EmbedderUnavailable as exc:
                return JSONResponse(status_code=503, content=openai_error(str(exc), status=503, err_type="server_error"))
            if ctx._record_metric is not None:
                m = ctx.embedder.model()
                ctx._record_metric(model_id=m.id if m else "embedder", role="embedder", source="local",
                               prompt_tokens=tokens, total_ms=(time.perf_counter() - t0) * 1000)
        m = ctx.embedder.model() if ctx.embedder is not None else None
        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]
        return {"object": "list", "data": data, "model": m.id if m else "localmesh-embed",
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}

    @app.post("/v1/messages")
    def anthropic_messages(req: AnthropicMessagesRequest) -> Any:
        """Anthropic Messages API (Claude Code compatible): tools, tool_use/tool_result, images, SSE streaming."""
        roles = [m.role for m in req.messages]

        needs_direct = bool(req.system or req.thinking or req.stop_sequences or req.temperature is not None
                            or any(isinstance(m.content, list) and any(isinstance(b, dict) and b.get("type") == "image"
                                                                      for b in m.content) for m in req.messages))
        if ctx._wants_pipeline(req.model, roles, bool(req.tools), needs_direct):
            user_text = flatten_text(req.messages[-1].content) if req.messages else ""
            if not user_text:
                return JSONResponse(status_code=400, content=anthropic_error("At least one non-empty user message is required."))
            sys_text = flatten_text(req.system) if req.system else ""
            prompt_text = f"{sys_text}\n\n{user_text}" if sys_text else user_text
            if req.stream:
                chunks = ctx._pipeline_stream_chunks(prompt_text, routing_prompt=user_text, model_name=req.model, max_tokens=req.max_tokens)
                return StreamingResponse(
                    ctx._anthropic_sse(chunks, req.model, estimate_tokens(prompt_text)),
                    media_type="text/event-stream",
                    headers=ctx._sse_headers,
                )
            run_res = ctx._pipeline_run(prompt_text, routing_prompt=user_text, model_name=req.model, max_tokens=req.max_tokens)
            return {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "role": "assistant",
                "model": req.model,
                "content": [{"type": "text", "text": run_res.final_answer}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": sum(s.prompt_tokens for s in run_res.steps),
                    "output_tokens": sum(s.completion_tokens for s in run_res.steps),
                },
            }

        try:
            messages = anthropic_to_openai_messages(req.system, req.messages)
        except UnsupportedContent as exc:
            return JSONResponse(status_code=400, content=anthropic_error(str(exc)))
        turn = ctx._gpu_turn(req.model, ctx._has_images(messages))
        if turn is not None:
            return JSONResponse(status_code=503, content=anthropic_error(turn.message, err_type="overloaded_error"),
                                headers={"Retry-After": str(turn.extra.get("retry_after_s", 60))})
        model_spec = ctx._resolve_direct_model(req.model, ctx._has_images(messages))
        # Claude Code sends {"type": "adaptive"} (newer) or {"type": "enabled", "budget_tokens": N}
        thinking = bool(req.thinking and req.thinking.get("type") in {"enabled", "adaptive"})
        a_extra = req.model_extra or {}
        extra: dict[str, Any] = {k: a_extra[k] for k in ("top_p", "top_k") if a_extra.get(k) is not None}
        effort = (a_extra.get("output_config") or {}).get("effort") if isinstance(a_extra.get("output_config"), dict) else None
        if effort:
            extra["reasoning_effort"] = effort
        payload = ctx._build_direct_payload(
            model_spec,
            messages,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            tools=anthropic_tools_to_openai(req.tools),
            tool_choice=anthropic_tool_choice_to_openai(req.tool_choice),
            stop=None,  # matched by LocalMesh (apply_stop_sequences), so the reply can say which one fired
            thinking=thinking,
            extra=extra,
            default_system=req.model in ctx._direct_role_aliases or req.model == "localmesh-auto",
            default_temperature=0.2,
        )
        parallel = anthropic_parallel_tools(req.tool_choice)
        if parallel is not None and "tools" in payload:
            payload["parallel_tool_calls"] = parallel
        stops = [st for st in (req.stop_sequences or []) if st]
        try:
            if req.stream:
                chunks = ctx._open_stream(ctx._direct_stream(model_spec, payload))
                if stops:
                    chunks = apply_stop_sequences(chunks, stops)
                return StreamingResponse(
                    ctx._anthropic_sse(chunks, req.model, estimate_message_tokens(messages, payload.get("tools"))),
                    media_type="text/event-stream",
                    headers=ctx._sse_headers,
                )
            if stops:  # streamed internally so generation ends at the stop sequence
                data = aggregate_chunks(apply_stop_sequences(ctx._open_stream(ctx._direct_stream(model_spec, payload)), stops))
            else:
                data = ctx._direct_completion(model_spec, payload)
        except ctx._UpstreamError as exc:
            status = exc.status if exc.status < 500 else 502
            message = exc.message
            if status < 500 and is_context_overflow(message):
                # Claude Code compacts the conversation when it sees this prefix, instead of stopping
                status, message = 400, f"prompt is too long: {message}"
            return JSONResponse(status_code=status, content=anthropic_error(message, err_type=anthropic_error_type(status)))
        except (FileNotFoundError, TimeoutError, RuntimeError) as exc:
            return JSONResponse(status_code=503, content=anthropic_error(str(exc), err_type="overloaded_error"))
        return openai_to_anthropic_response(data, model=req.model)

    @app.post("/v1/messages/count_tokens")
    def anthropic_count_tokens(req: AnthropicCountTokensRequest) -> Any:
        """Approximate token count (Claude Code calls this to manage its context window)."""
        try:
            messages = anthropic_to_openai_messages(req.system, req.messages)
        except UnsupportedContent as exc:
            return JSONResponse(status_code=400, content=anthropic_error(str(exc)))
        return {"input_tokens": estimate_message_tokens(messages, req.tools or [])}
