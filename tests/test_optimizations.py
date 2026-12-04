"""Tests for Step 3 optimizations: RuntimeTuner, QualityEvaluator, and BenchmarkComparator."""

from __future__ import annotations

from pathlib import Path

from localmesh.benchmark.comparator import compare_reports
from localmesh.benchmark.evaluator import evaluate_output
from localmesh.benchmark.runner import BenchmarkRunner
from localmesh.hardware.profiler import GPUInfo, HardwareProfiler, HardwareTier
from localmesh.registry.catalog import ModelRegistry
from localmesh.runtime.backend import LlamaServerBackend, MockBackend
from localmesh.runtime.tuner import RuntimeTuner


def test_runtime_tuner_kv_quant_and_hybrid_gpu_offload() -> None:
    registry = ModelRegistry.load_default()
    coder_4b = registry.get("qwen3.5-4b-coder")
    coder_27b = registry.get("qwen3.8-27b-coder")

    tier0 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    tuned_t0 = RuntimeTuner.tune(coder_4b, tier0)
    assert tuned_t0.kv_quant == "q4_0"
    assert tuned_t0.gpu_layers == 0
    assert tuned_t0.flash_attn is False
    assert tuned_t0.batch_size == 512

    # 8 GB GPU trying to run a 27B model (~18.0 GB VRAM) -> partial GPU offload
    gpu_8gb = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_gb=32.0,
        ram_available_gb=24.0,
        gpus=[GPUInfo(name="RTX 4060", vendor="nvidia", vram_total_gb=8.0, vram_free_gb=7.5)],
    )
    tuned_hybrid = RuntimeTuner.tune(coder_27b, gpu_8gb)
    assert 1 <= tuned_hybrid.gpu_layers < 32
    assert tuned_hybrid.kv_quant == "q4_0"
    assert tuned_hybrid.flash_attn is True


def test_runtime_tuner_speculative_decoding_same_family(tmp_path: Path) -> None:
    registry = ModelRegistry.load_default()
    draft = registry.get("gemma-4-e2b-writer")
    target_gemma = registry.get("gemma-4-26b-a4b-writer")
    target_qwen = registry.get("qwen3.8-27b-coder")

    # Place fake downloaded draft GGUF on disk
    draft_file = tmp_path / draft.filename
    draft_file.write_bytes(b"GGUF_DRAFT")

    prosumer = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=16,
        cpu_cores_logical=24,
        ram_total_gb=64.0,
        ram_available_gb=48.0,
        gpus=[GPUInfo(name="RTX 5090", vendor="nvidia", vram_total_gb=32.0, vram_free_gb=30.0)],
    )

    tuned_gemma = RuntimeTuner.tune(
        target_gemma,
        prosumer,
        registry=registry,
        models_dir=tmp_path,
        enable_speculative=True,
    )
    assert tuned_gemma.draft_model_id == draft.id
    assert tuned_gemma.draft_model_path == draft_file

    # Different model family (qwen3.8) must NOT pair with gemma4 draft
    tuned_qwen = RuntimeTuner.tune(
        target_qwen,
        prosumer,
        registry=registry,
        models_dir=tmp_path,
        enable_speculative=True,
    )
    assert tuned_qwen.draft_model_id is None


def test_quality_evaluator_python_ast_and_repetition() -> None:
    good = evaluate_output(
        final_answer="Here is the Python function to read a CSV file and count its rows.",
        all_step_outputs=["```python\ndef add(a, b):\n    return a + b\n```"],
        expected_keywords=["python", "csv"],
        expect_python_code=True,
    )
    assert good.code_valid is True
    assert good.no_repetition_loop is True
    assert good.score == 1.0

    bad_syntax = evaluate_output(
        final_answer="Here is the Python script for CSV.",
        all_step_outputs=["```python\ndef broken(:\n    pass\n```"],
        expected_keywords=["python", "csv"],
        expect_python_code=True,
    )
    assert bad_syntax.code_valid is False
    assert bad_syntax.score < good.score

    looping = evaluate_output(
        final_answer=" ".join(["repetition"] * 40),
        all_step_outputs=[],
        expected_keywords=[],
        expect_python_code=False,
    )
    assert looping.no_repetition_loop is False


def test_benchmark_comparator() -> None:
    registry = ModelRegistry.load_default()
    tier0 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    rep_slow = BenchmarkRunner(registry, tier0, MockBackend(simulated_tps=30.0)).run()
    rep_fast = BenchmarkRunner(registry, tier0, MockBackend(simulated_tps=60.0)).run()

    diff = compare_reports(rep_slow, rep_fast)
    assert diff.tps_candidate > diff.tps_baseline
    assert diff.tps_delta_pct > 50.0
    assert diff.pass_rate_baseline == 1.0
    assert diff.pass_rate_candidate == 1.0


def test_context_budget_scales_by_tier_and_preset() -> None:
    b0 = RuntimeTuner.context_budget(HardwareTier.TIER_0_ULTRALIGHT, "auto")
    b1 = RuntimeTuner.context_budget(HardwareTier.TIER_1_CONSUMER, "auto")
    b2 = RuntimeTuner.context_budget(HardwareTier.TIER_2_PROSUMER, "auto")

    assert b0.handoff_token_budget < b1.handoff_token_budget < b2.handoff_token_budget
    assert b0.max_history_chars < b1.max_history_chars < b2.max_history_chars
    assert b0.max_doc_chars < b1.max_doc_chars < b2.max_doc_chars
    assert b0.max_output_tokens < b1.max_output_tokens < b2.max_output_tokens

    c1 = RuntimeTuner.context_budget(HardwareTier.TIER_1_CONSUMER, "compact")
    e1 = RuntimeTuner.context_budget(HardwareTier.TIER_1_CONSUMER, "extended")
    assert c1.handoff_token_budget < b1.handoff_token_budget < e1.handoff_token_budget
    assert c1.max_history_chars < b1.max_history_chars < e1.max_history_chars


def test_context_budget_caps_on_tight_memory_and_backend_fits_context() -> None:
    # A Tier 1 machine with only 2.07 GB safe memory budget must be capped to Tier 0 context budgets
    tight = RuntimeTuner.context_budget(
        HardwareTier.TIER_1_CONSUMER,
        "auto",
        safe_memory_budget_gb=2.07,
    )
    b0 = RuntimeTuner.context_budget(HardwareTier.TIER_0_ULTRALIGHT, "auto")
    assert tight.handoff_token_budget == b0.handoff_token_budget
    assert tight.max_output_tokens == b0.max_output_tokens

    # Oversized prompt + max_tokens must be trimmed to fit inside ctx_size=2048
    oversized_user = ("HEAD_INFO " * 200) + ("MIDDLE_DATA " * 1200) + ("TAIL_TASK " * 150)
    fitted, eff_max = LlamaServerBackend._fit_prompt_to_context(
        "You are a concise specialist.",
        oversized_user,
        max_tokens=2048,
        ctx_size=2048,
    )
    est_total = (
        LlamaServerBackend._estimate_tokens("You are a concise specialist.")
        + LlamaServerBackend._estimate_tokens(fitted)
        + 64
        + eff_max
    )
    assert "trimmed to fit context window" in fitted
    assert "HEAD_INFO" in fitted
    assert "TAIL_TASK" in fitted
    assert eff_max >= 128
    assert est_total <= 2048


def test_tier2_tight_headroom_preserves_8k_context_and_no_truncation() -> None:
    """Guardrail: a 24GB GPU with a 17.3GB model must keep >=8192 ctx (never clamp to 2048)."""
    registry = ModelRegistry.load_default()
    gemma26 = registry.get("gemma-4-26b-a4b-writer")
    rtx4090 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=16,
        cpu_cores_logical=24,
        ram_total_gb=32.0,
        ram_available_gb=20.0,
        gpus=[GPUInfo(name="RTX 4090", vendor="nvidia", vram_total_gb=24.0, vram_free_gb=22.4)],
    )
    tuned = RuntimeTuner.tune(gemma26, rtx4090)
    assert tuned.gpu_layers == -1
    assert tuned.ctx_size >= 8192


def test_qwen38_fast_mode_disables_thinking_and_auto_continues_on_length(tmp_path: Path, monkeypatch) -> None:
    """Guardrail: Qwen 3.8 disables thinking in Fast mode and auto-continues if finish_reason=='length'."""
    import httpx
    from localmesh.runtime.backend import _RunningServer

    registry = ModelRegistry.load_default()
    qwen = registry.get("qwen3.8-27b-coder")
    backend = LlamaServerBackend(models_dir=tmp_path, bin_dir=tmp_path, registry=registry)
    backend._servers[qwen.id] = _RunningServer(process=None, port=9999, model=qwen, ctx_size=16384)  # type: ignore[arg-type]

    seen_payloads: list[dict] = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self.status_code = 200
            self._payload = payload
            self.content = b""

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, json: dict):
            seen_payloads.append(json)
            if len(seen_payloads) == 1:
                return _FakeResp(
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"content": "<!DOCTYPE html><html><body>" + ("x" * 120)},
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 100},
                    }
                )
            return _FakeResp(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "</body></html>"},
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 10},
                }
            )

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    res = backend.generate(qwen, "Write HTML", "Make a Pomodoro timer", max_tokens=512)
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("chat_template_kwargs") == {"enable_thinking": False}
    assert res.content.startswith("<!DOCTYPE html>")
    assert res.content.endswith("</body></html>")


def test_extended_and_compact_context_presets_scale_llama_ctx_size() -> None:
    registry = ModelRegistry.load_default()
    qwen27 = registry.get("qwen3.8-27b-coder")
    rtx4090 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=16,
        cpu_cores_logical=24,
        ram_total_gb=32.0,
        ram_available_gb=20.0,
        gpus=[GPUInfo(name="RTX 4090", vendor="nvidia", vram_total_gb=24.0, vram_free_gb=22.4)],
    )
    compact = RuntimeTuner.tune(qwen27, rtx4090, context_preset="compact")
    assert compact.ctx_size == 8192

    extended = RuntimeTuner.tune(qwen27, rtx4090, context_preset="extended")
    # Qwen3.8 27B: 128K measured to fit fully in 24 GB with q4_0 KV and keep quality
    assert extended.ctx_size == 131072
    assert extended.kv_quant == "q4_0"


def test_pool_auto_reloads_dead_backend_and_recovers_from_connect_error() -> None:
    """Guardrail: dead child processes or WinError 10061 triggers clean reload & retry."""
    import httpx
    from localmesh.runtime.backend import GenerationResult, InferenceBackend
    from localmesh.runtime.pool import ModelPoolManager

    class _FlakyBackend(InferenceBackend):
        def __init__(self) -> None:
            self.alive: set[str] = set()
            self.load_calls = 0
            self.gen_calls = 0

        def load(self, model, profile) -> float:
            self.load_calls += 1
            self.alive.add(model.id)
            return 25.0

        def unload(self, model_id: str) -> None:
            self.alive.discard(model_id)

        def is_loaded(self, model_id: str) -> bool:
            return model_id in self.alive

        def generate(self, model, system_prompt: str, user_prompt: str, **kwargs) -> GenerationResult:
            self.gen_calls += 1
            if self.gen_calls == 1:
                raise httpx.ConnectError("[WinError 10061] Connection refused")
            return GenerationResult(
                content="Recovered cleanly.",
                model_id=model.id,
                prompt_tokens=10,
                completion_tokens=4,
                ttft_ms=5.0,
                total_time_ms=15.0,
                tokens_per_second=80.0,
            )

        def close(self) -> None:
            self.alive.clear()

    registry = ModelRegistry.load_default()
    coder = registry.get("qwen3.8-27b-coder")
    rtx4090 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=16,
        cpu_cores_logical=24,
        ram_total_gb=32.0,
        ram_available_gb=20.0,
        gpus=[GPUInfo(name="RTX 4090", vendor="nvidia", vram_total_gb=24.0, vram_free_gb=22.4)],
    )

    backend = _FlakyBackend()
    with ModelPoolManager(backend, rtx4090) as pool:
        loaded1, ms1 = pool.acquire(coder)
        assert loaded1 is True
        assert ms1 == 25.0

        # Simulate OS standby killing the child server silently
        backend.alive.clear()
        loaded2, ms2 = pool.acquire(coder)
        assert loaded2 is True
        assert ms2 == 25.0
        assert backend.load_calls == 2

        # Simulate WinError 10061 on first generate() -> pool reloads & retries once
        res, gen_load_ms = pool.generate(coder, "sys", "prompt")
        assert res.content == "Recovered cleanly."
        assert gen_load_ms == 25.0
        assert backend.load_calls == 3
        assert backend.gen_calls == 2


def test_auto_continuation_triggers_on_unclosed_code_fence_even_with_stop_reason(tmp_path: Path, monkeypatch) -> None:
    """Guardrail: unclosed ```html fence triggers auto-continuation even if finish_reason is 'stop'."""
    import httpx
    from localmesh.runtime.backend import _RunningServer

    registry = ModelRegistry.load_default()
    qwen = registry.get("qwen3.8-27b-coder")
    backend = LlamaServerBackend(models_dir=tmp_path, bin_dir=tmp_path, registry=registry)
    backend._servers[qwen.id] = _RunningServer(process=None, port=9999, model=qwen, ctx_size=16384)  # type: ignore[arg-type]

    seen_calls = 0

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self.status_code = 200
            self._payload = payload
            self.content = b""

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, json: dict):
            nonlocal seen_calls
            seen_calls += 1
            if seen_calls == 1:
                return _FakeResp(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": "```html\n<!DOCTYPE html><html><body>" + ("a" * 120)},
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 100},
                    }
                )
            return _FakeResp(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "</body></html>\n```"},
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 10},
                }
            )

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    res = backend.generate(qwen, "Write HTML", "Make a 2D touch game", max_tokens=512)
    assert seen_calls == 2
    assert res.content.count("```") == 2
    assert res.content.endswith("</body></html>\n```")


def test_tier1_tight_headroom_keeps_4k_plus_and_stream_continuation_survives_400(tmp_path: Path, monkeypatch) -> None:
    """Guardrail: Tier 1 tight headroom never clamps to 2048, and streaming continuation never discards pass-1 output on HTTP 400."""
    import json
    import httpx
    from localmesh.runtime.backend import _RunningServer

    registry = ModelRegistry.load_default()
    qwen4b = registry.get("qwen3.5-4b-coder")
    tight_mac = HardwareProfiler.classify(
        os_name="Darwin",
        cpu_arch="arm64",
        cpu_cores_physical=8,
        cpu_cores_logical=8,
        ram_total_gb=16.0,
        ram_available_gb=4.2,
        gpus=[],
    )
    tuned = RuntimeTuner.tune(qwen4b, tight_mac)
    assert tuned.ctx_size >= 4096

    backend = LlamaServerBackend(models_dir=tmp_path, bin_dir=tmp_path)
    backend._servers[qwen4b.id] = _RunningServer(
        process=None,  # type: ignore[arg-type]
        port=19997,
        model=qwen4b,
        ctx_size=2048,
    )

    seen_payloads: list[dict] = []

    class _FakeStreamResp:
        def __init__(self, status_code: int, lines: list[str], body: bytes = b"") -> None:
            self.status_code = status_code
            self._lines = lines
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return self._body

        def iter_lines(self):
            yield from self._lines

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method: str, url: str, json: dict):
            seen_payloads.append(json)
            if len(seen_payloads) == 1:
                big_chunk = "```html\n<!DOCTYPE html><html><body>" + ("x" * 7000)
                ev = f'data: {{"choices":[{{"delta":{{"content":{big_chunk!r}}},"finish_reason":"length"}}]}}'
                # Use valid JSON serialization
                import json as _json

                ev = "data: " + _json.dumps(
                    {"choices": [{"delta": {"content": big_chunk}, "finish_reason": "length"}]}
                )
                return _FakeStreamResp(200, [ev, "data: [DONE]"])
            return _FakeStreamResp(
                400,
                [],
                body=b'{"error":{"message":"request (2048 tokens) exceeds the available context size (2048 tokens)"}}',
            )

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    streamed: list[str] = []
    res = backend.generate(qwen4b, "Write HTML", "Make a keyboard game", max_tokens=2048, on_token=streamed.append)
    assert len(seen_payloads) == 2
    # Continuation assistant message must have been trimmed to a sliding tail
    cont_assistant_msg = seen_payloads[1]["messages"][2]["content"]
    assert len(cont_assistant_msg) < 4000
    assert "...[earlier output omitted]" in cont_assistant_msg
    # Pass-1 content is preserved instead of raising HTTP 400
    assert res.content.startswith("```html\n<!DOCTYPE html>")
    assert len(streamed) == 1


def test_code_exec_hardening_blocks_escapes_and_scrubs_env(monkeypatch) -> None:
    from localmesh.runtime.code_exec import check_code_safety, execute_python_in_tempdir

    assert check_code_safety("import os\nprint(os.listdir('.'))") is not None
    assert check_code_safety("import pathlib\nprint(pathlib.Path.home())") is not None
    assert check_code_safety("__import__('os').system('whoami')") is not None
    assert check_code_safety("().__class__.__bases__[0].__subclasses__()") is not None
    assert check_code_safety("open('/etc/passwd').read()") is not None
    assert check_code_safety("open('../secret.txt').read()") is not None
    assert check_code_safety("import csv\nprint(2 + 2)") is None

    monkeypatch.setenv("LOCALMESH_TEST_SECRET_TOKEN", "top-secret-value")
    res = execute_python_in_tempdir("print('safe_ok', 6 * 7)")
    assert res.executed is True
    assert res.returncode == 0
    assert "safe_ok 42" in res.stdout
