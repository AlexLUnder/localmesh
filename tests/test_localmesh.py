"""Automated unit and integration tests for LocalMesh."""

from __future__ import annotations

from pathlib import Path

from localmesh.api import AnthropicMessage, AnthropicMessagesRequest, ChatCompletionRequest, ChatMessage, create_app, is_request_authorized
from localmesh.benchmark.runner import BenchmarkRunner
from localmesh.hardware.profiler import GPUInfo, HardwareProfiler, HardwareTier
from localmesh.orchestrator.handoff import HandoffPacket
from localmesh.orchestrator.memory import ConversationMemory
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.orchestrator.router import TaskRouter
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import GenerationResult, InferenceBackend, MockBackend
from localmesh.runtime.pool import ModelPoolManager


def test_hardware_tier_classification() -> None:
    ultralight = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.5,
        gpus=[],
    )
    assert ultralight.tier == HardwareTier.TIER_0_ULTRALIGHT
    assert ultralight.use_gpu is False
    assert ultralight.recommended_max_concurrent_models == 1

    consumer = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_gb=16.0,
        ram_available_gb=11.0,
        gpus=[GPUInfo(name="RTX 4060", vendor="nvidia", vram_total_gb=8.0, vram_free_gb=7.5)],
    )
    assert consumer.tier == HardwareTier.TIER_1_CONSUMER
    assert consumer.use_gpu is True
    assert consumer.safe_memory_budget_gb <= 7.5

    prosumer = HardwareProfiler.classify(
        os_name="Linux",
        cpu_arch="x86_64",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        ram_total_gb=64.0,
        ram_available_gb=50.0,
        gpus=[GPUInfo(name="RTX 4090", vendor="nvidia", vram_total_gb=24.0, vram_free_gb=22.0)],
    )
    assert prosumer.tier == HardwareTier.TIER_2_PROSUMER
    assert prosumer.recommended_max_concurrent_models == 2


def test_registry_selects_models_within_budget() -> None:
    registry = ModelRegistry.load_default()
    tier0 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    coder_t0 = registry.select_best_model(SpecialistRole.CODER, tier0)
    assert coder_t0.min_tier == 0
    assert coder_t0.estimated_memory_gb(tier0.use_gpu) <= tier0.safe_memory_budget_gb

    tier2 = HardwareProfiler.classify(
        os_name="Linux",
        cpu_arch="x86_64",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        ram_total_gb=64.0,
        ram_available_gb=48.0,
        gpus=[GPUInfo(name="RTX 4090", vendor="nvidia", vram_total_gb=24.0, vram_free_gb=22.0)],
    )
    coder_t2 = registry.select_best_model(SpecialistRole.CODER, tier2)
    assert coder_t2.params_b > coder_t0.params_b


def test_model_pool_hot_swapping_evicts_lru() -> None:
    registry = ModelRegistry.load_default()
    tier0 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    backend = MockBackend()
    with ModelPoolManager(backend, tier0) as pool:
        coder = registry.select_best_model(SpecialistRole.CODER, tier0)
        writer = registry.select_best_model(SpecialistRole.WRITER, tier0)

        loaded1, ms1 = pool.acquire(coder)
        assert loaded1 is True
        assert ms1 > 0
        assert backend.is_loaded(coder.id)

        # Acquiring the same model again should be a cache hit (0 swap time)
        loaded_again, ms_again = pool.acquire(coder)
        assert loaded_again is False
        assert ms_again == 0.0

        # Tier 0 allows only 1 concurrent model -> writer evicts coder
        loaded2, ms2 = pool.acquire(writer)
        assert loaded2 is True
        assert ms2 > 0
        assert backend.is_loaded(writer.id)
        assert not backend.is_loaded(coder.id)

        stats = pool.stats()
        assert stats.swap_count == 2
        assert stats.peak_memory_gb <= tier0.safe_memory_budget_gb
        assert stats.events[-1].evicted_model_ids == [coder.id]


def test_pipeline_handoff_extracts_artifacts_and_passes_context() -> None:
    registry = ModelRegistry.load_default()
    tier1 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_gb=16.0,
        ram_available_gb=12.0,
    )
    backend = MockBackend()
    with ModelPoolManager(backend, tier1) as pool:
        pipeline = CollaborationPipeline(registry, tier1, pool)
        result = pipeline.run(
            "Analyze how to read a CSV, write the Python script, and explain it clearly.",
            explicit_roles=[SpecialistRole.REASONER, SpecialistRole.CODER, SpecialistRole.WRITER],
        )

    assert len(result.steps) == 3
    assert [s.role for s in result.steps] == [
        SpecialistRole.REASONER,
        SpecialistRole.CODER,
        SpecialistRole.WRITER,
    ]
    assert "coder_code" in result.handoff.artifacts
    assert "summarize_csv" in result.handoff.artifacts["coder_code"]
    assert result.handoff.compressed_context
    assert result.final_answer.strip()
    # Reasoner and coder share one GGUF in Tier 1, so only two real loads happen (reasoner/coder, writer)
    assert result.pool_stats.swap_count == 2


def test_heuristic_router_zero_overhead() -> None:
    plan = TaskRouter.heuristic_plan("Write a Python script to read a CSV and explain it")
    assert SpecialistRole.CODER in plan.steps
    assert SpecialistRole.WRITER in plan.steps
    assert plan.used_router_model is False

    game_plan = TaskRouter.heuristic_plan("Develop a 2D game playable here with keyboard")
    assert game_plan.steps == [SpecialistRole.CODER]

    it_dev_plan = TaskRouter.heuristic_plan("Perfetto, sviluppalo")
    assert it_dev_plan.steps == [SpecialistRole.CODER, SpecialistRole.WRITER]

    # Natural Italian/English 3D & Diagram prompts route straight to CODER
    assert TaskRouter.heuristic_plan("Crea un razzo 3D").steps == [SpecialistRole.CODER]
    assert TaskRouter.heuristic_plan("Fammi un oggetto 3D di una sedia").steps == [SpecialistRole.CODER]
    assert TaskRouter.heuristic_plan("Write a short Blender Python (bpy) script for a Rubik cube").steps == [SpecialistRole.CODER]
    assert TaskRouter.heuristic_plan("Disegna il diagramma dell'architettura a microservizi").steps == [SpecialistRole.CODER]
    assert TaskRouter.heuristic_plan("Draw a Mermaid flowchart of checkout").steps == [SpecialistRole.CODER]
    # Pure explanation queries about 3D/diagrams still go to WRITER
    assert TaskRouter.heuristic_plan("Cos'è la stampa 3D?").steps == [SpecialistRole.WRITER]
    assert TaskRouter.heuristic_plan("Spiegami cos'è un diagramma di flusso").steps == [SpecialistRole.WRITER]


def test_handoff_packet_respects_token_budget() -> None:
    packet = HandoffPacket(
        original_goal="Goal " * 200,
        compressed_context="Context " * 200,
        token_budget=128,
    )
    rendered = packet.render_for_specialist(SpecialistRole.WRITER)
    assert len(rendered) <= 128 * 4 + 30


def test_benchmark_runner_and_report_export(tmp_path: Path) -> None:
    registry = ModelRegistry.load_default()
    tier0 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    runner = BenchmarkRunner(registry, tier0, MockBackend())
    report = runner.run()

    assert report.summary.total_cases == 3
    assert report.summary.passed_cases == 3
    assert report.summary.pass_rate == 1.0

    json_path, md_path = report.save(tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    assert "LocalMesh Benchmark Report" in md_path.read_text(encoding="utf-8")


def test_openai_compatible_api() -> None:
    app = create_app(mock=True, override_tier=HardwareTier.TIER_0_ULTRALIGHT)
    schema = app.openapi()
    assert "/health" in schema["paths"]
    assert "/v1/models" in schema["paths"]
    assert "/v1/chat/completions" in schema["paths"]

    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

    health = routes["/health"]()
    assert health["status"] == "ok"

    models = routes["/v1/models"]()
    ids = [m["id"] for m in models["data"]]
    assert "localmesh-auto" in ids

    chat = routes["/v1/chat/completions"](
        ChatCompletionRequest(
            model="localmesh-auto",
            messages=[ChatMessage(role="user", content="Write a Python script for CSV and explain it")],
        )
    )
    assert chat["choices"][0]["message"]["content"]
    assert chat["localmesh_telemetry"]["steps"]


def test_single_step_writer_uses_direct_prompt_without_handoff_wrapper() -> None:
    captured_prompts: list[str] = []

    class _CapturingBackend(InferenceBackend):
        def __init__(self) -> None:
            self.loaded: set[str] = set()

        def load(self, model, profile) -> float:
            self.loaded.add(model.id)
            return 1.0

        def unload(self, model_id: str) -> None:
            self.loaded.discard(model_id)

        def is_loaded(self, model_id: str) -> bool:
            return model_id in self.loaded

        def generate(self, model, system_prompt: str, user_prompt: str, **kwargs) -> GenerationResult:
            captured_prompts.append(user_prompt)
            return GenerationResult(
                content="Direct response.",
                model_id=model.id,
                prompt_tokens=10,
                completion_tokens=5,
                ttft_ms=5.0,
                total_time_ms=10.0,
                tokens_per_second=100.0,
            )

        def close(self) -> None:
            self.loaded.clear()

    tier0 = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    registry = ModelRegistry.load_default()
    with ModelPoolManager(_CapturingBackend(), tier0) as pool:
        pipeline = CollaborationPipeline(registry, tier0, pool)
        pipeline.run("Explain quantum entanglement simply", explicit_roles=[SpecialistRole.WRITER])

    assert len(captured_prompts) == 1
    assert captured_prompts[0] == "Explain quantum entanglement simply"
    assert "USER GOAL:" not in captured_prompts[0]
    assert "YOUR TASK" not in captured_prompts[0]


def test_short_followup_inherits_routing_context() -> None:
    mem = ConversationMemory()
    mem.record_turn("s-follow", "Build a 2D platformer game", "Here are some design ideas...")

    short_ctx = mem.build_routing_context("s-follow", "Ok, do it!")
    assert "2D platformer game" in short_ctx
    plan = TaskRouter.heuristic_plan(short_ctx)
    assert plan.steps == [SpecialistRole.CODER]

    # Longer unrelated prompts should NOT inherit the previous turn
    long_prompt = "Write a short email thanking the team for the Q2 launch"
    assert mem.build_routing_context("s-follow", long_prompt) == long_prompt


def test_amd_and_intel_gpu_classification_enables_gpu_offload() -> None:
    amd = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_gb=16.0,
        ram_available_gb=12.0,
        gpus=[GPUInfo(name="AMD Radeon RX 7800 XT", vendor="amd", vram_total_gb=16.0, vram_free_gb=14.0)],
    )
    assert amd.use_gpu is True
    assert amd.tier == HardwareTier.TIER_2_PROSUMER

    intel = HardwareProfiler.classify(
        os_name="Linux",
        cpu_arch="x86_64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_gb=16.0,
        ram_available_gb=11.0,
        gpus=[GPUInfo(name="Intel Arc A750", vendor="intel", vram_total_gb=8.0, vram_free_gb=7.0)],
    )
    assert intel.use_gpu is True
    assert intel.tier == HardwareTier.TIER_1_CONSUMER


def test_anthropic_messages_endpoint_and_x_api_key_auth() -> None:
    from starlette.requests import Request

    req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/messages",
            "query_string": b"",
            "headers": [(b"x-api-key", b"anth-secret")],
        }
    )
    assert is_request_authorized(req, "anth-secret") is True
    assert is_request_authorized(req, "wrong") is False

    app = create_app(mock=True, override_tier=HardwareTier.TIER_0_ULTRALIGHT)
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    resp = routes["/v1/messages"](
        AnthropicMessagesRequest(
            model="localmesh-auto",
            system="Be concise.",
            messages=[
                AnthropicMessage(
                    role="user",
                    content=[{"type": "text", "text": "Write a Python script for CSV"}],
                )
            ],
            max_tokens=256,
        )
    )
    assert resp["type"] == "message"
    assert resp["role"] == "assistant"
    assert resp["content"][0]["type"] == "text"
    assert resp["content"][0]["text"].strip()
    assert resp["usage"]["output_tokens"] > 0


def test_mlx_backend_repo_resolution_and_availability() -> None:
    from localmesh.runtime.mlx_backend import MLXBackend

    registry = ModelRegistry.load_default()
    coder = registry.get("qwen3.5-9b-coder")
    assert MLXBackend.resolve_mlx_repo(coder) == "mlx-community/Qwen3.5-9B-4bit"
    summarizer = registry.get("llama-3.2-1b-summarizer")
    assert MLXBackend.resolve_mlx_repo(summarizer) == summarizer.hf_repo
