"""Tests for structured UI Artifact extraction (HTML mini-apps, SVG, Python, Docs, Outputs)."""

from __future__ import annotations

from localmesh.orchestrator.artifacts import extract_artifacts_from_run


def test_extracts_html_mini_app_and_python_script_and_exec_output() -> None:
    html_response = (
        "Here is your Pomodoro mini-app:\n"
        "```html\n"
        "<!DOCTYPE html><html><body><h1>Pomodoro</h1><script>console.log('ok')</script></body></html>\n"
        "```\n"
    )
    py_step = (
        "```python\n"
        "def total(xs):\n    return sum(xs)\n"
        "```\n"
    )
    artifacts = extract_artifacts_from_run(
        final_answer=html_response,
        step_outputs=[py_step],
        handoff_artifacts={"coder_execution_output": "TOTAL=42"},
    )

    kinds = [a.kind for a in artifacts]
    assert "html" in kinds
    assert "code" in kinds
    assert "output" in kinds
    html_art = next(a for a in artifacts if a.kind == "html")
    assert html_art.filename.endswith(".html")


def test_extracts_structured_markdown_document_report() -> None:
    report = (
        "## Mobile Campaign Analysis\n\n"
        + "\n".join(f"- Item {i}: detailed metric tracking ROAS performance and mobile installs." for i in range(1, 10))
    )
    artifacts = extract_artifacts_from_run(
        final_answer=report,
        step_outputs=[],
        handoff_artifacts={},
    )
    assert len(artifacts) == 1
    assert artifacts[0].kind == "document"
    assert artifacts[0].filename == "report.md"


def test_validate_html_js_and_self_healing_html_retry() -> None:
    from localmesh.hardware.profiler import HardwareProfiler
    from localmesh.orchestrator.handoff import extract_best_html_block
    from localmesh.orchestrator.pipeline import CollaborationPipeline
    from localmesh.registry.catalog import ModelRegistry, SpecialistRole
    from localmesh.runtime.backend import GenerationResult, InferenceBackend
    from localmesh.runtime.code_exec import validate_html_js
    from localmesh.runtime.pool import ModelPoolManager

    good_html = "<!DOCTYPE html><html><body><canvas id='c'></canvas><script>const x = 1 + 2; console.log(x);</script></body></html>"
    bad_js_html = "<!DOCTYPE html><html><body><script>function broken( { return 1; }</script></body></html>"
    truncated_html = "<!DOCTYPE html><html><body><script>const x = 1;</script>"

    assert validate_html_js(good_html) is None
    assert validate_html_js(truncated_html) is not None
    assert validate_html_js(bad_js_html) is not None

    class _HTMLSelfHealingBackend(InferenceBackend):
        def __init__(self) -> None:
            self.loaded: set[str] = set()
            self.coder_calls = 0

        def load(self, model, profile) -> float:
            self.loaded.add(model.id)
            return 1.0

        def unload(self, model_id: str) -> None:
            self.loaded.discard(model_id)

        def is_loaded(self, model_id: str) -> bool:
            return model_id in self.loaded

        def generate(self, model, system_prompt: str, user_prompt: str, **kwargs) -> GenerationResult:
            if model.role == SpecialistRole.CODER:
                self.coder_calls += 1
                html_payload = bad_js_html if self.coder_calls == 1 else good_html
                content = f"```html\n{html_payload}\n```"
            else:
                content = "Playable HTML5 game is ready in the right-side Canvas!"
            return GenerationResult(
                content=content,
                model_id=model.id,
                prompt_tokens=10,
                completion_tokens=10,
                ttft_ms=5.0,
                total_time_ms=10.0,
                tokens_per_second=100.0,
            )

        def close(self) -> None:
            self.loaded.clear()

    profile = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_gb=8.0,
        ram_available_gb=5.0,
    )
    registry = ModelRegistry.load_default()
    backend = _HTMLSelfHealingBackend()
    with ModelPoolManager(backend, profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool)
        res = pipeline.run(
            "Develop a 2D game playable here with keyboard",
            explicit_roles=[SpecialistRole.CODER, SpecialistRole.WRITER],
        )

    assert backend.coder_calls == 2
    fixed = extract_best_html_block(res.steps[0].output)
    assert fixed is not None
    assert validate_html_js(fixed) is None


def test_extracts_mermaid_interactive_diagram() -> None:
    answer = "Here is the architecture:\n```mermaid\nflowchart LR\n  Mac --> Tailscale --> GPU_PC\n```\n"
    arts = extract_artifacts_from_run(final_answer=answer, step_outputs=[], handoff_artifacts={})
    assert len(arts) == 1
    assert arts[0].kind == "mermaid"
    assert arts[0].filename.endswith(".mmd")
    assert "flowchart LR" in arts[0].content
