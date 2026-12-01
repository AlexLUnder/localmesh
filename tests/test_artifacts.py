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
