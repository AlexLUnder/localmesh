"""Tests for SQLite sessions, compaction, Excel/PNG charts, diagnostics/VRAM unload, and coder self-healing."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from openpyxl import Workbook

from localmesh.api import SessionResetRequest, UploadBinaryRequest, create_app
from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.orchestrator.doc_parser import parse_binary_document
from localmesh.orchestrator.handoff import extract_best_python_block
from localmesh.orchestrator.memory import ConversationMemory
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry, ModelSpec, SpecialistRole
from localmesh.runtime.backend import GenerationResult, InferenceBackend
from localmesh.runtime.code_exec import execute_python_in_tempdir
from localmesh.runtime.pool import ModelPoolManager
from localmesh.storage.db import SessionStore


def test_sqlite_session_store_persists_messages_and_artifacts(tmp_path: Path) -> None:
    store = SessionStore(db_path=tmp_path / "sessions.db")
    store.upsert_session("s-1", title="Q1 Sales Analysis", profile="analyst", compacted_turns=2, compacted_summary="Summary")
    store.append_message("s-1", "user", "Analyze sales.csv")
    store.append_message(
        "s-1",
        "assistant",
        "Here are the results.",
        telemetry={"swap_count": 2},
        artifacts=[{"id": "a1", "title": "Chart", "kind": "image", "content": "data:image/png;base64,abc", "filename": "chart.png"}],
    )

    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["title"] == "Q1 Sales Analysis"
    assert sessions[0]["message_count"] == 2

    loaded = store.get_session("s-1")
    assert loaded is not None
    assert loaded["compacted_turns"] == 2
    assert len(loaded["messages"]) == 2
    assert loaded["messages"][1]["artifacts"][0]["filename"] == "chart.png"

    store.delete_session("s-1")
    assert store.get_session("s-1") is None


def test_context_compaction_summarizes_older_turns() -> None:
    mem = ConversationMemory(max_turns=3)
    for i in range(5):
        mem.record_turn("s-compact", f"Question number {i}", f"Detailed answer number {i}")

    info = mem.compaction_info("s-compact")
    assert info["compacted_turns"] >= 2
    assert info["compacted_summary"]
    enriched = mem.build_enriched_prompt("s-compact", "Final question")
    assert "Compacted Summary" in enriched


def test_excel_binary_parser_and_matplotlib_png_chart_capture() -> None:
    wb = Workbook()
    ws = wb.active
    ws.append(["Channel", "Installs", "ROAS"])
    ws.append(["ch-1", 1200, 45.5])
    ws.append(["ch-2", 3400, 62.1])
    buf = io.BytesIO()
    wb.save(buf)

    csv_text, kind = parse_binary_document("report.xlsx", buf.getvalue())
    assert kind == "csv"
    assert "Channel,Installs,ROAS" in csv_text
    assert "ch-2,3400,62.1" in csv_text

    # Generate a real PNG chart via matplotlib inside the isolated temp sandbox
    chart_code = (
        "import matplotlib.pyplot as plt\n"
        "plt.figure(figsize=(4, 3))\n"
        "plt.bar(['ch-1', 'ch-2'], [45.5, 62.1])\n"
        "plt.title('ROAS by Channel')\n"
        "plt.savefig('chart.png', dpi=100, bbox_inches='tight')\n"
        "print('CHART_OK')\n"
    )
    exec_res = execute_python_in_tempdir(chart_code)
    assert exec_res.executed is True
    assert exec_res.returncode == 0
    assert "CHART_OK" in exec_res.stdout
    assert len(exec_res.charts) == 1
    assert exec_res.charts[0].kind == "image"
    assert exec_res.charts[0].content.startswith("data:image/png;base64,")


def test_diagnostics_vram_unload_profiles_and_binary_upload_api(tmp_path: Path) -> None:
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

    diag = routes["/api/diagnostics"]()
    assert "node" in diag
    assert diag["node"]["ram_total_gb"] > 0

    unloaded = routes["/api/pool/unload"]()
    assert unloaded["status"] == "ok"
    assert unloaded["used_memory_gb"] == 0.0

    profiles = routes["/api/profiles"]()
    ids = [p["id"] for p in profiles["profiles"]]
    assert {"general", "analyst", "developer", "writer"}.issubset(set(ids))

    wb = Workbook()
    ws = wb.active
    ws.append(["A", "B"])
    ws.append(["x", 10])
    buf = io.BytesIO()
    wb.save(buf)

    up = routes["/api/upload/binary"](
        UploadBinaryRequest(
            session_id="s-bin",
            filename="mini.xlsx",
            content_base64=base64.b64encode(buf.getvalue()).decode("ascii"),
        )
    )
    assert up["status"] == "ok"
    assert up["ui_artifact"]["kind"] == "csv"

    comp = routes["/api/session/compact"](SessionResetRequest(session_id="s-bin"))
    assert comp["status"] == "ok"


def test_plt_show_hook_and_extract_best_python_block() -> None:
    mixed_markdown = (
        "First install:\n```bash\npip install matplotlib\n```\n"
        "Then run:\n```python\n"
        "import matplotlib.pyplot as plt\n"
        "plt.plot([1, 2, 3], [4, 5, 6])\n"
        "plt.show()\n"
        "```\n"
    )
    code = extract_best_python_block(mixed_markdown)
    assert code is not None
    assert "plt.show()" in code
    assert "pip install" not in code

    # Even without plt.savefig(), our plt.show() hook must capture chart_1.png
    res = execute_python_in_tempdir(code)
    assert res.executed is True
    assert res.returncode == 0
    assert len(res.charts) == 1
    assert res.charts[0].filename == "chart_1.png"
    assert res.charts[0].content.startswith("data:image/png;base64,")


def test_coder_self_healing_retry_fixes_broken_chart_script() -> None:
    class _SelfHealingTestBackend(InferenceBackend):
        def __init__(self) -> None:
            self.loaded: set[str] = set()
            self.coder_calls = 0

        def load(self, model: ModelSpec, profile) -> float:
            self.loaded.add(model.id)
            return 1.0

        def unload(self, model_id: str) -> None:
            self.loaded.discard(model_id)

        def is_loaded(self, model_id: str) -> bool:
            return model_id in self.loaded

        def generate(self, model: ModelSpec, system_prompt: str, user_prompt: str, **kwargs) -> GenerationResult:
            if model.role == SpecialistRole.CODER:
                self.coder_calls += 1
                if self.coder_calls == 1:
                    # First attempt has a KeyError bug
                    content = "```python\nimport csv\nraise KeyError('bad_col')\n```"
                else:
                    # Second attempt (self-healing) fixes it and draws a chart
                    content = (
                        "```python\n"
                        "import matplotlib.pyplot as plt\n"
                        "plt.bar(['A', 'B'], [10, 20])\n"
                        "plt.savefig('chart.png')\n"
                        "print('FIXED_OK')\n"
                        "```"
                    )
            else:
                content = "Chart generated successfully and visible in the Canvas."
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
    backend = _SelfHealingTestBackend()
    with ModelPoolManager(backend, profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool, allow_code_exec=True)
        res = pipeline.run(
            "Draw a chart of the results",
            attached_files={"test.csv": "a,b\n1,2\n"},
            explicit_roles=[SpecialistRole.CODER, SpecialistRole.WRITER],
        )

    assert backend.coder_calls == 2
    assert "chart_png::chart.png" in res.handoff.artifacts
    assert "FIXED_OK" in res.handoff.artifacts.get("coder_execution_output", "")


def test_session_store_persists_uploaded_files_on_disk(tmp_path: Path) -> None:
    store = SessionStore(db_path=tmp_path / "sessions.db")
    store.upsert_session("sess-files", title="Test file")
    store.save_session_file("sess-files", "test.csv", "col1,col2\n1,2\n")

    files = store.load_session_files("sess-files")
    assert "test.csv" in files
    assert "col1,col2" in files["test.csv"]

    store.delete_session("sess-files")
    assert store.load_session_files("sess-files") == {}


def test_vision_image_upload_and_pipeline_auto_routes_to_vision(tmp_path: Path) -> None:
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_1_CONSUMER,
        models_dir=tmp_path,
        bin_dir=tmp_path,
        db_path=tmp_path / "sessions.db",
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    # Minimal 1x1 PNG bytes
    tiny_png = base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").decode("ascii")
    up = routes["/api/upload/binary"](
        UploadBinaryRequest(
            session_id="s-vis",
            filename="screen.png",
            content_base64=tiny_png,
        )
    )
    assert up["status"] == "ok"
    assert up["ui_artifact"]["kind"] == "image"
    assert up["ui_artifact"]["content"].startswith("data:image/png;base64,")

    # Pipeline with attached image must auto-route to SpecialistRole.VISION
    profile = HardwareProfiler.classify(
        os_name="Windows",
        cpu_arch="AMD64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_gb=16.0,
        ram_available_gb=12.0,
    )
    registry = ModelRegistry.load_default()
    from localmesh.runtime.backend import MockBackend

    with ModelPoolManager(MockBackend(), profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool)
        res = pipeline.run(
            "What is in this screenshot?",
            attached_images=[up["ui_artifact"]["content"]],
        )
    assert res.steps[0].role == SpecialistRole.VISION
    assert "Visual analysis" in res.final_answer
