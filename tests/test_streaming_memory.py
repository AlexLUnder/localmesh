"""Tests for multi-turn ConversationMemory, local document RAG excerpts, and upload/reset API."""

from __future__ import annotations

from pathlib import Path

from localmesh.api import SessionResetRequest, UploadDocumentRequest, create_app
from localmesh.hardware.profiler import HardwareTier
from localmesh.orchestrator.memory import ConversationMemory


def test_conversation_memory_compresses_turns_and_extracts_doc_excerpts() -> None:
    mem = ConversationMemory(max_turns=3, max_history_chars=900, max_doc_chars=800)
    sid = "sess-1"

    mem.record_turn(sid, "What is LocalMesh?", "LocalMesh orchestrates specialized local models with hot-swap.")
    mem.add_document(
        sid,
        "sales.csv",
        "month,revenue,costs\njanuary,12000,7000\nfebruary,15500,8200\nmarch,19000,9100\n",
    )

    enriched = mem.build_enriched_prompt(sid, "What is march revenue in the CSV?")
    assert "CONVERSATION HISTORY" in enriched
    assert "ATTACHED LOCAL DOCUMENTS" in enriched
    assert "sales.csv" in enriched
    assert "19000" in enriched

    mem.clear(sid)
    assert mem.build_enriched_prompt(sid, "Hello") == "Hello"


def test_upload_and_session_reset_endpoints(tmp_path: Path) -> None:
    app = create_app(
        mock=True,
        override_tier=HardwareTier.TIER_0_ULTRALIGHT,
        models_dir=tmp_path,
        bin_dir=tmp_path,
    )
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

    up = routes["/api/upload"](
        UploadDocumentRequest(
            session_id="sess-test",
            filename="notes.txt",
            content="LocalMesh runs offline even on 4 GB of RAM.",
        )
    )
    assert up["status"] == "ok"
    assert up["filename"] == "notes.txt"

    rst = routes["/api/session/reset"](SessionResetRequest(session_id="sess-test"))
    assert rst["status"] == "ok"
