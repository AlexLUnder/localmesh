"""Phase B: logs on disk, runs that fail early do not leak, the build is identifiable."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh.api import create_app


def test_logs_go_to_files_and_engine_logs_keep_the_previous_run() -> None:
    from localmesh import logs

    path = logs.setup_logging("debug")
    logging.getLogger("localmesh.test").warning("hello log file")
    for h in logging.getLogger("localmesh").handlers:
        h.flush()
    assert path.parent == Path.home() / ".localmesh" / "logs" and "hello log file" in path.read_text(encoding="utf-8")
    first = logs.engine_log_path("qwen/4:b")
    first.write_text("run 1", encoding="utf-8")
    second = logs.engine_log_path("qwen/4:b")
    assert second == first and not second.exists() and first.with_suffix(".log.1").read_text() == "run 1"


def test_a_run_that_fails_before_starting_does_not_stay_running(tmp_path: Path) -> None:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path)
    c = TestClient(app)
    r = c.post("/api/run/stream", json={"prompt": "hi", "session_id": "s1", "roles": ["not-a-role"]})
    assert "error" in r.text and "Invalid specialist role" in r.text
    assert c.get("/health").json()["active_jobs"] == 0


def test_build_info_names_the_version(tmp_path: Path) -> None:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path, bin_dir=tmp_path)
    build = TestClient(app).get("/api/system").json()["build"]
    assert build["version"] and build["label"].startswith(build["version"])
