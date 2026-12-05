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


def test_library_is_bounded_and_rejects_bad_names(tmp_path: Path) -> None:
    import pytest

    from localmesh.storage.library import LibraryError, MediaLibrary, sweep_old_dirs

    lib = MediaLibrary(tmp_path / "lib", max_items=3)
    ids = [lib.add("image", f"p{i}", {"image.png": b"x" * 10})["id"] for i in range(5)]
    assert [m["id"] for m in lib.list()] == ids[:1:-1]  # the 3 newest survive
    with pytest.raises(LibraryError):
        lib.add("image", "p", {"../evil.png": b"x"})
    with pytest.raises(LibraryError):
        lib.file_path("../x", "image.png")
    old = tmp_path / "ws" / "old"
    old.mkdir(parents=True)
    import os
    import time

    os.utime(old, (time.time() - 10 * 86400,) * 2)
    (tmp_path / "ws" / "new").mkdir()
    assert sweep_old_dirs(tmp_path / "ws", max_age_s=7 * 86400) == 1 and (tmp_path / "ws" / "new").exists()
