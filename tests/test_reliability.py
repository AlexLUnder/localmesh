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


def test_pool_stats_do_not_wait_for_a_model_load(tmp_path: Path) -> None:
    import threading
    import time

    from localmesh.hardware.profiler import HardwareProfiler
    from localmesh.runtime.backend import MockBackend
    from localmesh.runtime.pool import ModelPoolManager

    pool = ModelPoolManager(MockBackend(), HardwareProfiler.detect())
    first = pool.stats()
    held = threading.Event()

    def long_load() -> None:  # what backend.load does inside the pool lock
        with pool._cond:
            held.set()
            time.sleep(1.5)

    threading.Thread(target=long_load, daemon=True).start()
    held.wait(2)
    t0 = time.perf_counter()
    snap = pool.stats()
    assert time.perf_counter() - t0 < 1.0 and snap.loaded_model_ids == first.loaded_model_ids
    a = HardwareProfiler.live_telemetry()
    assert HardwareProfiler.live_telemetry() is a  # cached: no nvidia-smi per /health call


def test_engine_install_is_pinned_digest_checked_and_rolls_back(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import io
    import platform
    import tarfile
    import zipfile

    import pytest

    from localmesh.runtime import downloader as dl

    if platform.system().lower() == "windows":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("llama-server.exe", b"new engine")
        name, data = f"llama-{dl.LLAMA_CPP_TAG}-bin-win-cpu-x64.zip", buf.getvalue()
    else:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            info = tarfile.TarInfo("build/bin/llama-server")
            payload = b"new engine"
            info.size = len(payload)
            t.addfile(info, io.BytesIO(payload))
        osname = "macos" if platform.system() == "Darwin" else "ubuntu"
        arch = "arm64" if platform.machine().lower() in {"arm64", "aarch64"} else "x64"
        name, data = f"llama-{dl.LLAMA_CPP_TAG}-bin-{osname}-{arch}.tar.gz", buf.getvalue()
    seen: list[str] = []
    digest = {"v": "sha256:" + hashlib.sha256(data).hexdigest()}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url):
            seen.append(url)

            class R:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"tag_name": dl.LLAMA_CPP_TAG,
                            "assets": [{"name": name, "browser_download_url": "x", "digest": digest["v"]}]}
            return R()

    monkeypatch.setattr(dl.httpx, "Client", FakeClient)
    monkeypatch.setattr(dl, "_download_to_memory", lambda url, progress_callback=None: data)
    monkeypatch.setattr(dl, "select_release_assets", lambda assets, **k: assets)
    binary = tmp_path / dl.binary_filename()
    binary.write_bytes(b"old engine")
    res = dl.install_llama_server(bin_dir=tmp_path, force=True, prefer_cuda=False)
    assert seen[0].endswith(f"/tags/{dl.LLAMA_CPP_TAG}") and res.release_tag == dl.LLAMA_CPP_TAG
    assert binary.read_bytes() == b"new engine" and (tmp_path / "previous" / dl.binary_filename()).read_bytes() == b"old engine"
    digest["v"] = "sha256:" + "0" * 64
    with pytest.raises(dl.DownloadIntegrityError):
        dl.install_llama_server(bin_dir=tmp_path, force=True, prefer_cuda=False)
    assert binary.read_bytes() == b"new engine"  # nothing replaced by a tampered archive


def test_reply_ceiling_follows_the_context_window(monkeypatch) -> None:
    from localmesh.runtime.tuner import RuntimeTuner

    monkeypatch.delenv("LOCALMESH_MAX_OUTPUT_TOKENS", raising=False)
    assert RuntimeTuner.max_output_cap(131072) == 32768  # Qwen's recommendation fits in a 128K window
    assert RuntimeTuner.max_output_cap(65536) == 16384
    monkeypatch.setenv("LOCALMESH_MAX_OUTPUT_TOKENS", "8192")
    assert RuntimeTuner.max_output_cap(131072) == 8192
