"""Unit tests for llama-server and HuggingFace GGUF downloader."""

from __future__ import annotations

from pathlib import Path

import httpx

from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import LlamaServerBackend
from localmesh.runtime.downloader import (
    binary_filename,
    download_model,
    find_llama_server,
    select_release_assets,
)


def test_select_release_assets_windows_cuda_and_cpu() -> None:
    sample_assets = [
        {"name": "llama-b5000-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cuda.zip"},
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cudart.zip"},
        {"name": "llama-b5000-bin-win-vulkan-x64.zip", "browser_download_url": "https://example/vulkan.zip"},
        {"name": "llama-b5000-bin-win-cpu-x64.zip", "browser_download_url": "https://example/cpu.zip"},
        {"name": "llama-b5000-bin-macos-arm64.zip", "browser_download_url": "https://example/mac.zip"},
    ]

    cuda_selected = select_release_assets(sample_assets, os_name="Windows", arch="AMD64", prefer_cuda=True)
    assert [a["name"] for a in cuda_selected] == [
        "llama-b5000-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]

    non_cuda = select_release_assets(sample_assets, os_name="Windows", arch="AMD64", prefer_cuda=False)
    assert [a["name"] for a in non_cuda] == ["llama-b5000-bin-win-vulkan-x64.zip"]

    mac = select_release_assets(sample_assets, os_name="Darwin", arch="arm64", prefer_cuda=False)
    assert [a["name"] for a in mac] == ["llama-b5000-bin-macos-arm64.zip"]

    linux_assets = [
        {"name": "llama-b5000-bin-ubuntu-x64.zip", "browser_download_url": "https://example/lin-cpu.zip"},
        {"name": "llama-b5000-bin-ubuntu-vulkan-x64.zip", "browser_download_url": "https://example/lin-vk.zip"},
    ]
    lin_vk = select_release_assets(linux_assets, os_name="Linux", arch="x86_64", prefer_cuda=False, prefer_vulkan=True)
    assert [a["name"] for a in lin_vk] == ["llama-b5000-bin-ubuntu-vulkan-x64.zip"]


def test_download_model_atomic_and_skips_existing(tmp_path: Path) -> None:
    registry = ModelRegistry.load_default()
    model = registry.by_role(SpecialistRole.ROUTER)[0]
    payload = b"GGUF_MOCK_WEIGHTS_1234567890"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
        )

    transport = httpx.MockTransport(handler)
    progress_updates: list[tuple[int, int]] = []

    with httpx.Client(transport=transport) as client:
        res1 = download_model(
            model,
            models_dir=tmp_path,
            progress_callback=lambda done, total: progress_updates.append((done, total)),
            client=client,
        )
        assert res1.already_downloaded is False
        assert res1.size_bytes == len(payload)
        assert res1.file_path.read_bytes() == payload
        assert calls == 1
        assert progress_updates[-1] == (len(payload), len(payload))

        # Second call should skip download completely
        res2 = download_model(model, models_dir=tmp_path, client=client)
        assert res2.already_downloaded is True
        assert calls == 1


def test_find_llama_server_discovers_local_bin_dir(tmp_path: Path) -> None:
    fake_bin = tmp_path / binary_filename()
    fake_bin.write_bytes(b"binary")

    found = find_llama_server(tmp_path)
    assert found == fake_bin

    backend = LlamaServerBackend(bin_dir=tmp_path, models_dir=tmp_path)
    assert backend.server_binary == str(fake_bin)


def test_download_vision_model_fetches_mmproj_even_if_base_gguf_exists(tmp_path: Path) -> None:
    registry = ModelRegistry.load_default()
    vision = registry.get("gemma-4-e4b-vision")
    assert vision.mmproj_filename is not None
    local_mmproj = vision.local_mmproj_filename()
    assert local_mmproj is not None

    # Pre-create the shared base GGUF (as if gemma-4-e4b-writer was already downloaded)
    base_file = tmp_path / vision.filename
    base_file.write_bytes(b"EXISTING_BASE_GGUF")

    fetched_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        fetched_urls.append(str(request.url))
        return httpx.Response(200, content=b"MMPROJ_DATA", headers={"content-length": "11"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = download_model(vision, models_dir=tmp_path, client=client)
        assert res.already_downloaded is False
        assert (tmp_path / local_mmproj).read_bytes() == b"MMPROJ_DATA"
        assert len(fetched_urls) == 1
        assert vision.mmproj_filename in fetched_urls[0]

        # Now both exist -> second call skips cleanly
        res2 = download_model(vision, models_dir=tmp_path, client=client)
        assert res2.already_downloaded is True
        assert len(fetched_urls) == 1


def test_select_and_extract_macos_arm64_tar_gz(tmp_path: Path) -> None:
    import io
    import tarfile
    from localmesh.runtime.downloader import _extract_archive_flat

    assets = [
        {"name": "llama-b9000-bin-macos-arm64.tar.gz", "browser_download_url": "https://example.test/mac.tar.gz"},
        {"name": "llama-b9000-bin-macos-x64.tar.gz", "browser_download_url": "https://example.test/mac-x64.tar.gz"},
    ]
    picked = select_release_assets(assets, os_name="Darwin", arch="arm64")
    assert len(picked) == 1
    assert picked[0]["name"] == "llama-b9000-bin-macos-arm64.tar.gz"

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = b"FAKE_LLAMA_SERVER_MAC_BINARY"
        info = tarfile.TarInfo(name="build/bin/llama-server")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

        dylib = b"FAKE_DYLIB_BYTES"
        dinfo = tarfile.TarInfo(name="build/bin/libllama-common.1.0.9000.dylib")
        dinfo.size = len(dylib)
        tf.addfile(dinfo, io.BytesIO(dylib))

        sinfo = tarfile.TarInfo(name="build/bin/libllama-common.1.dylib")
        sinfo.type = tarfile.SYMTYPE
        sinfo.linkname = "libllama-common.1.0.9000.dylib"
        tf.addfile(sinfo)
    _extract_archive_flat(buf.getvalue(), tmp_path, filename="llama-b9000-bin-macos-arm64.tar.gz")
    assert (tmp_path / "llama-server").read_bytes() == b"FAKE_LLAMA_SERVER_MAC_BINARY"
    assert (tmp_path / "libllama-common.1.dylib").read_bytes() == b"FAKE_DYLIB_BYTES"


def test_download_resumes_from_part_and_verifies_sha256(tmp_path: Path) -> None:
    import hashlib

    registry = ModelRegistry.load_default()
    model = registry.by_role(SpecialistRole.ROUTER)[0]
    payload = b"0123456789" * 1000
    sha = hashlib.sha256(payload).hexdigest()
    (tmp_path / f"{model.filename}.part").write_bytes(payload[:4000])
    seen_ranges: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range", "")
        seen_ranges.append(rng)
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        body = payload[start:]
        return httpx.Response(
            206 if start else 200,
            content=body,
            headers={"content-length": str(len(body)), "x-linked-etag": f'"{sha}"'},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = download_model(model, models_dir=tmp_path, client=client)
    assert seen_ranges == ["bytes=4000-"]
    assert res.file_path.read_bytes() == payload


def test_download_sha_mismatch_deletes_file(tmp_path: Path) -> None:
    import pytest

    from localmesh.runtime.downloader import DownloadIntegrityError

    registry = ModelRegistry.load_default()
    model = registry.by_role(SpecialistRole.ROUTER)[0]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"tampered", headers={"content-length": "8", "x-linked-etag": "a" * 64})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DownloadIntegrityError):
            download_model(model, models_dir=tmp_path, client=client)
    assert not (tmp_path / model.filename).exists()
    assert not (tmp_path / f"{model.filename}.part").exists()


def test_download_cancel_keeps_part_for_resume(tmp_path: Path) -> None:
    import threading

    import pytest

    from localmesh.runtime.downloader import DownloadCancelled

    registry = ModelRegistry.load_default()
    model = registry.by_role(SpecialistRole.ROUTER)[0]
    cancel = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * (1024 * 1024), headers={"content-length": str(1024 * 1024)})

    def progress(done: int, total: int) -> None:
        cancel.set()

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DownloadCancelled):
            download_model(model, models_dir=tmp_path, client=client, progress_callback=progress, cancel_event=cancel)
    assert (tmp_path / f"{model.filename}.part").exists()
    assert not (tmp_path / model.filename).exists()


def test_api_download_jobs_dedupe_shared_gguf_and_cancel(tmp_path: Path, monkeypatch) -> None:
    """Two roles sharing a GGUF share one job; cancel stops it; the list survives for re-attach."""
    import threading
    import time

    import localmesh.routes_models as routes_models
    from localmesh.api import PullModelRequest, create_app
    from localmesh.hardware.profiler import HardwareTier
    from localmesh.runtime.downloader import DownloadCancelled

    started: list[str] = []
    release = threading.Event()

    def fake_download(model, *, models_dir=None, progress_callback=None, cancel_event=None, **kw):
        started.append(model.id)
        for i in range(200):
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelled("x")
            if progress_callback:
                progress_callback(i * 1024 * 1024, 200 * 1024 * 1024)
            if release.wait(0.01):
                break
        raise DownloadCancelled("x")

    monkeypatch.setattr(routes_models, "download_model", fake_download)
    app = create_app(mock=True, override_tier=HardwareTier.TIER_1_CONSUMER, models_dir=tmp_path, bin_dir=tmp_path, db_path=tmp_path / "s.db")
    routes = {(r.path, tuple(sorted(getattr(r, "methods", [])))): r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    pull = routes[("/api/models/pull", ("POST",))]
    listing = routes[("/api/models/downloads", ("GET",))]
    cancel = routes[("/api/models/downloads/{model_id}/cancel", ("POST",))]

    registry = ModelRegistry.load_default()
    coder = registry.get("qwen3.5-9b-coder")
    sibling = next(m for m in registry.models if m.filename == coder.filename and m.id != coder.id)
    pull(PullModelRequest(model_id=coder.id))
    pull(PullModelRequest(model_id=sibling.id))
    time.sleep(0.1)
    assert started == [coder.id]  # single writer for the shared file
    jobs = listing()["downloads"]
    assert len(jobs) == 1 and set(jobs[0]["model_ids"]) == {coder.id, sibling.id}
    assert jobs[0]["status"] == "running" and jobs[0]["bytes_total"] > 0
    assert cancel(sibling.id)["cancelled"] == 1
    for _ in range(100):
        if listing()["downloads"][0]["status"] != "running":
            break
        time.sleep(0.02)
    assert listing()["downloads"][0]["status"] == "cancelled"
