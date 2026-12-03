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
