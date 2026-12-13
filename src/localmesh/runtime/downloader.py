"""Automatic downloader for llama-server binaries and HuggingFace GGUF models."""

from __future__ import annotations

import hashlib
import io
import os
import re
import threading
import platform
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Callable, Optional

import httpx
from pydantic import BaseModel

from localmesh.registry.catalog import ModelSpec


LLAMA_CPP_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
LLAMA_CPP_TAG_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
#: the llama.cpp build LocalMesh is tested with (gpu-node, 2026-12-05). Installs and updates use it unless
#: LOCALMESH_ENGINE_TAG says otherwise ("latest" = the newest release, untested)
LLAMA_CPP_TAG = "b12969"


def engine_tag() -> str:
    return (os.environ.get("LOCALMESH_ENGINE_TAG") or LLAMA_CPP_TAG).strip()

ProgressCallback = Callable[[int, int], None]


class DownloadCancelled(Exception):
    """Raised when a download is cancelled; the .part file is kept so it can resume later."""


class DownloadIntegrityError(Exception):
    """The downloaded file does not match the size/SHA-256 published by the server."""


# One writer per destination file inside this process (two clicks / two models sharing a GGUF).
_FILE_LOCKS: dict[str, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _file_lock(path: Path) -> threading.Lock:
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(str(path.resolve()), threading.Lock())


def _expected_sha256(resp: httpx.Response) -> Optional[str]:
    """Hugging Face publishes the LFS SHA-256 as X-Linked-ETag on the resolve redirect."""
    for r in [*resp.history, resp]:
        for header in ("x-linked-etag", "etag"):
            raw = (r.headers.get(header) or "").strip().strip('"').lower()
            if raw.startswith("w/"):
                raw = raw[2:].strip('"')
            if _SHA256_RE.match(raw):
                return raw
    return None


class EngineInstallResult(BaseModel):
    """Result of locating or installing llama-server."""

    binary_path: Path
    source: str
    already_installed: bool
    release_tag: Optional[str] = None


class ModelDownloadResult(BaseModel):
    """Result of locating or downloading a GGUF model."""

    model_id: str
    file_path: Path
    size_bytes: int
    already_downloaded: bool


def default_localmesh_dir() -> Path:
    return Path.home() / ".localmesh"


def default_models_dir() -> Path:
    return default_localmesh_dir() / "models"


def default_bin_dir() -> Path:
    return default_localmesh_dir() / "bin"


def binary_filename() -> str:
    return "llama-server.exe" if platform.system().lower() == "windows" else "llama-server"


def rpc_binary_filename() -> str:
    return "rpc-server.exe" if platform.system().lower() == "windows" else "rpc-server"


def find_llama_server(bin_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate an existing llama-server binary in bin_dir or system PATH."""
    target_dir = bin_dir or default_bin_dir()
    local_candidate = target_dir / binary_filename()
    if local_candidate.exists():
        return local_candidate

    from_path = shutil.which("llama-server")
    if from_path:
        return Path(from_path)
    return None


def find_rpc_server(bin_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate an existing llama.cpp rpc-server binary in bin_dir or system PATH."""
    target_dir = bin_dir or default_bin_dir()
    local_candidate = target_dir / rpc_binary_filename()
    if local_candidate.exists():
        return local_candidate

    from_path = shutil.which("rpc-server")
    if from_path:
        return Path(from_path)
    return None


def select_release_assets(
    assets: list[dict],
    *,
    os_name: Optional[str] = None,
    arch: Optional[str] = None,
    prefer_cuda: bool = True,
    prefer_vulkan: bool = False,
) -> list[dict]:
    """Pick the best prebuilt llama.cpp release archive(s) for this OS/arch/GPU.

    On Windows with CUDA, llama.cpp distributes both the main CUDA binary zip and
    a separate `cudart-llama-bin-win-cuda-*` runtime DLL zip; both are returned when present.
    """
    system = (os_name or platform.system()).lower()
    machine = (arch or platform.machine()).lower()
    is_arm = machine in {"arm64", "aarch64"}

    archive_assets = [
        a
        for a in assets
        if str(a.get("name", "")).lower().endswith((".zip", ".tar.gz", ".tgz"))
    ]

    def _find_matching(substrings: list[str], *, exclude: tuple[str, ...] = ("cudart",)) -> Optional[dict]:
        for asset in archive_assets:
            name = str(asset.get("name", "")).lower()
            if any(ex in name for ex in exclude):
                continue
            if all(sub in name for sub in substrings):
                return asset
        return None

    if system == "windows":
        arch_tag = "arm64" if is_arm else "x64"
        if prefer_cuda and not is_arm:
            # Prefer CUDA 12.x first, then any CUDA build
            main_cuda = _find_matching(["bin-win-cuda-12", arch_tag]) or _find_matching(["bin-win-cuda", arch_tag])
            if main_cuda:
                selected = [main_cuda]
                # Find matching cudart DLL bundle if distributed separately
                cuda_ver = "12" if "cuda-12" in main_cuda["name"].lower() else "cuda"
                cudart = _find_matching(["cudart", "win", cuda_ver, arch_tag], exclude=())
                if cudart:
                    selected.append(cudart)
                return selected

        vulkan = _find_matching(["bin-win-vulkan", arch_tag])
        if vulkan:
            return [vulkan]

        cpu = _find_matching(["bin-win-cpu", arch_tag]) or _find_matching(["bin-win-avx2", arch_tag])
        if cpu:
            return [cpu]

    elif system == "darwin":
        arch_tag = "arm64" if is_arm else "x64"
        mac = _find_matching(["bin-macos", arch_tag])
        if mac:
            return [mac]

    elif system == "linux":
        arch_tag = "arm64" if is_arm else "x64"
        if prefer_vulkan:
            vulkan = _find_matching(["bin-ubuntu-vulkan", arch_tag]) or _find_matching(["bin-linux-vulkan", arch_tag])
            if vulkan:
                return [vulkan]
        linux = _find_matching(["bin-ubuntu", arch_tag]) or _find_matching(["bin-linux", arch_tag])
        if linux:
            return [linux]

    return []


def install_llama_server(
    *,
    bin_dir: Optional[Path] = None,
    prefer_cuda: bool = True,
    prefer_vulkan: bool = False,
    force: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> EngineInstallResult:
    """Download and extract the pinned prebuilt llama-server (see LLAMA_CPP_TAG) into bin_dir.

    Each archive is checked against the SHA-256 digest GitHub publishes for it; the previous engine is kept in
    bin_dir/previous and restored if the new one does not unpack correctly."""
    target_dir = bin_dir or default_bin_dir()
    if not force:
        existing = find_llama_server(target_dir)
        if existing:
            return EngineInstallResult(
                binary_path=existing,
                source="existing",
                already_installed=True,
            )

    target_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "localmesh/0.1"}

    wanted = engine_tag()
    url = LLAMA_CPP_RELEASES_API if wanted.lower() == "latest" else LLAMA_CPP_TAG_API.format(tag=wanted)
    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        releases = resp.json()

    if isinstance(releases, dict):
        releases = [releases]

    tag = "latest"
    assets: list[dict] = []
    for release in releases:
        candidate_assets = select_release_assets(
            release.get("assets", []),
            prefer_cuda=prefer_cuda,
            prefer_vulkan=prefer_vulkan,
        )
        if candidate_assets:
            tag = str(release.get("tag_name", "latest"))
            assets = candidate_assets
            break

    if not assets:
        raise RuntimeError(
            f"No compatible prebuilt llama.cpp archive found in recent releases "
            f"for {platform.system()}/{platform.machine()}."
        )

    archives: list[tuple[dict, bytes]] = []
    for asset in assets:  # everything downloaded and verified before anything is replaced
        raw_bytes = _download_to_memory(asset["browser_download_url"], progress_callback=progress_callback)
        digest = str(asset.get("digest") or "")
        if digest.startswith("sha256:") and hashlib.sha256(raw_bytes).hexdigest() != digest.split(":", 1)[1].lower():
            raise DownloadIntegrityError(f"{asset.get('name')} does not match the SHA-256 published by GitHub.")
        archives.append((asset, raw_bytes))

    previous = target_dir / "previous"
    old_binary = target_dir / binary_filename()
    if old_binary.exists():  # keep the current engine (its files, not subfolders such as openscad-*) for rollback
        shutil.rmtree(previous, ignore_errors=True)
        previous.mkdir(parents=True)
        for f in target_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, previous / f.name)
    try:
        for asset, raw_bytes in archives:
            _extract_archive_flat(raw_bytes, target_dir, filename=str(asset.get("name", "")))
        binary = target_dir / binary_filename()
        if not binary.exists():
            raise RuntimeError(f"Extracted archive did not contain '{binary_filename()}' in {target_dir}.")
    except Exception:
        if previous.is_dir():
            for f in previous.iterdir():
                shutil.copy2(f, target_dir / f.name)
        raise

    if platform.system().lower() != "windows":
        os.chmod(binary, 0o755)

    return EngineInstallResult(
        binary_path=binary,
        source=assets[0]["name"],
        already_installed=False,
        release_tag=tag,
    )


def hf_download_url(model: ModelSpec) -> str:
    return model.hf_file_url(model.filename)


def download_model(
    model: ModelSpec,
    *,
    models_dir: Optional[Path] = None,
    force: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
    client: Optional[httpx.Client] = None,
    cancel_event: Optional[threading.Event] = None,
) -> ModelDownloadResult:
    """Download a GGUF model (and optional mmproj projector) from HuggingFace atomically.

    Interrupted downloads resume from the .part file; files are verified against the SHA-256 that
    Hugging Face publishes; setting `cancel_event` stops the transfer (keeping the .part).
    """
    target_dir = models_dir or default_models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    from localmesh.runtime.local_import import resolve_model_file

    dest = target_dir / model.filename
    resolved_main = resolve_model_file(target_dir, model.filename)
    # split GGUFs: llama-server opens part 1 and finds the other parts next to it
    extra_parts = model.part_filenames()[1:]
    missing_parts = [
        name
        for name in extra_parts
        if force or not ((resolved_main.parent / name).exists() and (resolved_main.parent / name).stat().st_size > 0)
    ]
    main_exists = resolved_main.exists() and resolved_main.stat().st_size > 0 and not force and not missing_parts
    local_mmproj = model.local_mmproj_filename()
    mmproj_dest = (target_dir / local_mmproj) if local_mmproj else None
    mmproj_needed = bool(
        mmproj_dest is not None and (force or not (mmproj_dest.exists() and mmproj_dest.stat().st_size > 0))
    )

    if main_exists and not mmproj_needed:
        return ModelDownloadResult(
            model_id=model.id,
            file_path=resolved_main,
            size_bytes=resolved_main.stat().st_size,
            already_downloaded=True,
        )

    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0),
        follow_redirects=True,
        headers={"User-Agent": "localmesh/0.1"},
    )

    def _stream_file(
        url: str, target_path: Path, *, report_progress: bool, on_progress: Optional[ProgressCallback] = None
    ) -> None:
        """Download to <name>.part with HTTP Range resume, SHA-256 verification and cancellation."""
        part_path = target_dir / f"{target_path.name}.part"
        lock = _file_lock(target_path)
        if not lock.acquire(timeout=1.0):
            raise RuntimeError(f"'{target_path.name}' is already being downloaded.")
        try:
            offset = part_path.stat().st_size if part_path.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with http.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416:  # .part already complete (or stale): start over
                    part_path.unlink(missing_ok=True)
                    offset = 0
                    resp.close()
                    return _stream_file(url, target_path, report_progress=report_progress, on_progress=on_progress)
                resp.raise_for_status()
                resumed = offset > 0 and resp.status_code == 206
                if not resumed:
                    offset = 0
                length = int(resp.headers.get("content-length", "0") or 0)
                total = offset + length if length else 0
                expected_sha = _expected_sha256(resp)
                hasher = hashlib.sha256() if expected_sha else None
                if hasher is not None and resumed:
                    with part_path.open("rb") as existing:
                        for block in iter(lambda: existing.read(1024 * 1024), b""):
                            hasher.update(block)
                downloaded = offset
                with part_path.open("ab" if resumed else "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if cancel_event is not None and cancel_event.is_set():
                            raise DownloadCancelled(f"Download of '{target_path.name}' cancelled.")
                        if not chunk:
                            continue
                        f.write(chunk)
                        if hasher is not None:
                            hasher.update(chunk)
                        downloaded += len(chunk)
                        cb = on_progress or progress_callback
                        if report_progress and cb:
                            cb(downloaded, total)
            if total and downloaded != total:
                raise DownloadIntegrityError(
                    f"'{target_path.name}' is incomplete ({downloaded} of {total} bytes); retry to resume."
                )
            if hasher is not None and expected_sha and hasher.hexdigest() != expected_sha:
                part_path.unlink(missing_ok=True)
                raise DownloadIntegrityError(
                    f"SHA-256 mismatch for '{target_path.name}' (expected {expected_sha[:12]}..., got "
                    f"{hasher.hexdigest()[:12]}...). The corrupt file was deleted; download it again."
                )
            part_path.replace(target_path)
            if hasher is not None and expected_sha:
                from localmesh.runtime.gguf_meta import write_sha256_sidecar

                write_sha256_sidecar(target_path, expected_sha)
        except httpx.HTTPStatusError:
            # Wrong URL / auth problem: a partial file is useless
            part_path.unlink(missing_ok=True)
            raise
        finally:
            lock.release()

    try:
        if not main_exists:
            names = [model.filename, *extra_parts]
            done_before = 0
            for name in names:
                part_dest = target_dir / name
                if part_dest.exists() and part_dest.stat().st_size > 0 and not force:
                    done_before += part_dest.stat().st_size
                    continue

                def _part_progress(done: int, total: int, _base: int = done_before) -> None:
                    if progress_callback:
                        progress_callback(_base + done, _base + total if total else 0)

                _stream_file(model.hf_file_url(name), part_dest, report_progress=True, on_progress=_part_progress)
                done_before += part_dest.stat().st_size if part_dest.exists() else 0
        if mmproj_needed and mmproj_dest is not None and model.mmproj_filename:
            mmproj_url = f"https://huggingface.co/{model.hf_repo}/resolve/main/{model.mmproj_filename}"
            _stream_file(mmproj_url, mmproj_dest, report_progress=main_exists)
    finally:
        if owns_client:
            http.close()

    final_path = dest if dest.exists() else resolve_model_file(target_dir, model.filename)
    return ModelDownloadResult(
        model_id=model.id,
        file_path=final_path,
        size_bytes=final_path.stat().st_size if final_path.exists() else 0,
        already_downloaded=False,
    )


def _download_to_memory(url: str, *, progress_callback: Optional[ProgressCallback] = None) -> bytes:
    buf = io.BytesIO()
    with httpx.Client(
        timeout=httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0),
        follow_redirects=True,
        headers={"User-Agent": "localmesh/0.1"},
    ) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", "0") or 0)
            downloaded = 0
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                if not chunk:
                    continue
                buf.write(chunk)
                downloaded += len(chunk)
                if progress_callback:
                    progress_callback(downloaded, total)
    return buf.getvalue()


def _extract_archive_flat(archive_bytes: bytes, target_dir: Path, *, filename: str = "") -> None:
    """Extract executables and shared libraries flat into target_dir (supports .zip and .tar.gz)."""
    keep_exts = {".exe", ".dll", ".so", ".dylib", ".metal"}
    keep_names = {"llama-server", "llama-cli", "rpc-server"}

    lower_name = filename.lower()
    is_tar = lower_name.endswith((".tar.gz", ".tgz")) or (
        not lower_name.endswith(".zip") and not archive_bytes.startswith(b"PK")
    )

    if is_tar:
        symlinks: list[tuple[str, str]] = []
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tf:
            for member in tf.getmembers():
                member_name = Path(member.name).name
                suffix = Path(member_name).suffix.lower()
                wanted = suffix in keep_exts or member_name in keep_names or ".so." in member_name or ".dylib" in member_name
                if not wanted:
                    continue
                if member.issym():
                    symlinks.append((member_name, Path(member.linkname).name))
                    continue
                if not member.isfile():
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
                dest = target_dir / member_name
                if dest.is_symlink():
                    dest.unlink()
                with src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if member_name in keep_names and platform.system().lower() != "windows":
                    os.chmod(dest, 0o755)
        for link_name, link_target in symlinks:
            link_dest = target_dir / link_name
            if link_dest.exists() or link_dest.is_symlink():
                link_dest.unlink()
            try:
                os.symlink(link_target, link_dest)
            except OSError:
                target_file = target_dir / link_target
                if target_file.exists():
                    shutil.copy2(target_file, link_dest)
        return

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = Path(info.filename).name
            suffix = Path(member_name).suffix.lower()
            if suffix in keep_exts or member_name in keep_names or ".so." in member_name:
                dest = target_dir / member_name
                with zf.open(info) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if member_name in keep_names and platform.system().lower() != "windows":
                    os.chmod(dest, 0o755)
