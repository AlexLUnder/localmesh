"""What a model benchmark result was measured on: weights, engine, test version and node (#160).

A result is only valid for the exact combination it was measured with. Model selection uses a result only
when its key equals the key of the model as it is installed now; anything else (an older engine, a
re-downloaded GGUF, a changed test, another machine) is kept and shown, never used to pick models.

  - weights id: the SHA-256 of the GGUF file (of every part, for a split model). Hashing a 20 GB file
    takes a while, so the digest is cached by path + size + modification time in weights_ids.json and a
    file is hashed again only when it changed. Model selection never hashes: it reads the cache only.
  - engine: llama.cpp build (b12969-3f9e2a1), backend (CUDA, Vulkan, Metal, CPU...) and, for a model an
    external llama-server serves, that server's address.
  - test version: TEST_VERSION, bumped whenever the prompts, the checks or the way they are measured change.
  - node: the machine's short name.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel

from localmesh.registry.catalog import ModelSpec

#: bump whenever the benchmark prompts, checks or method change: older results then stop counting.
#: tests/test_bench_keys.py fails when the tasks change and this was not bumped.
TEST_VERSION = 1

#: prefix of a weights id that is a file name, not a digest (a model only an external server holds)
UNHASHED_PREFIX = "name:"
#: the engine build of an external server that answers but does not report one
UNREPORTED_BUILD = "unreported"

_CHUNK = 8 * 1024 * 1024


class BenchKey(BaseModel):
    """Everything a benchmark result depends on. Two results are comparable only with equal keys."""

    weights_id: str = ""
    engine_build: str = ""
    engine_backend: str = ""
    engine_server: str = ""
    test_version: int = 0
    node: str = ""

    @property
    def engine_id(self) -> str:
        parts = [f"llama.cpp {self.engine_build or '?'}", self.engine_backend or "?"]
        if self.engine_server:
            parts.append(self.engine_server)
        return " · ".join(parts)

    @property
    def store_key(self) -> str:
        return "|".join([self.weights_id, self.engine_build, self.engine_backend, self.engine_server,
                         f"t{self.test_version}", self.node])

    def complete(self) -> bool:
        """Every part known: a key with a hole could equal a different setup, so it never counts."""
        return bool(self.weights_id and self.engine_build and self.test_version and self.node)

    def differences(self, other: "BenchKey") -> list[str]:
        """What changed from `other` to this key: weights, engine, test, node."""
        out = []
        if self.weights_id != other.weights_id:
            out.append("weights")
        if (self.engine_build, self.engine_backend, self.engine_server) != (
                other.engine_build, other.engine_backend, other.engine_server):
            out.append("engine")
        if self.test_version != other.test_version:
            out.append("test")
        if self.node != other.node:
            out.append("node")
        return out


def node_name() -> str:
    return (platform.node() or "").split(".")[0][:40] or "this node"


class WeightsHashCache:
    """SHA-256 of model files, cached by path + size + mtime (weights_ids.json), so a big GGUF is hashed once."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._busy: dict[str, threading.Lock] = {}
        self._entries: Optional[dict[str, dict]] = None
        #: number of files actually read (tests check the cache works)
        self.hashed_files = 0

    def _load(self) -> dict[str, dict]:
        if self._entries is None:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self._entries = {k: v for k, v in (raw.get("files") or {}).items() if isinstance(v, dict)}
            except (OSError, ValueError, AttributeError):
                self._entries = {}
        return self._entries

    def _save(self) -> None:
        entries = self._load()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"version": 1, "files": entries}, indent=1), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass  # read-only home: the digest is recomputed next time

    @staticmethod
    def _stamp(file: Path) -> Optional[tuple[int, int]]:
        try:
            st = file.stat()
        except OSError:
            return None
        return st.st_size, st.st_mtime_ns

    def cached(self, file: Path) -> Optional[str]:
        """The digest when the file is unchanged since it was hashed; None otherwise. Never reads the file."""
        stamp = self._stamp(file)
        if stamp is None:
            return None
        with self._lock:
            hit = self._load().get(str(file.resolve()))
        if hit and (hit.get("size"), hit.get("mtime_ns")) == stamp:
            return str(hit.get("sha256") or "") or None
        return None

    def digest(self, file: Path, *, cancel: Optional[threading.Event] = None) -> Optional[str]:
        """The digest, hashing the file only when the cache has no entry for this size and mtime."""
        hit = self.cached(file)
        if hit is not None:
            return hit
        key = str(file.resolve())
        with self._lock:
            busy = self._busy.setdefault(key, threading.Lock())
        with busy:  # two callers on one file: the second waits and takes the first one's result
            hit = self.cached(file)
            if hit is not None:
                return hit
            before = self._stamp(file)
            if before is None:
                return None
            h = hashlib.sha256()
            try:
                with open(file, "rb") as fh:
                    while chunk := fh.read(_CHUNK):
                        if cancel is not None and cancel.is_set():
                            return None
                        h.update(chunk)
            except OSError:
                return None
            self.hashed_files += 1
            if self._stamp(file) != before:
                return None  # written while we read it: the digest describes no real file
            with self._lock:
                entries = self._load()
                entries[key] = {"size": before[0], "mtime_ns": before[1], "sha256": h.hexdigest()}
                for stale in [k for k in entries if k != key and not Path(k).exists()]:
                    entries.pop(stale, None)
                self._save()
            return h.hexdigest()


def combine_digests(digests: list[str]) -> str:
    """One id for a model: the file's digest, or for a split GGUF the digest of its parts' digests."""
    if len(digests) == 1:
        return digests[0]
    return "parts:" + hashlib.sha256("\n".join(digests).encode()).hexdigest()


_BACKEND_NAMES = {"cuda": "CUDA", "vulkan": "Vulkan", "metal": "Metal", "hip": "ROCm", "rocm": "ROCm",
                  "sycl": "SYCL", "musa": "MUSA", "cann": "CANN", "opencl": "OpenCL", "blas": "CPU", "cpu": "CPU"}
_GPU_ORDER = ("CUDA", "ROCm", "Vulkan", "Metal", "SYCL", "MUSA", "CANN", "OpenCL")


def backend_from(version_output: str, bin_dir: Optional[Path]) -> str:
    """The compute backend of a llama.cpp build: what `--version` says it loaded, else the backend libraries
    next to the binary (ggml-cuda.dll, libggml-vulkan.so...). A GPU backend wins over the CPU one."""
    found: set[str] = set()
    for m in re.finditer(r"loaded (\w+) backend", version_output or "", re.IGNORECASE):
        found.add(_BACKEND_NAMES.get(m.group(1).lower(), m.group(1)))
    if not found and bin_dir is not None:
        try:
            names = [p.name.lower() for p in bin_dir.iterdir()]
        except OSError:
            names = []
        for n in names:
            lib = re.match(r"(?:lib)?ggml-([a-z]+)", n)
            if lib and lib.group(1) in _BACKEND_NAMES:
                found.add(_BACKEND_NAMES[lib.group(1)])
    for gpu in _GPU_ORDER:
        if gpu in found:
            return gpu
    if "CPU" in found:
        return "CPU"
    return "Metal" if platform.system() == "Darwin" else ""


def build_from(version_output: str) -> str:
    m = re.search(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", version_output or "")
    return f"b{m.group(1)}-{m.group(2)}" if m else ""


def _version_output(binary: Path) -> str:
    try:
        res = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (res.stdout or "") + (res.stderr or "")


class BenchKeys:
    """Computes the key of a model as installed now. `compute=False` (model selection, page loads) never
    hashes a file nor asks a server; `compute=True` (a benchmark run) fills in what the caches lack."""

    def __init__(
        self,
        *,
        models_dir: Optional[Path],
        bin_dir: Optional[Path],
        cache_path: Path,
        external: Optional[dict[str, Any]] = None,
        node: Optional[str] = None,
        mock: bool = False,
        find_binary: Optional[Callable[[], Optional[Path]]] = None,
        probe: Optional[Callable[[Path], str]] = None,
    ) -> None:
        self.models_dir = models_dir
        self.bin_dir = bin_dir
        self.external = external or {}
        self.node = node or node_name()
        self.mock = mock
        self.hashes = WeightsHashCache(cache_path)
        self._find_binary = find_binary
        #: what `llama-server --version` prints (tests stand in for the binary)
        self._probe = probe or _version_output
        self._engine: dict[str, Any] = {"stamp": None, "build": "", "backend": ""}
        self._engine_lock = threading.Lock()
        self._probing = False
        self._engine_failed: Optional[tuple[Any, float]] = None  # (binary stamp, when) of a probe that gave no build
        self._ext_probing: set[str] = set()
        self._ext_asked: dict[str, float] = {}

    # -- engine --------------------------------------------------------------------------------------------
    def _binary(self) -> Optional[Path]:
        if self._find_binary is not None:
            return self._find_binary()
        from localmesh.runtime.downloader import find_llama_server

        return find_llama_server(self.bin_dir)

    def local_engine(self, *, block: bool = True) -> tuple[str, str]:
        """(build, backend) of the local llama-server, asked once per binary (path + mtime). With block=False
        (model selection) an engine not asked yet is asked in the background and reads as unknown meanwhile."""
        binary = self._binary()
        if binary is None:
            return "", ""
        try:
            stamp = (str(binary), Path(binary).stat().st_mtime_ns)
        except OSError:
            return "", ""
        if self._engine["stamp"] == stamp:
            return self._engine["build"], self._engine["backend"]
        if not block:
            with self._engine_lock:
                failed = self._engine_failed
                if failed and failed[0] == stamp and time.monotonic() - failed[1] < 300.0:
                    return "", ""  # this binary gave no build a moment ago: not asked again on every request
                if not self._probing:
                    self._probing = True
                    threading.Thread(target=self._probe_in_background, daemon=True, name="localmesh-engine-id").start()
            return "", ""
        with self._engine_lock:
            if self._engine["stamp"] == stamp:
                return self._engine["build"], self._engine["backend"]
            out = self._probe(Path(binary))
            build, backend = build_from(out), backend_from(out, Path(binary).parent) or "unknown"
            if build:
                self._engine.update(stamp=stamp, build=build, backend=backend)
                self._engine_failed = None
            else:  # asked again after a back-off (a benchmark run, block=True, always asks)
                self._engine_failed = (stamp, time.monotonic())
            return build, backend

    def _external_build(self, srv: Any) -> str:
        """The external server's build without waiting: read the cached one, else ask it in the background (at most
        once a minute per server), so a restart of LocalMesh or of that server does not make its results stale."""
        known = getattr(srv, "_build", None)
        if known is not None:
            return known or UNREPORTED_BUILD
        url = str(getattr(srv, "base_url", "") or id(srv))
        now = time.monotonic()
        with self._engine_lock:
            if url in self._ext_probing or now - self._ext_asked.get(url, -1e9) < 60.0:
                return ""
            self._ext_probing.add(url)
            self._ext_asked[url] = now

        def ask() -> None:
            try:
                srv.build_info()
            except Exception:  # noqa: BLE001 - a probe; asked again later
                pass
            finally:
                with self._engine_lock:
                    self._ext_probing.discard(url)

        threading.Thread(target=ask, daemon=True, name="localmesh-external-build").start()
        return ""

    def _probe_in_background(self) -> None:
        try:
            self.local_engine(block=True)
        finally:
            self._probing = False

    # -- weights -------------------------------------------------------------------------------------------
    def _model_files(self, model: ModelSpec) -> list[Path]:
        if self.models_dir is None:
            return []
        from localmesh.runtime.local_import import resolve_model_file

        first = resolve_model_file(self.models_dir, model.filename)
        return [first] + [first.parent / name for name in model.part_filenames()[1:]]

    def weights_id(self, model: ModelSpec, *, compute: bool, cancel: Optional[threading.Event] = None) -> str:
        files = self._model_files(model)
        if not files or not all(f.exists() for f in files):
            return ""
        digests = []
        for f in files:
            d = self.hashes.digest(f, cancel=cancel) if compute else self.hashes.cached(f)
            if not d:
                return ""
            digests.append(d)
        return combine_digests(digests)

    # -- the key -------------------------------------------------------------------------------------------
    def key_for(self, model: ModelSpec, *, compute: bool = False,
                cancel: Optional[threading.Event] = None) -> BenchKey:
        key = BenchKey(test_version=TEST_VERSION, node=self.node)
        if self.mock:
            return key.model_copy(update={"weights_id": UNHASHED_PREFIX + model.filename,
                                          "engine_build": "mock", "engine_backend": "mock"})
        srv = self.external.get(model.filename)
        if srv is not None:
            # the GGUF is on the other server: its file name stands for it, the server and its build for the engine
            build = srv.build_info() if compute else self._external_build(srv)
            if compute and not build and getattr(srv, "_build", None) == "":
                build = UNREPORTED_BUILD  # the server answered but names no build: a stable value, not "unknown"
            return key.model_copy(update={"weights_id": UNHASHED_PREFIX + model.filename, "engine_build": build,
                                          "engine_backend": "external",
                                          "engine_server": str(getattr(srv, "base_url", "") or "")})
        build, backend = self.local_engine(block=compute)
        return key.model_copy(update={"weights_id": self.weights_id(model, compute=compute, cancel=cancel),
                                      "engine_build": build, "engine_backend": backend})
