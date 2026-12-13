"""Inference backend abstractions: llama-server (GGUF) and deterministic MockBackend."""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import weakref
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Optional

import httpx
from pydantic import BaseModel, Field

from localmesh.hardware.profiler import HardwareProfile
from localmesh.registry.catalog import ModelRegistry, ModelSpec, SpecialistRole
from localmesh.runtime.downloader import default_bin_dir, default_models_dir, find_llama_server
from localmesh.runtime.tuner import RuntimeTuner, TunedLaunchConfig


class GenerationResult(BaseModel):
    """Output and performance telemetry of a single model invocation."""

    content: str
    model_id: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    ttft_ms: float = Field(ge=0.0)
    total_time_ms: float = Field(ge=0.0)
    tokens_per_second: float = Field(ge=0.0)


TokenCallback = Callable[[str], None]


class InferenceBackend(ABC):
    """Abstract interface decoupling orchestration from the underlying model engine."""

    @abstractmethod
    def load(self, model: ModelSpec, profile: HardwareProfile) -> float:
        """Load a model into memory and return load time in milliseconds."""

    @abstractmethod
    def unload(self, model_id: str) -> None:
        """Unload a model and release its RAM/VRAM."""

    @abstractmethod
    def is_loaded(self, model_id: str) -> bool:
        """Return True if the model is currently resident in memory."""

    @abstractmethod
    def generate(
        self,
        model: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        on_token: Optional[TokenCallback] = None,
        cancel_event: Optional[threading.Event] = None,
        images: Optional[list[str]] = None,
    ) -> GenerationResult:
        """Run inference on an already-loaded model."""

    def weights_key(self, model: ModelSpec) -> str:
        """Identity of the weights a model needs. Specs with the same key share one loaded instance
        (e.g. coder / reasoner / vision built on the same GGUF), so switching role costs nothing."""
        return model.id

    def slot_capacity(self, model: ModelSpec) -> Optional[int]:
        """How many requests the server hosting this model runs at once (None = unknown / no limit).
        The pool queues the rest and tells the caller its position instead of letting them wait silently."""
        return None

    def openai_base_url(self, model_id: str) -> Optional[str]:
        """OpenAI-compatible base URL (".../v1") of the server hosting a loaded model, if any.

        Used by the /v1 endpoints to pass full conversations, tools and streaming straight through.
        Backends without a real server (MockBackend) return None.
        """
        return None

    @abstractmethod
    def close(self) -> None:
        """Release all loaded models and background processes."""


class MockBackend(InferenceBackend):
    """Deterministic lightweight backend for testing, demos, and offline benchmarking."""

    def __init__(self, simulated_load_ms_per_gb: float = 12.0, simulated_tps: float = 45.0) -> None:
        self._loaded: dict[str, ModelSpec] = {}
        self._load_ms_per_gb = simulated_load_ms_per_gb
        self._simulated_tps = simulated_tps

    def load(self, model: ModelSpec, profile: HardwareProfile) -> float:
        mem_gb = model.estimated_memory_gb(profile.use_gpu)
        load_ms = round(max(2.0, mem_gb * self._load_ms_per_gb), 2)
        self._loaded[model.id] = model
        return load_ms

    def unload(self, model_id: str) -> None:
        self._loaded.pop(model_id, None)

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._loaded

    def weights_key(self, model: ModelSpec) -> str:
        return f"{model.filename}|{model.local_mmproj_filename() or ''}"

    def generate(
        self,
        model: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        on_token: Optional[TokenCallback] = None,
        cancel_event: Optional[threading.Event] = None,
        images: Optional[list[str]] = None,
    ) -> GenerationResult:
        if model.id not in self._loaded:
            raise RuntimeError(f"Model '{model.id}' is not loaded.")

        content = self._synthesize_response(model.role, user_prompt, has_images=bool(images))
        if model.role != SpecialistRole.ROUTER and "KNOWLEDGE BASE EXCERPTS" in user_prompt:
            content += self._cite_excerpts(user_prompt)
        if on_token is not None:
            words = content.split(" ")
            for i, w in enumerate(words):
                if cancel_event is not None and cancel_event.is_set():
                    break
                on_token(w + (" " if i < len(words) - 1 else ""))
        prompt_tokens = max(12, len((system_prompt + " " + user_prompt).split()) * 4 // 3)
        completion_tokens = max(10, min(max_tokens, len(content.split()) * 4 // 3))
        tps = max(10.0, self._simulated_tps / max(0.5, model.params_b / 2.5))
        total_time_ms = round((completion_tokens / tps) * 1000.0, 2)
        ttft_ms = round(min(total_time_ms * 0.25, 85.0), 2)

        return GenerationResult(
            content=content,
            model_id=model.id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=ttft_ms,
            total_time_ms=total_time_ms,
            tokens_per_second=round(tps, 2),
        )

    def close(self) -> None:
        self._loaded.clear()

    @staticmethod
    def _cite_excerpts(prompt: str) -> str:
        """Demo mode (#153): an answer that cites the numbered excerpts it was given, as a real model is asked to,
        plus a number that was never given ([7]: at most 4 excerpts are), which the web app must leave as text."""
        given = sorted({int(n) for n in re.findall(r"(?m)^\[(\d+)\] ", prompt)})
        if not given:
            return ""
        cited = " ".join(f"[{n}]" for n in given[:2])
        return f"\n\nAccording to your sources {cited}, this is covered; a stray marker [7] is not a source."

    @staticmethod
    def _synthesize_response(role: SpecialistRole, prompt: str, *, has_images: bool = False) -> str:
        lower = prompt.lower()
        if role == SpecialistRole.VISION or has_images:
            return (
                "Visual analysis complete:\n"
                "I inspected the attached image locally and extracted its key visual elements and text."
            )
        if role == SpecialistRole.ROUTER:
            steps: list[str] = []
            if any(k in lower for k in ("analyze", "analizza", "confronta", "compare", "pianifica", "plan", "architett", "perché", "reason")):
                steps.append("reasoner")
            if any(k in lower for k in ("codice", "script", "python", "funzione", "function", "bug", "csv", "code", "api")):
                steps.append("coder")
            if any(k in lower for k in ("spiega", "scrivi", "write", "email", "articolo", "article", "italiano", "riassumi", "summarize", "explain")):
                steps.append("writer")
            if not steps:
                steps = ["reasoner", "writer"]
            return json.dumps({"steps": steps, "rationale": "Multi-specialist plan generated by router."})

        if role == SpecialistRole.REASONER:
            return (
                "Structured analysis:\n"
                "1. Goal: solve the request in a modular, verifiable way.\n"
                "2. Constraints: keep memory footprint low and produce clear output.\n"
                "3. Execution plan: implement the core solution and synthesize it for the user."
            )

        if role == SpecialistRole.CODER and "single-file html5 app" in lower:
            # demo mode: a tiny playable canvas app, so the Canvas preview (and its tests) get real HTML
            return (
                "```html\n<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"UTF-8\"><title>Demo Game</title>"
                "<style>html,body{margin:0;height:100%;background:#05060f;color:#e8f6ff;font-family:system-ui}"
                "#hud{position:fixed;top:10px;left:12px}canvas{display:block}</style></head>"
                "<body><div id=\"hud\">Score <span id=\"score\">0</span></div><canvas id=\"c\"></canvas><script>"
                "const c=document.getElementById('c'),x=c.getContext('2d');let t=0,s=0;"
                "function fit(){c.width=innerWidth;c.height=innerHeight}addEventListener('resize',fit);fit();"
                "function loop(){t+=0.02;x.fillStyle='#05060f';x.fillRect(0,0,c.width,c.height);"
                "x.fillStyle='#28f4de';x.beginPath();x.arc(c.width/2+Math.cos(t)*80,c.height/2+Math.sin(t)*80,14,0,7);x.fill();"
                "s++;document.getElementById('score').textContent=s>>4;requestAnimationFrame(loop)}loop();"
                "</script></body>\n</html>\n```\n"
                "Demo mode: a simulated mini-app. Run with --real for games written by your local models."
            )

        if role == SpecialistRole.CODER:
            return (
                "```python\n"
                "import csv\n"
                "from pathlib import Path\n\n"
                "def summarize_csv(path: str) -> dict[str, int]:\n"
                "    with Path(path).open(encoding='utf-8', newline='') as f:\n"
                "        rows = list(csv.DictReader(f))\n"
                "    return {'rows': len(rows), 'columns': len(rows[0]) if rows else 0}\n"
                "```\n"
                "Ready-to-use function for fast CSV inspection with the Python standard library."
            )

        if role == SpecialistRole.SUMMARIZER:
            return (
                "- Compressed context: goal identified and technical solution completed.\n"
                "- Artifacts ready for the next specialist without unnecessary transcript history."
            )

        return (
            "Here is the clear, ready-to-use final response:\n"
            "The specialists' work has been combined into a lightweight, modular solution "
            "that runs cleanly on consumer hardware without requiring dedicated cloud GPUs."
        )


class _RunningServer:
    def __init__(
        self,
        process: subprocess.Popen[bytes],
        port: int,
        model: ModelSpec,
        ctx_size: int,
        *,
        base_url: Optional[str] = None,
        external: bool = False,
    ) -> None:
        self.process = process
        self.port = port
        self.model = model
        self.ctx_size = ctx_size
        self.base_url = base_url or f"http://127.0.0.1:{port}"
        #: owned by another service (see runtime/external.py): never started or stopped by LocalMesh
        self.external = external
        #: parallel slots of the server (/props total_slots), read once on first use; 0 = unknown
        self.slots: Optional[int] = None


# Read timeout = max silence between streamed tokens (long CPU prompt processing can take minutes before
# the first token); a whole long generation is fine as long as tokens keep flowing.
_GENERATION_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)

# Every live backend, so llama-server children are terminated on interpreter exit (no orphaned VRAM).
_LIVE_BACKENDS: "weakref.WeakSet[LlamaServerBackend]" = weakref.WeakSet()


@atexit.register
def _terminate_all_llama_servers() -> None:  # pragma: no cover - exit hook
    for backend in list(_LIVE_BACKENDS):
        try:
            backend.close()
        except Exception:
            pass


def _load_prctl():
    """Resolve prctl() in the PARENT: preexec_fn must not import or allocate in a forked multi-threaded child."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        return ctypes.CDLL("libc.so.6", use_errno=True).prctl
    except Exception:
        return None


_PRCTL = _load_prctl()
_PR_SET_PDEATHSIG = 1
_SIGTERM = 15


def _die_with_parent() -> None:  # pragma: no cover - runs in the forked child (Linux only)
    """Ask the kernel to SIGTERM llama-server if LocalMesh itself is killed (even with SIGKILL)."""
    if _PRCTL is not None:
        _PRCTL(_PR_SET_PDEATHSIG, _SIGTERM)


class _WindowsKillOnCloseJob:
    """Windows Job Object with KILL_ON_JOB_CLOSE: when LocalMesh exits for ANY reason (Stop-Process, crash,
    task end), Windows terminates every llama-server assigned to the job, so no orphan keeps holding VRAM."""

    def __init__(self) -> None:
        self.handle = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ulonglong) for n in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            JobObjectExtendedLimitInformation = 9
            ok = kernel32.SetInformationJobObject(
                job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
            )
            if ok:
                self.handle = job
                self._kernel32 = kernel32
        except Exception:
            self.handle = None

    def assign(self, proc: "subprocess.Popen[bytes]") -> bool:
        if self.handle is None:
            return False
        try:
            from ctypes import wintypes

            PROCESS_SET_QUOTA, PROCESS_TERMINATE = 0x0100, 0x0001
            self._kernel32.OpenProcess.restype = wintypes.HANDLE
            h = self._kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, proc.pid)
            if not h:
                return False
            try:
                return bool(self._kernel32.AssignProcessToJobObject(self.handle, h))
            finally:
                self._kernel32.CloseHandle(h)
        except Exception:
            return False


_WIN_JOB: Optional[_WindowsKillOnCloseJob] = None


def _windows_job() -> _WindowsKillOnCloseJob:
    global _WIN_JOB
    if _WIN_JOB is None:
        _WIN_JOB = _WindowsKillOnCloseJob()
    return _WIN_JOB


def terminate_orphan_servers(bin_dir: Path, *, names: tuple[str, ...] = ("llama-server", "rpc-server")) -> list[int]:
    """Kill llama-server processes started from LocalMesh's bin dir whose parent is gone.

    A previous LocalMesh that was killed hard (Stop-Process, crash, power loss of the parent only) can leave
    a llama-server holding many GB of VRAM; the next start would then size every model to the leftover memory.
    Only processes whose executable lives in `bin_dir` and whose parent no longer exists are touched.
    """
    killed: list[int] = []
    try:
        import psutil
    except ImportError:
        return killed
    try:
        root = str(Path(bin_dir).resolve()).lower()
    except OSError:
        return killed
    for proc in psutil.process_iter(["pid", "name", "exe", "ppid"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if not any(name.startswith(n) for n in names):
                continue
            exe = (proc.info.get("exe") or "").lower()
            if not exe.startswith(root):
                continue
            ppid = proc.info.get("ppid") or 0
            parent_alive = ppid not in (0, 1) and psutil.pid_exists(ppid)
            if parent_alive and psutil.Process(ppid).name().lower() not in {"systemd", "init", "launchd"}:
                continue  # owned by a live process (this or another LocalMesh) -> leave it alone
            proc.kill()
            killed.append(proc.pid)
        except Exception:
            continue
    return killed


def _only_fence_missing(text: str) -> bool:
    """An odd number of ``` fences while the text already ends with a finished HTML document."""
    return text.count("```") % 2 == 1 and re.search(r"</html\s*>\s*$", text, re.IGNORECASE) is not None


class _EarlyExit(Exception):
    """llama-server died while loading (bad flag, unsupported model, out of memory)."""


def _strip_args(cmd: list[str], seq: list[str]) -> list[str]:
    """Remove the first contiguous occurrence of `seq` from `cmd`."""
    n = len(seq)
    for i in range(len(cmd) - n + 1):
        if cmd[i : i + n] == seq:
            return cmd[:i] + cmd[i + n :]
    return list(cmd)


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


class LlamaServerBackend(InferenceBackend):
    """Manages local `llama-server` (llama.cpp) processes for real GGUF inference."""

    def __init__(
        self,
        *,
        models_dir: Optional[Path] = None,
        bin_dir: Optional[Path] = None,
        server_binary: Optional[str] = None,
        registry: Optional[ModelRegistry] = None,
        enable_speculative: bool = False,
        rpc_workers: Optional[list[str]] = None,
        base_port: int = 8081,
        startup_timeout_s: float = 120.0,
        external_servers: Optional[dict] = None,
    ) -> None:
        self.models_dir = models_dir or default_models_dir()
        self.bin_dir = bin_dir or default_bin_dir()
        self.registry = registry
        self.enable_speculative = enable_speculative
        self.rpc_workers: list[str] = [
            self.normalize_rpc_worker(w) for w in (rpc_workers or []) if w and w.strip()
        ]
        discovered = find_llama_server(self.bin_dir)
        self.server_binary = server_binary or (str(discovered) if discovered else "llama-server")
        self.base_port = base_port
        self.startup_timeout_s = startup_timeout_s
        self._servers: dict[str, _RunningServer] = {}
        #: GGUF filename -> ExternalServer (models another service already keeps loaded)
        self.external_servers: dict = dict(external_servers or {})
        self._next_port = base_port
        self.context_preset: str = "auto"
        self.last_tuned_config: Optional[TunedLaunchConfig] = None
        self._rpc_supported_cache: Optional[bool] = None
        self._help_cache: Optional[str] = None
        self._port_lock = threading.Lock()
        _LIVE_BACKENDS.add(self)
        # Free VRAM held by llama-servers orphaned by a previous LocalMesh that was killed hard.
        self.orphans_killed = terminate_orphan_servers(self.bin_dir)

    def _allocate_port(self) -> int:
        """Pick a port nobody listens on (another LocalMesh instance or an orphan may own 8081+)."""
        with self._port_lock:
            used = {srv.port for srv in self._servers.values()}
            for _ in range(200):
                port = self._next_port
                self._next_port = self.base_port if self._next_port >= self.base_port + 199 else self._next_port + 1
                if port not in used and _port_is_free(port):
                    return port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    @staticmethod
    def normalize_rpc_worker(raw: str) -> str:
        """Normalize an RPC worker address to host:port (defaulting to llama.cpp port 50052)."""
        cleaned = raw.strip()
        for prefix in ("http://", "https://", "tcp://", "rpc://"):
            if cleaned.lower().startswith(prefix):
                cleaned = cleaned[len(prefix):]
        cleaned = cleaned.split("/", 1)[0].strip()
        if ":" not in cleaned:
            cleaned = f"{cleaned}:50052"
        return cleaned

    def _engine_help(self) -> str:
        """`llama-server --help` output (cached per binary), used to detect optional engine features."""
        if self._help_cache is not None:
            return self._help_cache
        text = ""
        if shutil.which(self.server_binary) or Path(self.server_binary).exists():
            try:
                proc = subprocess.run(
                    [self.server_binary, "--help"],
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                text = (proc.stdout or "") + "\n" + (proc.stderr or "")
            except Exception:
                text = ""
        self._help_cache = text
        return text

    def supports_rpc(self) -> bool:
        """Check whether the configured llama-server binary was built with --rpc (GGML_RPC=ON)."""
        if self._rpc_supported_cache is None:
            self._rpc_supported_cache = "--rpc" in self._engine_help()
        return self._rpc_supported_cache

    def supports_mtp(self) -> bool:
        """True when the engine can use a GGUF's built-in MTP layers (`--spec-type draft-mtp`)."""
        return "draft-mtp" in self._engine_help()

    def _resolve_model_path(self, model: ModelSpec) -> Path:
        if model.local_path:
            p = Path(model.local_path)
            if p.exists():
                return p
        from localmesh.runtime.local_import import resolve_model_file

        candidate = resolve_model_file(self.models_dir, model.filename)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"GGUF file not found for '{model.id}' at '{candidate}'. "
            f"Download '{model.filename}' from '{model.hf_repo}' into '{self.models_dir}' "
            f"or run with --mock to test without local weights."
        )

    def serves_externally(self, model: ModelSpec) -> bool:
        """True when a healthy external server (not LocalMesh) provides this model."""
        from localmesh.runtime.external import external_for

        return external_for(model, self.external_servers) is not None

    def weights_key(self, model: ModelSpec) -> str:
        # Same GGUF (+ same vision projector) => one llama-server serves every role built on it;
        # the role's system prompt is sent per request.
        return f"{model.filename}|{model.local_mmproj_filename() or ''}"

    def slot_capacity(self, model: ModelSpec) -> Optional[int]:
        srv = self._servers.get(model.id)
        if srv is None:
            return None
        if srv.slots is None:
            try:
                props = httpx.get(f"{srv.base_url}/props", timeout=3.0).json()
                srv.slots = max(0, int(props.get("total_slots") or 0))
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                srv.slots = 0
        return srv.slots or None

    def _find_sibling_server(self, model: ModelSpec) -> Optional[_RunningServer]:
        want_mmproj = model.local_mmproj_filename()
        for srv in self._servers.values():
            if srv.process.poll() is not None or srv.model.filename != model.filename:
                continue
            if (srv.model.local_mmproj_filename() or None) == (want_mmproj or None):
                return srv
        return None

    def load(self, model: ModelSpec, profile: HardwareProfile) -> float:
        existing = self._servers.get(model.id)
        if existing is not None:
            if existing.process.poll() is None:
                return 0.0
            # Dead/crashed child process (e.g. after OS standby or OOM) -> clean up and reload
            self._servers.pop(model.id, None)

        from localmesh.runtime.external import _ExternalProcess, external_for

        ext = external_for(model, self.external_servers)
        if ext is not None:
            # Served by a llama-server another service keeps in VRAM: no process, no memory, no load time.
            self._servers[model.id] = _RunningServer(
                process=_ExternalProcess(ext),  # type: ignore[arg-type]
                port=0,
                model=model,
                ctx_size=ext.ctx_size(default=model.ctx_size),
                base_url=ext.base_url,
                external=True,
            )
            return 0.0

        sibling = self._find_sibling_server(model)
        if sibling is not None:
            # Weights already resident for another role: share the server, zero load time.
            self._servers[model.id] = sibling
            return 0.0

        model_path = self._resolve_model_path(model)
        if not shutil.which(self.server_binary) and not Path(self.server_binary).exists():
            raise FileNotFoundError(
                f"llama-server binary not found ('{self.server_binary}'). "
                "Install llama.cpp prebuilt binaries or pass --mock for simulated execution."
            )

        from localmesh.runtime.gguf_meta import gguf_mtp_layers

        missing_parts = [
            name for name in model.part_filenames()[1:] if not (model_path.parent / name).exists()
        ]
        if missing_parts:
            raise FileNotFoundError(
                f"'{model.id}' is split into several files and {', '.join(missing_parts)} is missing next to "
                f"'{model_path.name}'. Download the model again to fetch every part."
            )

        port = self._allocate_port()
        mtp_layers = gguf_mtp_layers(model_path)

        tuned = RuntimeTuner.tune(
            model,
            profile,
            registry=self.registry,
            models_dir=self.models_dir,
            enable_speculative=self.enable_speculative,
            context_preset=self.context_preset,
            mtp_layers=mtp_layers,
            engine_supports_mtp=mtp_layers > 0 and self.supports_mtp(),
        )
        self.last_tuned_config = tuned

        cmd = [
            self.server_binary,
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(tuned.ctx_size),
            "-ngl",
            str(tuned.gpu_layers),
            "--cache-type-k",
            tuned.kv_quant,
            "--cache-type-v",
            tuned.kv_quant,
            "-b",
            str(tuned.batch_size),
            "-t",
            str(tuned.threads),
            # Jinja chat templates are required for OpenAI tool calling (Claude Code / Cline / Cursor agents)
            "--jinja",
        ]
        if tuned.flash_attn:
            cmd.extend(["-fa", "on"])
        if self.rpc_workers:
            rpc_list = ",".join(self.rpc_workers)
            cmd.extend(["--rpc", rpc_list])
            tuned.notes.append(f"LAN VRAM Pooling (RPC): {rpc_list}")
        spec_args: list[str] = []
        if tuned.spec_type:
            spec_args = ["--spec-type", tuned.spec_type, "--spec-draft-n-max", str(tuned.draft_max_tokens)]
        elif tuned.draft_model_path is not None:
            spec_args = ["-md", str(tuned.draft_model_path), "--spec-draft-n-max", str(tuned.draft_max_tokens)]
        cmd.extend(spec_args)
        cmd.extend(model.extra_args)
        local_mmproj = model.local_mmproj_filename()
        if local_mmproj:
            mmproj_path = self.models_dir / local_mmproj
            if not (mmproj_path.exists() and mmproj_path.stat().st_size > 0):
                raise FileNotFoundError(
                    f"Vision projector '{local_mmproj}' is missing for '{model.id}'. "
                    "Run `localmesh pull --roles vision` (or click Download on Vision in System & Models)."
                )
            cmd.extend(["--mmproj", str(mmproj_path)])

        binary_path = Path(self.server_binary)
        server_cwd = str(binary_path.parent) if binary_path.exists() else None

        t0 = time.perf_counter()
        try:
            proc = self._spawn_and_wait(cmd, model, model_path, port, server_cwd, t0)
        except _EarlyExit as exc:
            if not spec_args:
                raise RuntimeError(str(exc)) from None
            # An engine/model combination that rejects speculative decoding must not block the model:
            # start again without it (slower, but working) and say so in the launch notes.
            cmd = _strip_args(cmd, spec_args)
            tuned.notes.append("Speculative decoding was rejected by the engine; running without it.")
            tuned.spec_type = None
            tuned.draft_model_id = None
            tuned.draft_model_path = None
            try:
                proc = self._spawn_and_wait(cmd, model, model_path, port, server_cwd, time.perf_counter())
            except _EarlyExit as exc2:
                raise RuntimeError(str(exc2)) from None

        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._servers[model.id] = _RunningServer(process=proc, port=port, model=model, ctx_size=tuned.ctx_size)
        return load_ms

    def _spawn_and_wait(
        self, cmd: list[str], model: ModelSpec, model_path: Path, port: int, server_cwd: Optional[str], t0: float
    ) -> subprocess.Popen:
        """Start llama-server and wait for /health; raises _EarlyExit if the process dies while loading.

        Its output goes to ~/.localmesh/logs/engine-<model>.log for its whole life (the previous run's log is kept
        as .1): a crash mid-generation (out of memory, CUDA error) is then diagnosable after the fact."""
        from localmesh.logs import engine_log_path

        log_path = engine_log_path(model.id)
        stderr_file = open(log_path, "w+b")
        popen_kwargs: dict = {}
        if _PRCTL is not None:
            popen_kwargs["preexec_fn"] = _die_with_parent
        elif os.name == "nt":
            # Own process group so console Ctrl-C handling stays with LocalMesh, which then terminates it.
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(
            cmd,
            cwd=server_cwd,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
            **popen_kwargs,
        )
        if os.name == "nt":
            # Windows has no parent-death signal: tie llama-server's lifetime to LocalMesh via a Job Object.
            _windows_job().assign(proc)

        health_url = f"http://127.0.0.1:{port}/health"
        # Big models (17-43 GB) or RPC pools take far longer than 2 minutes to map from a cold disk.
        try:
            size_gb = sum(
                (model_path.parent / name).stat().st_size for name in model.part_filenames()[1:]
            ) / 1e9 + model_path.stat().st_size / 1e9
        except OSError:
            size_gb = 0.0
        startup_budget = max(self.startup_timeout_s, 30.0 + 8.0 * size_gb + (60.0 if self.rpc_workers else 0.0))
        deadline = t0 + startup_budget
        ready = False
        with httpx.Client(timeout=2.0) as client:
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    err_tail = ""
                    try:
                        stderr_file.flush()
                        err_tail = log_path.read_bytes().decode("utf-8", errors="replace").strip()[-400:]
                    except Exception:
                        pass
                    finally:
                        stderr_file.close()
                    detail = f" — {err_tail}" if err_tail else ""
                    detail += f" (full log: {log_path})"
                    raise _EarlyExit(
                        f"llama-server exited prematurely (code {proc.returncode}) for '{model.id}'{detail}"
                    )
                try:
                    resp = client.get(health_url)
                    # Only trust /health while OUR child is alive (never a foreign server on a reused port).
                    if resp.status_code == 200 and proc.poll() is None:
                        ready = True
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)

        stderr_file.close()  # the child keeps its own handle: the log keeps growing while the server runs

        if not ready:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise TimeoutError(
                f"Timed out after {startup_budget:.0f}s waiting for llama-server to load '{model.id}'."
            )
        return proc

    def openai_base_url(self, model_id: str) -> Optional[str]:
        srv = self._servers.get(model_id)
        if srv is None or srv.process.poll() is not None:
            return None
        return f"{srv.base_url}/v1"

    def unload(self, model_id: str) -> None:
        srv = self._servers.pop(model_id, None)
        if not srv:
            return
        if any(other is srv for other in self._servers.values()):
            return  # still serving a sibling role on the same weights
        if srv.external:
            return  # another service owns it
        srv.process.terminate()
        try:
            srv.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.process.kill()

    def is_loaded(self, model_id: str) -> bool:
        srv = self._servers.get(model_id)
        return srv is not None and srv.process.poll() is None

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        # Conservative (~3 chars/token) estimate to stay safely under ctx_size on CSV/code/multilingual text
        return max(1, (len(text) + 2) // 3) if text else 0

    @classmethod
    def _fit_prompt_to_context(
        cls,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        ctx_size: int,
    ) -> tuple[str, int]:
        """Ensure system + user prompt + requested completion tokens fit inside loaded ctx_size."""
        chat_overhead = 64
        min_gen_reserve = min(256, max(64, ctx_size // 4))
        max_prompt_tokens = max(128, ctx_size - chat_overhead - min_gen_reserve)

        est_sys = cls._estimate_tokens(system_prompt)
        max_user_tokens = max(96, max_prompt_tokens - est_sys)
        est_user = cls._estimate_tokens(user_prompt)

        fitted_user = user_prompt
        if est_user > max_user_tokens:
            max_user_chars = max(240, max_user_tokens * 3 - 48)
            marker = "\n...[trimmed to fit context window]...\n"
            keep_budget = max(120, max_user_chars - len(marker))
            head_chars = int(keep_budget * 0.6)
            tail_chars = max(0, keep_budget - head_chars)
            fitted_user = (user_prompt[:head_chars].rstrip() + marker + user_prompt[-tail_chars:].lstrip()) if tail_chars else user_prompt[:head_chars]

        est_total_prompt = est_sys + cls._estimate_tokens(fitted_user) + chat_overhead
        available_for_output = max(128, ctx_size - est_total_prompt)
        effective_max_tokens = max(128, min(max_tokens, available_for_output))
        return fitted_user, effective_max_tokens

    @staticmethod
    def _extract_http_error(resp: httpx.Response, raw_body: bytes) -> str:
        text = raw_body.decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    msg = err.get("message") or json.dumps(err)
                    return str(msg)
                if "message" in parsed:
                    return str(parsed["message"])
        except Exception:
            pass
        return text[-400:] if text else f"HTTP {resp.status_code}"

    def generate(
        self,
        model: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        on_token: Optional[TokenCallback] = None,
        cancel_event: Optional[threading.Event] = None,
        images: Optional[list[str]] = None,
    ) -> GenerationResult:
        srv = self._servers.get(model.id)
        if not srv:
            raise RuntimeError(f"Model '{model.id}' is not loaded in llama-server.")

        fitted_prompt, effective_max_tokens = self._fit_prompt_to_context(
            system_prompt,
            user_prompt,
            max_tokens,
            srv.ctx_size,
        )

        user_content: object = fitted_prompt
        if images:
            user_content = [
                {"type": "text", "text": fitted_prompt},
                *[{"type": "image_url", "image_url": {"url": img}} for img in images],
            ]

        url = f"{srv.base_url}/v1/chat/completions"
        is_hybrid_thinking = model.family in {"qwen3.5", "qwen3.8", "qwen4"}
        wants_deep = "think step-by-step" in system_prompt.lower() or "deep" in system_prompt.lower()
        payload: dict[str, object] = {
            "model": model.id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": effective_max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "min_p": 0.05,
            "repeat_penalty": 1.15,
            "presence_penalty": 0.25,
            "stream": on_token is not None,
        }
        if on_token is not None:
            payload["stream_options"] = {"include_usage": True}  # real prompt token count, not a word estimate
        # per-model official sampling (e.g. Qwen4 non-thinking); top_k must be an integer for llama-server
        thinking = is_hybrid_thinking and wants_deep
        # while the model thinks, its thinking sampling (Qwen4: 1.0 / top_p 0.95), not the non-thinking one
        profile = (model.sampling_thinking or model.sampling) if thinking else model.sampling
        payload.update({k: (int(v) if k == "top_k" else v) for k, v in profile.items()})
        if is_hybrid_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": thinking}

        def _looks_like_restart(so_far: str, extra_head: str) -> bool:
            prior = so_far.lower()
            head = extra_head.lstrip().lower()
            if ("<!doctype html" in prior or "<html" in prior) and (
                head.startswith("```html") or head.startswith("<!doctype html") or head.startswith("<html")
            ):
                return True
            return False

        t0 = time.perf_counter()
        if on_token is not None:
            chunks: list[str] = []
            reasoning_chunks: list[str] = []
            first_token_t: Optional[float] = None
            prompt_tokens = max(1, len((system_prompt + " " + fitted_prompt).split()) * 4 // 3)
            completion_tokens = 0
            timings: dict = {}
            finish_reason: Optional[str] = None

            def _stream_once(
                req_payload: dict[str, object],
                *,
                detect_restart_against: Optional[str] = None,
            ) -> Optional[str]:
                nonlocal first_token_t, prompt_tokens, completion_tokens, timings
                local_finish: Optional[str] = None
                probe_buf: list[str] = []
                probe_checked = detect_restart_against is None
                with httpx.Client(timeout=_GENERATION_TIMEOUT) as client:
                    with client.stream("POST", url, json=req_payload) as resp:
                        if resp.status_code >= 400:
                            detail = self._extract_http_error(resp, resp.read())
                            raise RuntimeError(f"llama-server HTTP {resp.status_code} ({model.id}): {detail}")
                        for line in resp.iter_lines():
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            if "timings" in chunk and isinstance(chunk["timings"], dict):
                                timings = chunk["timings"]
                            if "usage" in chunk and isinstance(chunk["usage"], dict) and detect_restart_against is None:
                                # real prompt size of the first request (continuations re-send the text); the
                                # completion count stays the running sum over all requests
                                prompt_tokens = int(chunk["usage"].get("prompt_tokens") or prompt_tokens)
                            choices = chunk.get("choices") or []
                            if choices:
                                if choices[0].get("finish_reason"):
                                    local_finish = str(choices[0]["finish_reason"])
                                delta_obj = choices[0].get("delta", {})
                                delta = delta_obj.get("content")
                                r_delta = delta_obj.get("reasoning_content") or delta_obj.get("reasoning")
                                if r_delta:
                                    reasoning_chunks.append(r_delta)
                                if delta:
                                    if first_token_t is None:
                                        first_token_t = time.perf_counter()
                                    if not probe_checked:
                                        probe_buf.append(delta)
                                        joined = "".join(probe_buf)
                                        if len(joined.lstrip()) >= 24 or "\n" in joined.lstrip():
                                            if detect_restart_against and _looks_like_restart(detect_restart_against, joined):
                                                return "restart_detected"
                                            probe_checked = True
                                            chunks.append(joined)
                                            completion_tokens += len(probe_buf)
                                            on_token(joined)
                                            probe_buf.clear()
                                    else:
                                        chunks.append(delta)
                                        completion_tokens += 1
                                        on_token(delta)
                if not probe_checked and probe_buf:
                    joined = "".join(probe_buf)
                    if detect_restart_against and _looks_like_restart(detect_restart_against, joined):
                        return "restart_detected"
                    chunks.append(joined)
                    completion_tokens += len(probe_buf)
                    on_token(joined)
                return local_finish

            def _needs_continuation(text: str, reason: Optional[str]) -> bool:
                return (reason == "length") or (text.count("```") % 2 == 1)

            def _build_cont_payload(so_far: str) -> dict[str, object]:
                cp = dict(payload)
                cont_inst = (
                    "Continue seamlessly from the exact character where you stopped. "
                    "Finish cleanly and close any open tags/code fences. Do not repeat any text already written."
                )
                # Keep continuation prompt strictly within ctx_size using a sliding tail of so_far
                overhead_toks = (
                    self._estimate_tokens(system_prompt)
                    + self._estimate_tokens(cont_inst)
                    + 128
                )
                # Reserve at least ~35% of ctx_size (min 256 tokens) for the new completion
                reserve_out = max(256, min(2048, effective_max_tokens, int(srv.ctx_size * 0.35)))
                avail_prompt_toks = max(256, srv.ctx_size - overhead_toks - reserve_out)

                user_for_cont = user_content
                if isinstance(user_for_cont, str):
                    max_user_chars = max(200, int(avail_prompt_toks * 0.25 * 3.0))
                    if len(user_for_cont) > max_user_chars:
                        user_for_cont = user_for_cont[:max_user_chars] + "\n...[truncated]"
                    used_user_toks = self._estimate_tokens(user_for_cont)
                else:
                    used_user_toks = 128

                avail_tail_toks = max(160, avail_prompt_toks - used_user_toks)
                max_tail_chars = max(400, int(avail_tail_toks * 3.0))
                assistant_tail = (
                    f"...[earlier output omitted]\n{so_far[-max_tail_chars:]}"
                    if len(so_far) > max_tail_chars
                    else so_far
                )

                cp["messages"] = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_for_cont},
                    {"role": "assistant", "content": assistant_tail},
                    {"role": "user", "content": cont_inst},
                ]
                cp["max_tokens"] = reserve_out
                cp["stream"] = False
                return cp

            finish_reason = _stream_once(payload)
            content = "".join(chunks)
            if finish_reason != "length" and _only_fence_missing(content):
                # The document is complete and only the closing ``` is missing: close it here. Asking the
                # model to "continue" made it append chatter after </html> (and still no fence).
                chunks.append("\n```")
                if on_token is not None:
                    on_token("\n```")
                content = "".join(chunks)

            # Auto-continuation (up to 3 passes) if generation hits max_tokens or leaves an unclosed code fence
            cont_passes = 0
            while (
                _needs_continuation(content, finish_reason)
                and cont_passes < 3
                and len(content.strip()) >= 100
                and (cancel_event is None or not cancel_event.is_set())
            ):
                cont_passes += 1
                prev_len = len(content)
                cont_payload = _build_cont_payload(content)
                cont_payload["stream"] = True
                try:
                    finish_reason = _stream_once(cont_payload, detect_restart_against=content)
                except Exception:
                    # Never discard already-streamed content if a continuation pass hits context limits
                    break
                if finish_reason == "restart_detected":
                    break
                content = "".join(chunks)
                if len(content) - prev_len < 20:
                    break

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if not content.strip() and reasoning_chunks:
                content = f"<think>\n{''.join(reasoning_chunks).strip()}\n</think>"
            ttft_ms = round(
                float(timings.get("prompt_ms", ((first_token_t - t0) * 1000.0) if first_token_t else total_ms)),
                2,
            )
            tps = round(
                float(
                    timings.get(
                        "predicted_per_second",
                        (completion_tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0,
                    )
                ),
                2,
            )
            return GenerationResult(
                content=content,
                model_id=model.id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                total_time_ms=total_ms,
                tokens_per_second=tps,
            )

        with httpx.Client(timeout=_GENERATION_TIMEOUT) as client:
            resp = client.post(url, json=payload)
            if resp.status_code >= 400:
                detail = self._extract_http_error(resp, resp.content)
                raise RuntimeError(f"llama-server HTTP {resp.status_code} ({model.id}): {detail}")
            data = resp.json()

            choice0 = data["choices"][0]
            msg = choice0["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")  # newer llama-server builds: "reasoning"
            if not content.strip() and reasoning:
                content = f"<think>\n{str(reasoning).strip()}\n</think>"

            # Auto-continuation for non-streaming calls truncated at max_tokens or unclosed code fence
            cont_passes = 0
            cur_reason = choice0.get("finish_reason")
            while (
                (cur_reason == "length" or (content.count("```") % 2 == 1))
                and cont_passes < 3
                and len(content.strip()) >= 100
                and (cancel_event is None or not cancel_event.is_set())
            ):
                cont_passes += 1
                cont_inst = (
                    "Continue seamlessly from the exact character where you stopped. "
                    "Finish cleanly and close any open tags/code fences. Do not repeat any text already written."
                )
                overhead_toks = self._estimate_tokens(system_prompt) + self._estimate_tokens(cont_inst) + 128
                reserve_out = max(256, min(2048, effective_max_tokens, int(srv.ctx_size * 0.35)))
                avail_prompt_toks = max(256, srv.ctx_size - overhead_toks - reserve_out)
                user_for_cont = user_content
                if isinstance(user_for_cont, str):
                    max_user_chars = max(200, int(avail_prompt_toks * 0.25 * 3.0))
                    if len(user_for_cont) > max_user_chars:
                        user_for_cont = user_for_cont[:max_user_chars] + "\n...[truncated]"
                    used_user_toks = self._estimate_tokens(user_for_cont)
                else:
                    used_user_toks = 128
                avail_tail_toks = max(160, avail_prompt_toks - used_user_toks)
                max_tail_chars = max(400, int(avail_tail_toks * 3.0))
                assistant_tail = (
                    f"...[earlier output omitted]\n{content[-max_tail_chars:]}"
                    if len(content) > max_tail_chars
                    else content
                )
                cont_payload = dict(payload)
                cont_payload["messages"] = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_for_cont},
                    {"role": "assistant", "content": assistant_tail},
                    {"role": "user", "content": cont_inst},
                ]
                cont_payload["max_tokens"] = reserve_out
                cont_resp = client.post(url, json=cont_payload)
                if cont_resp.status_code >= 400:
                    break
                cont_choice = cont_resp.json()["choices"][0]
                extra = cont_choice["message"].get("content") or ""
                if len(extra.strip()) < 5 or _looks_like_restart(content, extra):
                    break
                content += extra
                cur_reason = cont_choice.get("finish_reason")
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        timings = data.get("timings", {})
        ttft_ms = round(float(timings.get("prompt_ms", total_ms * 0.2)), 2)
        tps = round(
            float(timings.get("predicted_per_second", (completion_tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0)),
            2,
        )

        return GenerationResult(
            content=content,
            model_id=model.id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=ttft_ms,
            total_time_ms=total_ms,
            tokens_per_second=tps,
        )

    def close(self) -> None:
        for model_id in list(self._servers.keys()):
            self.unload(model_id)
