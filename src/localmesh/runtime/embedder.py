"""Text embeddings from a small local model, served by its own llama-server on the CPU.

Used by /v1/embeddings and by the knowledge base's search by meaning. The model (Qwen3-Embedding 0.6B,
multilingual, 640 MB) runs on the CPU on purpose: it never competes with the chat models for VRAM and keeps
working while the GPU belongs to another job (e.g. a FLUX turn). It starts on first use and stops after
`idle_stop_s` without requests.

Vectors are cut to `dims` (Qwen3-Embedding is trained so that a prefix of the vector is itself a good
embedding) and normalised, so a dot product is the cosine similarity.
"""

from __future__ import annotations

import math
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import httpx

from localmesh.registry.catalog import ModelRegistry, ModelSpec, SpecialistRole

#: what a search query is asked to match (documents are embedded as they are)
QUERY_INSTRUCTION = "Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery: "
DEFAULT_DIMS = 256
_BATCH = 32


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def normalise(vec: list[float], dims: Optional[int] = None) -> list[float]:
    v = vec[:dims] if dims else vec
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class EmbedderUnavailable(RuntimeError):
    pass


class Embedder:
    def __init__(self, registry: ModelRegistry, models_dir: Path, bin_dir: Optional[Path] = None, *,
                 dims: int = DEFAULT_DIMS, idle_stop_s: float = 600.0, threads: Optional[int] = None) -> None:
        self.registry = registry
        self.models_dir = Path(models_dir)
        self.bin_dir = bin_dir
        self.dims = dims
        self.idle_stop_s = idle_stop_s
        self.threads = threads or max(2, min(8, (os.cpu_count() or 4) // 2))
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._port = 0
        self._last_use = 0.0
        self._timer: Optional[threading.Timer] = None

    # -- model -----------------------------------------------------------------------------------
    def model(self) -> Optional[ModelSpec]:
        models = self.registry.by_role(SpecialistRole.EMBEDDER)
        return models[0] if models else None

    def model_path(self) -> Optional[Path]:
        m = self.model()
        if m is None:
            return None
        path = self.models_dir / m.filename
        return path if path.exists() and path.stat().st_size > 0 else None

    def available(self) -> bool:
        return self.model_path() is not None

    def status(self) -> dict:
        m = self.model()
        return {
            "model_id": m.id if m else None,
            "downloaded": self.available(),
            "running": self._proc is not None and self._proc.poll() is None,
            "dims": self.dims,
        }

    # -- process ---------------------------------------------------------------------------------
    def _start(self) -> None:
        from localmesh.runtime.backend import _PRCTL, _die_with_parent, _windows_job
        from localmesh.runtime.downloader import find_llama_server

        path = self.model_path()
        if path is None:
            m = self.model()
            raise EmbedderUnavailable(
                f"The embedding model is not downloaded: get '{m.id if m else 'an embedder'}' from System -> Models."
            )
        binary = find_llama_server(self.bin_dir)
        if binary is None:
            raise EmbedderUnavailable("llama-server is not installed (run: localmesh setup).")
        self._port = _free_port()
        cmd = [str(binary), "-m", str(path), "--embeddings", "--pooling", "last", "-ngl", "0",
               "-c", "8192", "-b", "8192", "-ub", "8192", "-t", str(self.threads),
               "--host", "127.0.0.1", "--port", str(self._port)]
        kwargs: dict = {}
        if _PRCTL is not None:
            kwargs["preexec_fn"] = _die_with_parent
        elif os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        err = tempfile.TemporaryFile(mode="w+b")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err, **kwargs)
        if os.name == "nt":
            _windows_job().assign(self._proc)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err.seek(0)
                tail = err.read().decode("utf-8", errors="replace").strip()[-300:]
                self._proc = None
                raise EmbedderUnavailable(f"The embedding server stopped while starting: {tail}")
            try:
                if httpx.get(f"http://127.0.0.1:{self._port}/health", timeout=1.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.3)
        self.stop()
        raise EmbedderUnavailable("The embedding server did not start in 90 s.")

    def _schedule_stop(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(self.idle_stop_s, self._stop_if_idle)
        self._timer.daemon = True
        self._timer.start()

    def _stop_if_idle(self) -> None:
        with self._lock:
            if time.monotonic() - self._last_use >= self.idle_stop_s - 1:
                self._stop_locked()

    def _stop_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    # -- embeddings ------------------------------------------------------------------------------
    def _raw(self, texts: list[str]) -> tuple[list[list[float]], int]:
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        resp = httpx.post(f"http://127.0.0.1:{self._port}/v1/embeddings", json={"input": texts}, timeout=300.0)
        if resp.status_code >= 400:
            raise EmbedderUnavailable(f"Embedding server error {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        rows = sorted(data.get("data") or [], key=lambda d: d.get("index", 0))
        return [r["embedding"] for r in rows], int((data.get("usage") or {}).get("prompt_tokens") or 0)

    def embed(self, texts: list[str], *, query: bool = False, dims: Optional[int] = None) -> tuple[list[list[float]], int]:
        """Normalised vectors for `texts` (cut to `dims`, default self.dims; 0 = full length) and the tokens read."""
        if not texts:
            return [], 0
        want = self.dims if dims is None else (dims or None)
        inputs = [QUERY_INSTRUCTION + t if query else t for t in texts]
        out: list[list[float]] = []
        tokens = 0
        with self._lock:
            for i in range(0, len(inputs), _BATCH):
                vecs, n = self._raw(inputs[i:i + _BATCH])
                out.extend(normalise(v, want) for v in vecs)
                tokens += n
            self._last_use = time.monotonic()
        self._schedule_stop()
        return out, tokens
