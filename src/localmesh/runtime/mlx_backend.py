"""Optional Apple Silicon MLX backend (`mlx_lm.server`) with graceful availability checks."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional

import httpx

from localmesh.hardware.profiler import HardwareProfile
from localmesh.registry.catalog import ModelSpec
from localmesh.runtime.backend import GenerationResult, InferenceBackend, TokenCallback


def is_mlx_available() -> bool:
    """Return True if `mlx_lm` is installed in the current Python environment."""
    return importlib.util.find_spec("mlx_lm") is not None


class _RunningMLXServer:
    def __init__(self, process: subprocess.Popen[bytes], port: int, model: ModelSpec, repo_id: str) -> None:
        self.process = process
        self.port = port
        self.model = model
        self.repo_id = repo_id


class MLXBackend(InferenceBackend):
    """Runs Apple Silicon MLX models via `python -m mlx_lm.server` (OpenAI-compatible)."""

    def __init__(self, *, base_port: int = 8091, startup_timeout_s: float = 90.0) -> None:
        self.base_port = base_port
        self.startup_timeout_s = startup_timeout_s
        self._next_port = base_port
        self._servers: dict[str, _RunningMLXServer] = {}

    @staticmethod
    def resolve_mlx_repo(model: ModelSpec) -> str:
        if model.mlx_repo:
            return model.mlx_repo
        return model.hf_repo

    def load(self, model: ModelSpec, profile: HardwareProfile) -> float:
        if model.id in self._servers:
            return 0.0
        if not is_mlx_available():
            raise RuntimeError(
                "Apple MLX backend requires `mlx-lm`. Install on Apple Silicon with: pip install mlx-lm"
            )

        repo_id = self.resolve_mlx_repo(model)
        port = self._next_port
        self._next_port += 1

        cmd = [
            sys.executable,
            "-m",
            "mlx_lm.server",
            "--model",
            repo_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]

        t0 = time.perf_counter()
        stderr_file = tempfile.TemporaryFile(mode="w+b")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr_file)

        models_url = f"http://127.0.0.1:{port}/v1/models"
        deadline = t0 + self.startup_timeout_s
        ready = False
        with httpx.Client(timeout=2.0) as client:
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    stderr_file.seek(0)
                    tail = stderr_file.read().decode("utf-8", errors="replace").strip()[-300:]
                    stderr_file.close()
                    raise RuntimeError(f"mlx_lm.server exited prematurely (code {proc.returncode}): {tail}")
                try:
                    if client.get(models_url).status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.3)

        stderr_file.close()
        if not ready:
            proc.terminate()
            raise TimeoutError(f"Timed out waiting for mlx_lm.server to load '{repo_id}'.")

        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._servers[model.id] = _RunningMLXServer(process=proc, port=port, model=model, repo_id=repo_id)
        return load_ms

    def unload(self, model_id: str) -> None:
        srv = self._servers.pop(model_id, None)
        if not srv:
            return
        srv.process.terminate()
        try:
            srv.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.process.kill()

    def is_loaded(self, model_id: str) -> bool:
        srv = self._servers.get(model_id)
        return srv is not None and srv.process.poll() is None

    def openai_base_url(self, model_id: str) -> Optional[str]:
        srv = self._servers.get(model_id)
        if srv is None or srv.process.poll() is not None:
            return None
        return f"http://127.0.0.1:{srv.port}/v1"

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
            raise RuntimeError(f"Model '{model.id}' is not loaded in MLXBackend.")

        url = f"http://127.0.0.1:{srv.port}/v1/chat/completions"
        payload = {
            "model": srv.repo_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": on_token is not None,
        }

        t0 = time.perf_counter()
        if on_token is not None:
            chunks: list[str] = []
            first_t: Optional[float] = None
            completion_tokens = 0
            with httpx.Client(timeout=180.0) as client:
                with client.stream("POST", url, json=payload) as resp:
                    resp.raise_for_status()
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
                        choices = chunk.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta", {}).get("content")
                            if delta:
                                if first_t is None:
                                    first_t = time.perf_counter()
                                chunks.append(delta)
                                completion_tokens += 1
                                on_token(delta)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            content = "".join(chunks)
            ttft_ms = round(((first_t - t0) * 1000.0) if first_t else total_ms, 2)
            tps = round((completion_tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0, 2)
            return GenerationResult(
                content=content,
                model_id=model.id,
                prompt_tokens=max(1, len(user_prompt.split()) * 4 // 3),
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                total_time_ms=total_ms,
                tokens_per_second=tps,
            )

        with httpx.Client(timeout=180.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        completion_tokens = int(usage.get("completion_tokens", max(1, len(content.split()))))
        tps = round((completion_tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0, 2)
        return GenerationResult(
            content=content,
            model_id=model.id,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=completion_tokens,
            ttft_ms=round(total_ms * 0.2, 2),
            total_time_ms=total_ms,
            tokens_per_second=tps,
        )

    def close(self) -> None:
        for model_id in list(self._servers.keys()):
            self.unload(model_id)


class HybridAppleBackend(InferenceBackend):
    """Apple Silicon `engine=auto`: MLX for models that ship an MLX repo, llama-server for everything else.

    `mlx_lm.server` cannot load GGUF repos and ignores images, so models without `mlx_repo` and any
    request carrying images always go to llama.cpp (Metal) instead of failing or answering blind.
    """

    def __init__(self, mlx: InferenceBackend, llama: InferenceBackend) -> None:
        self.mlx = mlx
        self.llama = llama
        self._owner: dict[str, InferenceBackend] = {}

    @property
    def context_preset(self) -> str:
        return getattr(self.llama, "context_preset", "auto")

    @context_preset.setter
    def context_preset(self, value: str) -> None:
        # The Compact/Auto/Extended presets only affect llama-server launches.
        if hasattr(self.llama, "context_preset"):
            self.llama.context_preset = value

    def __getattr__(self, name: str):
        # Delegate llama-specific attributes (rpc_workers, last_tuned_config, ...) to the llama backend.
        if name in {"mlx", "llama", "_owner"}:
            raise AttributeError(name)
        return getattr(self.llama, name)

    def _pick(self, model: ModelSpec) -> InferenceBackend:
        if model.mlx_repo and not model.mmproj_filename:
            return self.mlx
        return self.llama

    def load(self, model: ModelSpec, profile: HardwareProfile) -> float:
        backend = self._pick(model)
        load_ms = backend.load(model, profile)
        self._owner[model.id] = backend
        return load_ms

    def unload(self, model_id: str) -> None:
        backend = self._owner.pop(model_id, None)
        if backend is not None:
            backend.unload(model_id)

    def is_loaded(self, model_id: str) -> bool:
        backend = self._owner.get(model_id)
        return backend is not None and backend.is_loaded(model_id)

    def weights_key(self, model: ModelSpec) -> str:
        return self._pick(model).weights_key(model)

    def openai_base_url(self, model_id: str) -> Optional[str]:
        backend = self._owner.get(model_id)
        return backend.openai_base_url(model_id) if backend is not None else None

    def generate(self, model: ModelSpec, system_prompt: str, user_prompt: str, **kwargs) -> GenerationResult:
        backend = self._owner.get(model.id) or self._pick(model)
        return backend.generate(model, system_prompt, user_prompt, **kwargs)

    def close(self) -> None:
        self._owner.clear()
        self.mlx.close()
        self.llama.close()
