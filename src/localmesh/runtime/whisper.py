"""Local transcription with Whisper large-v3-turbo (faster-whisper, on the CPU), for the voice mode.

Whisper small (the usual Speaches default) misheard Italian often enough that a character answered sentences
nobody said ("com'è sta' a", "un posto ancora"); large-v3-turbo gets them right. On the CPU it takes about 2 s
per utterance with all the cores, so it runs in its own process with the model kept loaded.

It lives in its own environment under ``~/.localmesh/whisper`` (``venv/`` and ``models/``), created by
``localmesh voice install whisper``. When it is installed, this node transcribes locally (voice mode and
/v1/audio/transcriptions) instead of asking the speech server.
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from localmesh.runtime.jsonl_worker import JsonLineWorker, WorkerError

MODEL_REPO = "deepdml/faster-whisper-large-v3-turbo-ct2"
MODEL_NAME = "large-v3-turbo"
PACKAGES = ["faster-whisper==1.2.1", "huggingface_hub"]


class WhisperError(RuntimeError):
    pass


def whisper_home() -> Path:
    return Path(os.environ.get("LOCALMESH_WHISPER_HOME") or Path.home() / ".localmesh" / "whisper")


def default_threads() -> int:
    """The physical cores (hyper-threads do not help CTranslate2), unless LOCALMESH_WHISPER_THREADS says otherwise."""
    env = os.environ.get("LOCALMESH_WHISPER_THREADS", "")
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, min(16, (os.cpu_count() or 2) // 2))


class LocalWhisper:
    """The local Whisper model: loaded on first use (or by `warm`), dropped after `idle_s` unused."""

    def __init__(self, home: Optional[Path] = None, *, idle_s: float = 3600.0,
                 log: Callable[[str], None] = lambda m: print(f"[LocalMesh voice] {m}", file=sys.stderr)) -> None:
        self.home = home or whisper_home()
        self.idle_s = idle_s
        self.log = log
        self._worker: Optional[JsonLineWorker] = None
        self._lock = threading.Lock()

    @property
    def python(self) -> Path:
        venv = self.home / "venv"
        return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    @property
    def model_dir(self) -> Path:
        return self.home / "models" / MODEL_NAME

    def installed(self) -> bool:
        return self.python.exists() and (self.model_dir / "model.bin").exists()

    @property
    def model_id(self) -> str:
        return f"whisper-{MODEL_NAME}"

    def _get_worker(self) -> JsonLineWorker:
        with self._lock:
            w = self._worker
            if w is not None and (not w.alive() or time.monotonic() - w.last_used > self.idle_s):
                w.close()  # idle for long: reload (frees the RAM in between)
                w = self._worker = None
            if w is None:
                script = Path(__file__).with_name("whisper_worker.py")
                try:
                    w = JsonLineWorker([str(self.python), "-I", str(script), str(self.model_dir), str(default_threads())],
                                       "Whisper", ready_timeout=180.0)
                except WorkerError as exc:
                    raise WhisperError(str(exc)) from exc
                self._worker = w
                self.log(f"Whisper {MODEL_NAME} loaded ({default_threads()} threads)")
            return w

    def warm(self) -> None:
        """Load the model in the background, so the first sentence does not wait for it."""
        if self.installed():
            threading.Thread(target=lambda: self._safe_load(), name="whisper-warm", daemon=True).start()

    def _safe_load(self) -> None:
        try:
            self._get_worker()
        except WhisperError as exc:
            self.log(str(exc))

    def transcribe(self, audio: bytes, *, language: Optional[str] = None, prompt: str = "") -> str:
        """Audio (WAV, WebM, Ogg, MP3...) to text."""
        if not self.installed():
            raise WhisperError("Whisper is not installed (localmesh voice install whisper).")
        worker = self._get_worker()
        try:
            msg = worker.request({"audio": base64.b64encode(audio).decode(), "language": language or None,
                                  "prompt": prompt or None}, timeout=120.0)
        except WorkerError as exc:
            raise WhisperError(str(exc)) from exc
        return str(msg.get("text") or "").strip()

    def close(self) -> None:
        with self._lock:
            if self._worker is not None:
                self._worker.close()
                self._worker = None

    # -- installation (localmesh voice install whisper) --------------------------------------------
    def install(self, *, say: Callable[[str], None] = print) -> Path:
        if not self.python.exists():
            say(f"Creating the Whisper environment in {self.home / 'venv'} ...")
            self.home.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-m", "venv", str(self.home / "venv")], check=True)
        subprocess.run([str(self.python), "-m", "pip", "install", "-q", *PACKAGES], check=True)
        if not (self.model_dir / "model.bin").exists():
            say(f"Downloading Whisper {MODEL_NAME} (about 1.6 GB) ...")
            self.model_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(self.python), "-I", "-c",
                            "import sys; from huggingface_hub import snapshot_download as s; "
                            "s(sys.argv[1], local_dir=sys.argv[2])", MODEL_REPO, str(self.model_dir)], check=True)
        return self.model_dir
