"""Local voices with Piper: fast speech on the CPU (about 0.1-0.5 s per sentence), one worker process per voice.

Piper lives in its own environment under ``~/.localmesh/piper`` (``venv/`` and ``voices/*.onnx``), created by
``localmesh voice install <voice>``. LocalMesh only talks to the worker process over a pipe.
"""

from __future__ import annotations

import base64
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import httpx

from localmesh.runtime.jsonl_worker import JsonLineWorker, WorkerError

PIPER_PACKAGE = "piper-tts==1.9.0"
VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
#: voices tried first for a language (the owner's choice for Italian; a clear British voice for English)
PREFERRED = {"it": "it_IT-paola-medium", "en": "en_GB-cori-high"}
_VOICE_RE = re.compile(r"^([a-z]{2,3})_([A-Z]{2})-([A-Za-z0-9_]+)-(x_low|low|medium|high)$")


class PiperError(RuntimeError):
    pass


def piper_home() -> Path:
    return Path(os.environ.get("LOCALMESH_PIPER_HOME") or Path.home() / ".localmesh" / "piper")


def voice_urls(voice: str) -> tuple[str, str]:
    """Download URLs of a voice's model and config in the rhasspy/piper-voices repository."""
    m = _VOICE_RE.match(voice)
    if not m:
        raise PiperError(f"'{voice}' is not a Piper voice name (expected e.g. it_IT-paola-medium).")
    lang, region, name, quality = m.groups()
    base = f"{VOICES_URL}/{lang}/{lang}_{region}/{name}/{quality}/{voice}.onnx"
    return base, base + ".json"


class _Worker(JsonLineWorker):
    """One loaded Piper voice (piper_worker.py, run by the Piper environment's Python)."""

    def __init__(self, python: Path, model: Path, log: Callable[[str], None]) -> None:
        script = Path(__file__).with_name("piper_worker.py")
        try:
            super().__init__([str(python), "-I", str(script), str(model)], f"The Piper voice {model.stem}")
        except WorkerError as exc:
            raise PiperError(str(exc)) from exc
        log(f"voice {model.stem} loaded")

    def synthesize(self, text: str, timeout: float = 60.0) -> dict:
        """{"wav": bytes, "phonemes": [...], "aligned": [samples per phoneme] or None}."""
        try:
            msg = self.request({"text": text}, timeout)
        except WorkerError as exc:
            raise PiperError(str(exc)) from exc
        return {"wav": base64.b64decode(msg["wav"]), "phonemes": list(msg.get("phonemes") or []),
                "aligned": msg.get("aligned")}


class PiperTTS:
    """The Piper voices installed on this node. A voice is loaded on first use and dropped after `idle_s` unused."""

    def __init__(self, home: Optional[Path] = None, *, idle_s: float = 900.0,
                 log: Callable[[str], None] = lambda m: print(f"[LocalMesh voice] {m}", file=sys.stderr)) -> None:
        self.home = home or piper_home()
        self.idle_s = idle_s
        self.log = log
        self._workers: dict[str, _Worker] = {}
        self._lock = threading.Lock()

    @property
    def python(self) -> Path:
        override = os.environ.get("LOCALMESH_PIPER_PYTHON")
        if override:
            return Path(override)
        venv = self.home / "venv"
        return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    @property
    def voices_dir(self) -> Path:
        return Path(os.environ.get("LOCALMESH_PIPER_VOICES") or self.home / "voices")

    def voices(self) -> list[str]:
        if not self.python.exists() or not self.voices_dir.is_dir():
            return []
        return sorted(p.stem for p in self.voices_dir.glob("*.onnx") if p.with_name(p.name + ".json").exists())

    def voice_for(self, lang: str) -> Optional[str]:
        """The installed voice for a language code ("it", "en-GB"...), the preferred one first."""
        code = (lang or "").lower().replace("-", "_").split("_")[0]
        mine = [v for v in self.voices() if v.lower().startswith(code + "_")]
        if not mine:
            return None
        return PREFERRED[code] if PREFERRED.get(code) in mine else mine[0]

    def synthesize(self, text: str, voice: str) -> bytes:
        """Text to a WAV file (mono, 16 bit)."""
        return self.synthesize_timed(text, voice)["wav"]

    def synthesize_timed(self, text: str, voice: str) -> dict:
        """Text to {"wav", "phonemes", "aligned"}: the audio and what was pronounced (for a face's mouth)."""
        if voice not in self.voices():
            raise PiperError(f"The Piper voice '{voice}' is not installed (localmesh voice install {voice}).")
        with self._lock:
            now = time.monotonic()
            for name, w in list(self._workers.items()):  # drop voices nobody used for a while (they hold RAM)
                if not w.alive() or (name != voice and now - w.last_used > self.idle_s):
                    w.close()
                    del self._workers[name]
            worker = self._workers.get(voice)
            if worker is None:
                worker = self._workers[voice] = _Worker(self.python, self.voices_dir / f"{voice}.onnx", self.log)
        return worker.synthesize(text)

    def close(self) -> None:
        with self._lock:
            for w in self._workers.values():
                w.close()
            self._workers.clear()

    # -- installation (localmesh voice install) ----------------------------------------------------
    def install(self, voice: str, *, say: Callable[[str], None] = print) -> Path:
        """Create the Piper environment if needed and download one voice. Returns the model path."""
        model_url, config_url = voice_urls(voice)
        if not self.python.exists():
            say(f"Creating the Piper environment in {self.home / 'venv'} ...")
            self.home.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-m", "venv", str(self.home / "venv")], check=True)
            subprocess.run([str(self.python), "-m", "pip", "install", "-q", PIPER_PACKAGE], check=True)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        model = self.voices_dir / f"{voice}.onnx"
        for url, dest in ((config_url, model.with_name(model.name + ".json")), (model_url, model)):
            if dest.exists() and dest.stat().st_size > 0:
                continue
            say(f"Downloading {dest.name} ...")
            part = dest.with_name(dest.name + ".part")
            with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as r:
                if r.status_code != 200:
                    raise PiperError(f"Could not download {url} (HTTP {r.status_code}). Check the voice name.")
                with open(part, "wb") as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        fh.write(chunk)
            part.replace(dest)
        return model
