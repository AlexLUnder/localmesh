"""Images and speech behind LocalMesh: the FLUX worker and a Speaches server.

LocalMesh does not run these models itself. It brokers two services that already exist on the user's machines:

* an **image worker** with the FLUX worker's API (`POST /generate`, `GET /health`): it takes the GPU in turns
  with the chat model, answering 503 + Retry-After while the turn is being prepared; LocalMesh waits and
  retries, so a client sees one slow request instead of a refusal;
* a **Speaches** server (OpenAI-compatible `/v1/audio/transcriptions` and `/v1/audio/speech`), which runs
  Whisper and Kokoro on the CPU.

Clients use OpenAI's formats on LocalMesh (`/v1/images/generations`, `/v1/audio/...`) with LocalMesh's token.
"""

from __future__ import annotations

import base64
import math
import threading
import time
from typing import Any, Callable, Optional

import httpx

from localmesh.runtime.probe import probe_timeout

#: the FLUX worker's limits (living-table-flux-http/validation.py)
FLUX_MAX_SIDE = 1280
FLUX_MIN_SIDE = 256
FLUX_MAX_PIXELS = 1280 * 768
FLUX_SIDE_MULTIPLE = 16


#: the states of a job that is over; anything else (queued, writing, running, in_progress) is still being worked on
FINISHED_STATES = frozenset({"completed", "failed", "cancelled"})


def evict_finished(jobs: dict, limit: int) -> None:
    """Drop the oldest finished jobs until at most `limit` are kept (dicts keep insertion order). A job still queued
    or running is never dropped, even past the limit: its poller would see a 404 for work that is going on."""
    over = len(jobs) - limit
    if over <= 0:
        return
    for key in [k for k, j in jobs.items() if _job_status(j) in FINISHED_STATES][:over]:
        jobs.pop(key, None)


def _job_status(job: Any) -> Any:
    return job.get("status") if isinstance(job, dict) else getattr(job, "status", None)
FLUX_MAX_STEPS = 32


class MediaError(RuntimeError):
    def __init__(self, status: int, message: str, *, retry_after_s: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after_s = retry_after_s


def fit_size(size: Optional[str]) -> tuple[int, int]:
    """An OpenAI `size` ("1024x1024", "1536x1024", "auto") as the largest worker size with the same shape."""
    w, h = 1024, 1024
    if size and size != "auto":
        try:
            a, b = size.lower().split("x")
            w, h = max(1, int(a)), max(1, int(b))
        except ValueError:
            raise MediaError(400, f"size must look like 1024x1024, not '{size}'.") from None
    scale = min(1.0, FLUX_MAX_SIDE / max(w, h), math.sqrt(FLUX_MAX_PIXELS / (w * h)))
    w, h = w * scale, h * scale
    if min(w, h) < FLUX_MIN_SIDE:  # very long thin shapes: keep the short side at the minimum
        k = FLUX_MIN_SIDE / min(w, h)
        w, h = min(FLUX_MAX_SIDE, w * k), min(FLUX_MAX_SIDE, h * k)

    def snap(v: float) -> int:
        return max(FLUX_MIN_SIDE, int(v) // FLUX_SIDE_MULTIPLE * FLUX_SIDE_MULTIPLE)

    w2, h2 = snap(w), snap(h)
    while w2 * h2 > FLUX_MAX_PIXELS:
        if w2 >= h2:
            w2 -= FLUX_SIDE_MULTIPLE
        else:
            h2 -= FLUX_SIDE_MULTIPLE
    return w2, h2


class ImageWorker:
    """Client of a FLUX worker (`/generate`, `/health`). Thread-safe; one render at a time from this node."""

    def __init__(self, url: str, *, token: Optional[str] = None, render_timeout_s: float = 600.0,
                 max_wait_s: float = 900.0, sleep: Callable[[float], None] = time.sleep) -> None:
        self.url = url.rstrip("/")
        if self.url.endswith("/health"):
            self.url = self.url[: -len("/health")]
        self.token = token
        self.render_timeout_s = render_timeout_s
        self.max_wait_s = max_wait_s
        self._sleep = sleep
        self._lock = threading.Lock()
        self.last_error = ""

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def health(self) -> Optional[dict[str, Any]]:
        try:
            r = httpx.get(f"{self.url}/health", headers=self._headers(), timeout=probe_timeout(self.url, 4.0))
            return r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    def generate(self, prompt: str, *, width: int, height: int, steps: int = 18, guidance: float = 3.5,
                 seed: Optional[int] = None, references_b64: Optional[list[str]] = None,
                 cancel: Optional[threading.Event] = None, on_wait: Optional[Callable[[str, int], None]] = None,
                 on_phase: Optional[Callable[[str, str], None]] = None) -> dict[str, Any]:
        """Render one PNG. Waits through GPU turns (503 + Retry-After) up to `max_wait_s`. `on_phase` hears the
        timed phases: "generate" (the request is sent), "queue" (the worker says the GPU is busy), "transfer".

        Returns {"png": bytes, "elapsed_s": render seconds, "waited_s": seconds spent waiting for the GPU}.
        """
        body: dict[str, Any] = {
            "prompt": prompt, "width": width, "height": height, "steps": max(1, min(FLUX_MAX_STEPS, int(steps))),
            "guidance_scale": float(guidance), "lora_name": None,  # null = no LoRA (absent = the game's sprite LoRA)
            "reference_images_base64": references_b64 or [],
        }
        if seed is not None:
            body["seed"] = int(seed)
        def say(phase: str, detail: str = "") -> None:  # timing never fails the render
            if on_phase is not None:
                try:
                    on_phase(phase, detail)
                except Exception:  # pragma: no cover - a hook that broke
                    pass

        t0 = time.monotonic()
        if not self._lock.acquire(blocking=False):  # another picture of this LocalMesh is on the worker
            say("queue", "another picture is rendering on the worker")
            self._lock.acquire()
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise MediaError(499, "Cancelled.")
                say("generate")
                try:
                    with httpx.stream("POST", f"{self.url}/generate", json=body, headers=self._headers(),
                                      timeout=httpx.Timeout(self.render_timeout_s, connect=5.0)) as r:
                        if r.status_code == 200:
                            say("transfer")
                        r.read()
                except httpx.HTTPError as exc:
                    self.last_error = f"image worker unreachable: {exc}"
                    raise MediaError(503, f"The image worker at {self.url} is not reachable.") from exc
                if r.status_code == 200:
                    data = r.json()
                    self.last_error = ""
                    return {"png": base64.b64decode(data["image_base64"]), "elapsed_s": float(data.get("elapsed_sec") or 0),
                            "waited_s": round(time.monotonic() - t0 - float(data.get("elapsed_sec") or 0), 1)}
                detail = _detail(r)
                if r.status_code == 503:
                    waited = time.monotonic() - t0
                    retry = int(r.headers.get("Retry-After") or 10)
                    if waited + retry > self.max_wait_s:
                        raise MediaError(503, f"The GPU stayed busy for {int(waited)} s ({detail}).", retry_after_s=retry)
                    if on_wait is not None:
                        on_wait(detail, retry)
                    say("queue", f"the image worker says the GPU is busy ({detail})")
                    self._sleep(max(2, min(retry, 20)))
                    continue
                self.last_error = f"HTTP {r.status_code}: {detail}"
                raise MediaError(400 if r.status_code in (400, 422) else 502, f"Image worker: {detail}")
        finally:
            self._lock.release()


class SpeechService:
    """Client of a Speaches server (OpenAI audio API)."""

    def __init__(self, url: str, *, api_key: Optional[str] = None, stt_model: Optional[str] = None,
                 tts_model: Optional[str] = None, voice: Optional[str] = None) -> None:
        self.url = url.rstrip("/")
        if self.url.endswith("/v1"):
            self.url = self.url[:-3]
        self.api_key = api_key
        self.stt_model = stt_model
        self.tts_model = tts_model
        self.voice = voice
        # None = never probed. (0.0 looked "fresh" for the first minute after boot: time.monotonic() starts near 0 on
        # a just-booted machine, so a new CI runner, or a mini-PC right after a reboot, saw no speech models at all)
        self._models: tuple[Optional[float], list[dict[str, Any]]] = (None, [])

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def models(self, fresh: bool = False) -> list[dict[str, Any]]:
        at, cached = self._models
        if not fresh and at is not None and time.monotonic() - at < 60:
            return cached
        try:
            r = httpx.get(f"{self.url}/v1/models", headers=self._headers(), timeout=probe_timeout(self.url, 4.0))
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            data = r.json().get("data", [])
        except (httpx.HTTPError, ValueError):
            # one slow or failed probe must not hide speech for a minute: keep the last good list and retry soon
            self._models = (time.monotonic() - 55, cached)
            return cached
        self._models = (time.monotonic(), data)
        return data

    def _is_localmesh(self) -> bool:
        """The speech server is another LocalMesh node (its model list names LocalMesh's own models)."""
        return any(str(m.get("owned_by") or "") == "localmesh" for m in self.models())

    def _pick(self, task: str, wanted: Optional[str]) -> Optional[str]:
        ids = [m["id"] for m in self.models() if m.get("task") == task]
        if wanted and wanted in ids:
            return wanted
        return ids[0] if ids else None

    def status(self) -> dict[str, Any]:
        stt = self._pick("automatic-speech-recognition", self.stt_model)
        tts = self._pick("text-to-speech", self.tts_model)
        return {"url": self.url, "transcription": stt, "speech": tts, "voice": self.voice if tts else None}

    def transcribe(self, audio: bytes, filename: str, content_type: str, fields: dict[str, str]) -> httpx.Response:
        model = fields.get("model")
        chosen = self._pick("automatic-speech-recognition", model if model and "/" in model else self.stt_model)
        if chosen is None:
            raise MediaError(503, "No transcription model is installed in Speaches.")
        data = {k: v for k, v in fields.items() if v is not None}
        data["model"] = chosen
        try:
            return httpx.post(f"{self.url}/v1/audio/transcriptions", headers=self._headers(), data=data,
                              files={"file": (filename or "audio.webm", audio, content_type or "application/octet-stream")},
                              timeout=300.0)
        except httpx.HTTPError as exc:
            raise MediaError(503, f"Speaches at {self.url} is not reachable.") from exc

    def speech(self, body: dict[str, Any]) -> httpx.Response:
        model = body.get("model")
        chosen = self._pick("text-to-speech", model if model and "/" in model else self.tts_model)
        if chosen is None:
            raise MediaError(503, "No text-to-speech model is installed in Speaches.")
        payload = {**body, "model": chosen}
        if not self._is_localmesh():
            payload.pop("language", None)  # LocalMesh's own hint (a Piper voice by language); Speaches does not take it
        voice = payload.get("voice")
        if not voice or voice in _OPENAI_VOICES:  # OpenAI voice names mean "the default voice" here
            if self.voice:
                payload["voice"] = self.voice
            else:
                payload.pop("voice", None)
        try:
            return httpx.post(f"{self.url}/v1/audio/speech", headers=self._headers(), json=payload, timeout=300.0)
        except httpx.HTTPError as exc:
            raise MediaError(503, f"Speaches at {self.url} is not reachable.") from exc


_OPENAI_VOICES = {"alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"}


def _detail(r: httpx.Response) -> str:
    try:
        d = r.json().get("detail")
        return str(d) if d else r.text[:200]
    except ValueError:
        return r.text[:200]


def parse_multipart(body: bytes, content_type: str) -> tuple[dict[str, str], list[tuple[str, str, str, bytes]]]:
    """multipart/form-data without python-multipart: (fields, [(field, filename, content type, data)])."""
    from email.parser import BytesParser
    from email.policy import HTTP

    if not content_type.lower().startswith("multipart/form-data"):
        raise MediaError(400, "Send the audio as multipart/form-data (a 'file' field).")
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        raise MediaError(400, "Malformed multipart body.")
    fields: dict[str, str] = {}
    files: list[tuple[str, str, str, bytes]] = []
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        data = part.get_payload(decode=True) or b""
        if filename is not None:
            files.append((str(name), filename, part.get_content_type(), data))
        else:
            fields[str(name)] = data.decode("utf-8", errors="replace")
    return fields, files
