"""Whisper worker, run by the Python of the Whisper environment (not LocalMesh's): keeps the model loaded.

Usage: ``whisper_worker.py <model dir> <threads>``. Protocol: one JSON line per request on stdin
``{"id", "audio": base64, "language"?, "prompt"?}``, one JSON line per answer on stdout ``{"id", "text"}`` or
``{"id", "error"}``; ``{"ready": true}`` once the model is loaded.
"""

import base64
import io
import json
import os
import sys
import wave

# this file sits next to LocalMesh's own modules: keep its folder off the path
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

import numpy as np  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

RATE = 16000
model = WhisperModel(sys.argv[1], device="cpu", compute_type="int8", cpu_threads=int(sys.argv[2]))


def _resample(x: "np.ndarray", rate: int) -> "np.ndarray":
    if rate == RATE or not len(x):
        return x
    n = int(len(x) * RATE / rate)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def decode(data: bytes) -> "np.ndarray":
    """16 kHz mono float32. WAV directly; anything else (the browser's WebM/Ogg, MP3...) through PyAV.
    (faster_whisper.decode_audio passes an argument recent PyAV versions no longer take.)"""
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data)) as w:
            rate, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
        if width == 2:
            x = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1)
            return _resample(x, rate)
    import av

    out = []
    with av.open(io.BytesIO(data), mode="r") as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        for frame in container.decode(audio=0):
            for f in resampler.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    if not out:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(out).astype(np.float32) / 32768.0


def transcribe(audio: "np.ndarray", language, prompt) -> str:
    if len(audio) < RATE // 10:
        return ""
    segments, _ = model.transcribe(
        audio, language=language, initial_prompt=prompt, beam_size=1, condition_on_previous_text=False,
        vad_filter=True,  # silence and noise are skipped, not "heard" as subtitle credits
    )
    return "".join(s.text for s in segments).strip()


transcribe(np.zeros(RATE, dtype=np.float32) + 1e-4, "it", None)  # warm-up
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
    except ValueError:
        continue
    try:
        text = transcribe(decode(base64.b64decode(req["audio"])), req.get("language"), req.get("prompt"))
        out = {"id": req["id"], "text": text}
    except Exception as exc:  # noqa: BLE001  (reported to the caller)
        out = {"id": req.get("id"), "error": str(exc)}
    print(json.dumps(out), flush=True)
