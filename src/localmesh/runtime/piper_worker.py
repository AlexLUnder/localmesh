"""Piper voice worker, run by the Python of the Piper environment (not LocalMesh's): keeps one voice loaded.

Protocol: one JSON line per request on stdin ``{"id", "text"}``, one JSON line per answer on stdout
``{"id", "wav": base64}`` or ``{"id", "error"}``; ``{"ready": true}`` once the voice is loaded.
Piper (piper-tts) is GPL-3.0: it stays in this separate process and is installed on demand
(``localmesh voice install``), never bundled with LocalMesh.
"""

import base64
import io
import json
import os
import sys
import wave

# this file sits next to LocalMesh's own piper.py: keep its folder off the path so `piper` is the library
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

from piper import PiperVoice  # noqa: E402

voice = PiperVoice.load(sys.argv[1])


def synth(text: str) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w)
    return buf.getvalue()


synth("Ok.")  # warm-up: the first real sentence does not pay for the load
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
    except ValueError:
        continue
    try:
        out = {"id": req["id"], "wav": base64.b64encode(synth(str(req["text"]))).decode()}
    except Exception as exc:  # noqa: BLE001  (reported to the caller)
        out = {"id": req.get("id"), "error": str(exc)}
    print(json.dumps(out), flush=True)
