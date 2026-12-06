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


def synth(text: str) -> tuple[bytes, list, object]:
    """WAV bytes, the phonemes said, and the samples of each phoneme when the voice gives them (else None)."""
    audio = bytearray()
    phonemes: list = []
    aligned: list = []
    exact = True
    rate = voice.config.sample_rate
    for chunk in voice.synthesize(text, include_alignments=True):
        rate = chunk.sample_rate
        if phonemes:
            phonemes.append(" ")  # between Piper's sentences
            aligned.append(0)
        audio += chunk.audio_int16_bytes
        phonemes += list(chunk.phonemes or [])
        if chunk.phoneme_alignments:
            aligned += [a.num_samples for a in chunk.phoneme_alignments if a.phoneme in (chunk.phonemes or [])]
        else:
            exact = False
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(audio))
    return buf.getvalue(), phonemes, (aligned if exact and len(aligned) == len(phonemes) else None)


synth("Ok.")  # warm-up: the first real sentence does not pay for the load
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
    except ValueError:
        continue
    try:
        wav, phonemes, aligned = synth(str(req["text"]))
        out = {"id": req["id"], "wav": base64.b64encode(wav).decode(), "phonemes": phonemes, "aligned": aligned}
    except Exception as exc:  # noqa: BLE001  (reported to the caller)
        out = {"id": req.get("id"), "error": str(exc)}
    print(json.dumps(out), flush=True)
