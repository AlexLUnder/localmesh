"""Mouth shapes for a spoken sentence: phonemes with their times, mapped to visemes a face can show.

Piper gives the phonemes it pronounced (IPA, from espeak). Voices exported with alignment output also give how
many audio samples each phoneme took; for the others (most published voices, including Paola and Cori) the
times are estimated: the sentence's audio length shared out by phoneme kind (vowels longer than consonants,
pauses at punctuation), after trimming the silence at both ends of the audio.

Visemes follow the 15 of the Oculus/Meta lip-sync set (sil PP FF TH DD kk CH SS nn RR aa E I O U), which most
avatar and face rigs (VRM, ARKit-style blend shapes, sprite atlases) can map to.
"""

from __future__ import annotations

from typing import Optional, Sequence

_VOWELS = {
    "aa": "aɑɐæa̠ɒʌ",
    "E": "eɛəɜœø",
    "I": "iɪyʏɨ",
    "O": "oɔɵ",
    "U": "uʊɯw",
}
_CONSONANTS = {
    "PP": "pbm",
    "FF": "fvʋ",
    "TH": "θð",
    "DD": "tdɾ",
    "kk": "kgqɢxɣχʁhɦŋ",
    "CH": "ʃʒɕʑçʝj",
    "SS": "szʂʐ",
    "nn": "nlɲʎɫɳ",
    "RR": "rɹʀ",
}
_PHONEME_TO_VISEME: dict[str, str] = {ch: vis for vis, chars in {**_VOWELS, **_CONSONANTS}.items() for ch in chars}
_IGNORED = set("ˈˌːˑ̩̯̃͡‿") | {"̃", "̩", "̯", "͡"}  # stress, length, diacritics: no time of their own
_PAUSE_WEIGHT = {",": 2.2, ";": 2.6, ":": 2.4, ".": 3.0, "!": 3.0, "?": 3.0, "…": 3.0, " ": 0.25}
_VOWEL_WEIGHT = 1.0
_CONSONANT_WEIGHT = 0.62


def viseme_of(phoneme: str) -> str:
    if phoneme in _PAUSE_WEIGHT:
        return "sil"
    for ch in phoneme:
        if ch in _PHONEME_TO_VISEME:
            return _PHONEME_TO_VISEME[ch]
    return "sil"


def _weight(phoneme: str) -> float:
    if phoneme in _PAUSE_WEIGHT:
        return _PAUSE_WEIGHT[phoneme]
    vis = viseme_of(phoneme)
    if vis in _VOWELS:
        return _VOWEL_WEIGHT
    return _CONSONANT_WEIGHT if vis != "sil" else 0.0


def voiced_span(samples: Sequence[int], sample_rate: int, *, threshold: float = 0.02) -> tuple[int, int]:
    """First and last sample above `threshold` of full scale (int16), so the times start when the voice does."""
    limit = int(32767 * threshold)
    n = len(samples)
    start = next((i for i in range(n) if abs(samples[i]) > limit), 0)
    end = next((i for i in range(n - 1, -1, -1) if abs(samples[i]) > limit), n - 1)
    return (start, end + 1) if end >= start else (0, n)


def timeline(
    phonemes: Sequence[str],
    *,
    total_samples: int,
    sample_rate: int,
    samples: Optional[Sequence[int]] = None,
    aligned: Optional[Sequence[int]] = None,
) -> list[dict]:
    """[{"t": start ms, "d": duration ms, "p": phoneme, "v": viseme}] for one sentence.

    `aligned`: samples per phoneme from the voice (exact); otherwise estimated over the voiced part of `samples`.
    Phonemes without a time of their own (stress marks, diacritics) are skipped; consecutive pieces with the same
    viseme are merged, so a face gets one shape per sound it can show."""
    items: list[tuple[str, float]] = []
    if aligned is not None and len(aligned) == len(phonemes):
        cursor = 0.0
        out_exact: list[tuple[str, float, float]] = []
        for p, n in zip(phonemes, aligned):
            if p not in _IGNORED:
                out_exact.append((p, cursor, float(n)))
            cursor += n
        raw = [(p, start / sample_rate * 1000.0, n / sample_rate * 1000.0) for p, start, n in out_exact]
    else:
        items = [(p, _weight(p)) for p in phonemes if p not in _IGNORED]
        items = [(p, w) for p, w in items if w > 0]
        start_s, end_s = voiced_span(samples, sample_rate) if samples is not None else (0, total_samples)
        span_ms = max(1.0, (end_s - start_s) / sample_rate * 1000.0)
        total_w = sum(w for _p, w in items) or 1.0
        cursor = start_s / sample_rate * 1000.0
        raw = []
        for p, w in items:
            d = span_ms * w / total_w
            raw.append((p, cursor, d))
            cursor += d
    merged: list[dict] = []
    for p, t, d in raw:
        v = viseme_of(p)
        if merged and merged[-1]["v"] == v:
            merged[-1]["d"] = round(t + d - merged[-1]["t"])
            merged[-1]["p"] += p
            continue
        merged.append({"t": round(t), "d": max(1, round(d)), "p": p, "v": v})
    return merged
