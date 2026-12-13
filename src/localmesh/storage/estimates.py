"""How long a media job usually takes (D12): an interval learned from this node's own finished jobs of the same kind
and settings bucket, given only once there are enough of them. Pure functions: the job log feeds them its measured
runs, and scripts/measure_gpu_queue.py scores the intervals shown against the real times."""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

#: an estimate needs at least this many comparable finished jobs; with fewer there is no number at all
MIN_SAMPLES = 5
#: the newest comparable jobs an estimate is drawn from (older ones describe an older engine or model)
WINDOW = 30
#: the interval is the 10th to the 90th percentile of those jobs: one odd run does not widen it
LOW_Q, HIGH_Q = 0.10, 0.90
#: what the estimate covers: the job's own work once it has the GPU. Writing the prompt or the lyrics (the chat
#: model) and the wait for the GPU are not in it; the GPU switch and the model load are (the person waits for them)
NOT_COVERED = ("forward", "prompt", "queue")
#: a bound under this many seconds is shown (and rounded) in 5 s steps, above it in whole minutes
SECONDS_UNDER = 90


def _rank(sorted_vals: list[float], q: float) -> float:
    """Nearest-rank percentile (no interpolation: every bound is a time some job really took)."""
    k = max(1, math.ceil(q * len(sorted_vals)))
    return sorted_vals[min(len(sorted_vals), k) - 1]


def _round_bound(v: float, up: bool) -> int:
    """5 s steps under SECONDS_UNDER, whole minutes above: what the card can say without decimals."""
    r = (math.ceil(v / 5) if up else math.floor(v / 5)) * 5
    if r < SECONDS_UNDER:
        return int(r)
    return int((math.ceil(v / 60) if up else math.floor(v / 60)) * 60)


def _step_above(v: int) -> int:
    return v + 5 if v + 5 < SECONDS_UNDER else (v // 60 + 1) * 60


def friendly(low: float, high: float) -> tuple[int, int]:
    """The interval rounded outwards to values a person reads at a glance (40–55 s, 2–3 min), never empty."""
    low, high = max(0.0, float(low)), max(0.0, float(high))
    if high < low:
        low, high = high, low
    lo, hi = _round_bound(low, up=False), _round_bound(high, up=True)
    if hi <= lo:
        hi = _step_above(lo)
    return lo, hi


def interval(samples: Iterable[float]) -> Optional[dict[str, Any]]:
    """{low_s, high_s, samples} from the durations (seconds) of comparable finished jobs, newest first; None with
    fewer than MIN_SAMPLES of them: no number is ever made up."""
    vals = [float(s) for s in samples if s is not None and float(s) > 0][:WINDOW]
    if len(vals) < MIN_SAMPLES:
        return None
    vals.sort()
    lo, hi = friendly(_rank(vals, LOW_Q), _rank(vals, HIGH_Q))
    return {"low_s": lo, "high_s": hi, "samples": len(vals)}


def with_queue(render: dict[str, Any], ahead: list[tuple[float, float, float]]) -> dict[str, Any]:
    """The estimate of a job that waits behind others: its own interval plus what is left of each job ahead
    ((low_s, high_s, seconds it has already run) each, from their own estimates)."""
    lo = sum(max(0.0, a_lo - ran) for a_lo, _, ran in ahead)
    hi = sum(max(0.0, a_hi - ran) for _, a_hi, ran in ahead)
    total_lo, total_hi = friendly(render["low_s"] + lo, render["high_s"] + hi)
    return {**render, "low_s": total_lo, "high_s": total_hi, "covers": "queue", "ahead": len(ahead),
            "render": [render["low_s"], render["high_s"]]}


def inside(estimate: Optional[dict[str, Any]], took_s: Optional[float]) -> Optional[bool]:
    """Whether a real time fell inside the interval shown (bounds included); None when there is nothing to score."""
    if not estimate or took_s is None:
        return None
    return float(estimate["low_s"]) <= float(took_s) <= float(estimate["high_s"])


def took(phases: list[dict[str, Any]], covers: str = "render") -> Optional[float]:
    """What a finished job really took, in the terms of its estimate: the phases it covers ("queue": the wait for
    the GPU too). None when a phase was not measured (left open or lost)."""
    if not phases or any(p.get("duration_s") is None for p in phases):
        return None
    skip = NOT_COVERED if covers != "queue" else tuple(x for x in NOT_COVERED if x != "queue")
    return round(sum(float(p["duration_s"]) for p in phases if p["phase"] not in skip), 1)
