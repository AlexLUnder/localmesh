"""Side-by-side comparison of two LocalMesh benchmark reports."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from localmesh.benchmark.runner import BenchmarkReport


class BenchmarkComparison(BaseModel):
    """Delta metrics between a baseline report (A) and a candidate report (B)."""

    baseline_label: str
    candidate_label: str
    tps_baseline: float
    tps_candidate: float
    tps_delta_pct: float
    swap_ms_baseline: float
    swap_ms_candidate: float
    swap_delta_ms: float
    peak_mem_baseline_gb: float
    peak_mem_candidate_gb: float
    peak_mem_delta_gb: float
    pass_rate_baseline: float
    pass_rate_candidate: float
    avg_quality_baseline: float
    avg_quality_candidate: float
    quality_delta: float


def compare_reports(baseline: BenchmarkReport, candidate: BenchmarkReport) -> BenchmarkComparison:
    """Compute throughput, swap latency, memory, and quality deltas between two reports."""
    tps_a = baseline.summary.avg_tokens_per_second
    tps_b = candidate.summary.avg_tokens_per_second
    tps_delta_pct = round(((tps_b - tps_a) / tps_a) * 100.0, 1) if tps_a > 0 else 0.0

    q_a = round(
        sum(c.quality_score for c in baseline.cases) / max(1, len(baseline.cases)),
        2,
    )
    q_b = round(
        sum(c.quality_score for c in candidate.cases) / max(1, len(candidate.cases)),
        2,
    )

    return BenchmarkComparison(
        baseline_label=f"{baseline.backend_name} ({baseline.hardware_profile.tier.label})",
        candidate_label=f"{candidate.backend_name} ({candidate.hardware_profile.tier.label})",
        tps_baseline=tps_a,
        tps_candidate=tps_b,
        tps_delta_pct=tps_delta_pct,
        swap_ms_baseline=baseline.summary.avg_swap_time_ms,
        swap_ms_candidate=candidate.summary.avg_swap_time_ms,
        swap_delta_ms=round(candidate.summary.avg_swap_time_ms - baseline.summary.avg_swap_time_ms, 2),
        peak_mem_baseline_gb=baseline.summary.max_peak_memory_gb,
        peak_mem_candidate_gb=candidate.summary.max_peak_memory_gb,
        peak_mem_delta_gb=round(
            candidate.summary.max_peak_memory_gb - baseline.summary.max_peak_memory_gb, 2
        ),
        pass_rate_baseline=baseline.summary.pass_rate,
        pass_rate_candidate=candidate.summary.pass_rate,
        avg_quality_baseline=q_a,
        avg_quality_candidate=q_b,
        quality_delta=round(q_b - q_a, 2),
    )


def load_report(path: Path) -> BenchmarkReport:
    return BenchmarkReport.model_validate_json(path.read_text(encoding="utf-8"))
