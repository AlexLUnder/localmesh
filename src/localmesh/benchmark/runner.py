"""Reproducible benchmark runner for comparing open-weight models and pipelines."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from localmesh.benchmark.evaluator import evaluate_output
from localmesh.hardware.profiler import HardwareProfile
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import InferenceBackend
from localmesh.runtime.pool import ModelPoolManager


class BenchmarkCase(BaseModel):
    """A single reproducible benchmark task."""

    id: str
    name: str
    prompt: str
    expected_keywords: list[str] = Field(default_factory=list)
    expect_python_code: bool = False
    explicit_roles: Optional[list[SpecialistRole]] = None


DEFAULT_BENCHMARK_CASES: list[BenchmarkCase] = [
    BenchmarkCase(
        id="code_and_explain",
        name="Python Script + Explanation",
        prompt="Write a Python script to inspect a CSV file and explain clearly how it works.",
        expected_keywords=["csv", "python"],
        expect_python_code=True,
    ),
    BenchmarkCase(
        id="analyze_and_write",
        name="Analysis + Guide",
        prompt="Analyze the benefits of running local AI on consumer hardware and write a short guide.",
        expected_keywords=["local", "consumer"],
    ),
    BenchmarkCase(
        id="full_specialist_chain",
        name="Full Chain (Reasoner -> Coder -> Writer)",
        prompt="Analyze how to stream a large CSV file with low RAM, write the Python code, and explain the solution.",
        expected_keywords=["python", "solution"],
        expect_python_code=True,
        explicit_roles=[SpecialistRole.REASONER, SpecialistRole.CODER, SpecialistRole.WRITER],
    ),
]


class BenchmarkCaseResult(BaseModel):
    """Measured performance and quality metrics for one benchmark case."""

    case_id: str
    case_name: str
    roles_used: list[str]
    models_used: list[str]
    avg_ttft_ms: float
    avg_tokens_per_second: float
    total_generation_time_ms: float
    total_swap_time_ms: float
    swap_count: int
    peak_memory_gb: float
    quality_score: float = Field(ge=0.0, le=1.0)
    passed: bool


class BenchmarkSummary(BaseModel):
    """Aggregate benchmark summary across all cases."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_tokens_per_second: float
    avg_swap_time_ms: float
    max_peak_memory_gb: float


class BenchmarkReport(BaseModel):
    """Full reproducible benchmark report exportable to JSON and Markdown."""

    timestamp_utc: str
    backend_name: str
    hardware_profile: HardwareProfile
    cases: list[BenchmarkCaseResult]
    summary: BenchmarkSummary

    def to_markdown(self) -> str:
        lines = [
            "# LocalMesh Benchmark Report",
            "",
            f"- **Timestamp (UTC):** {self.timestamp_utc}",
            f"- **Backend:** `{self.backend_name}`",
            f"- **Hardware Tier:** {self.hardware_profile.tier.label}",
            f"- **OS / CPU:** {self.hardware_profile.os_name} ({self.hardware_profile.cpu_arch}, {self.hardware_profile.cpu_cores_physical}C/{self.hardware_profile.cpu_cores_logical}T)",
            f"- **RAM:** {self.hardware_profile.ram_total_gb} GB (available: {self.hardware_profile.ram_available_gb} GB)",
            f"- **Safe Memory Budget:** {self.hardware_profile.safe_memory_budget_gb} GB (GPU active: {self.hardware_profile.use_gpu})",
            "",
            "## Task Results",
            "",
            "| Task | Roles | Models | Avg tok/s | TTFT (ms) | Swap (ms) | Peak Mem (GB) | Score | Status |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for c in self.cases:
            status = "PASS" if c.passed else "FAIL"
            lines.append(
                f"| {c.case_name} | {' -> '.join(c.roles_used)} | {', '.join(c.models_used)} "
                f"| {c.avg_tokens_per_second:.1f} | {c.avg_ttft_ms:.1f} | {c.total_swap_time_ms:.1f} "
                f"| {c.peak_memory_gb:.2f} | {c.quality_score:.2f} | {status} |"
            )

        lines.extend(
            [
                "",
                "## Summary",
                "",
                f"- **Pass Rate:** {self.summary.passed_cases}/{self.summary.total_cases} ({self.summary.pass_rate * 100:.0f}%)",
                f"- **Average Throughput:** {self.summary.avg_tokens_per_second:.1f} tok/s",
                f"- **Average Hot-Swap Overhead:** {self.summary.avg_swap_time_ms:.1f} ms",
                f"- **Estimated Peak Memory:** {self.summary.max_peak_memory_gb:.2f} GB / {self.hardware_profile.safe_memory_budget_gb:.2f} GB",
                "",
            ]
        )
        return "\n".join(lines)

    def save(self, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "benchmark_report.json"
        md_path = output_dir / "benchmark_report.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path


class BenchmarkRunner:
    """Executes standardized tasks against a LocalMesh pipeline and produces comparable metrics."""

    def __init__(
        self,
        registry: ModelRegistry,
        profile: HardwareProfile,
        backend: InferenceBackend,
    ) -> None:
        self.registry = registry
        self.profile = profile
        self.backend = backend

    def run(
        self,
        cases: Optional[list[BenchmarkCase]] = None,
        *,
        use_router_model: bool = True,
    ) -> BenchmarkReport:
        active_cases = cases or DEFAULT_BENCHMARK_CASES
        results: list[BenchmarkCaseResult] = []

        for case in active_cases:
            with ModelPoolManager(self.backend, self.profile) as pool:
                pipeline = CollaborationPipeline(self.registry, self.profile, pool)
                run_res = pipeline.run(
                    case.prompt,
                    use_router_model=use_router_model,
                    explicit_roles=case.explicit_roles,
                )

                step_count = max(1, len(run_res.steps))
                avg_ttft = round(sum(s.ttft_ms for s in run_res.steps) / step_count, 2)
                avg_tps = round(sum(s.tokens_per_second for s in run_res.steps) / step_count, 2)

                evaluation = evaluate_output(
                    final_answer=run_res.final_answer,
                    all_step_outputs=[s.output for s in run_res.steps],
                    expected_keywords=case.expected_keywords,
                    expect_python_code=case.expect_python_code,
                )
                quality_score = evaluation.score
                passed = quality_score >= 0.6 and evaluation.non_empty and evaluation.no_repetition_loop

                results.append(
                    BenchmarkCaseResult(
                        case_id=case.id,
                        case_name=case.name,
                        roles_used=[s.role.value for s in run_res.steps],
                        models_used=[s.model_id for s in run_res.steps],
                        avg_ttft_ms=avg_ttft,
                        avg_tokens_per_second=avg_tps,
                        total_generation_time_ms=run_res.total_generation_time_ms,
                        total_swap_time_ms=run_res.total_swap_time_ms,
                        swap_count=run_res.pool_stats.swap_count,
                        peak_memory_gb=run_res.pool_stats.peak_memory_gb,
                        quality_score=quality_score,
                        passed=passed,
                    )
                )

        total = len(results)
        passed_count = sum(1 for r in results if r.passed)
        summary = BenchmarkSummary(
            total_cases=total,
            passed_cases=passed_count,
            pass_rate=round(passed_count / total, 2) if total else 0.0,
            avg_tokens_per_second=round(sum(r.avg_tokens_per_second for r in results) / total, 2) if total else 0.0,
            avg_swap_time_ms=round(sum(r.total_swap_time_ms for r in results) / total, 2) if total else 0.0,
            max_peak_memory_gb=round(max((r.peak_memory_gb for r in results), default=0.0), 2),
        )

        return BenchmarkReport(
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            backend_name=self.backend.__class__.__name__,
            hardware_profile=self.profile,
            cases=results,
            summary=summary,
        )
