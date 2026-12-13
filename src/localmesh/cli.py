"""User-friendly Typer CLI for LocalMesh."""

from __future__ import annotations

import os
import subprocess
import sys

from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from rich.table import Table

from localmesh.api import create_app
from localmesh.benchmark.comparator import compare_reports, load_report
from localmesh.benchmark.runner import BenchmarkRunner
from localmesh.desktop import launch_desktop_app
from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
from localmesh.mcp.server import LocalMeshMCPServer
from localmesh.mesh.coordinator import MeshCoordinator
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import InferenceBackend, LlamaServerBackend, MockBackend
from localmesh.runtime.downloader import (
    default_bin_dir,
    default_models_dir,
    download_model,
    find_llama_server,
    find_rpc_server,
    install_llama_server,
)
from localmesh.runtime.pool import ModelPoolManager
from localmesh.security import browse_host_for, default_token_path, resolve_access_token
from localmesh.storage.knowledge import KnowledgeBase
from localmesh.updater import apply_app_update, check_app_update

app = typer.Typer(
    name="localmesh",
    help="Lightweight orchestrator for specialized open-weight AI models on consumer hardware.",
    no_args_is_help=True,
)
console = Console()


_NO_AUTH_HELP = (
    "Allow a non-loopback bind (e.g. 0.0.0.0) WITHOUT an access token. Anyone on your network becomes admin; "
    "use only on a fully trusted network."
)


def _print_access(host: str, port: int, token: Optional[str], explicit: bool) -> None:
    """Show how to reach the UI from other devices, including the one-tap login link."""
    if not token:
        return
    shown_host = browse_host_for(host)
    origin = "explicit --token / LOCALMESH_TOKEN" if explicit else f"auto-generated, stored in {default_token_path()}"
    if not sys.stdout.isatty() and os.environ.get("LOCALMESH_SHOW_TOKEN", "").lower() not in {"1", "true", "yes"}:
        # a service (systemd, scheduled task, docker): its output ends up in logs, so no token there
        console.print(f"[bold]Access token[/bold] ({origin}): not printed in logs. Run `localmesh link` in a "
                      "terminal for the one-tap login link.")
        return
    console.print(
        f"[bold]Access token[/bold] ({origin}): [cyan]{token}[/cyan]\n"
        f"Open on phone/other PCs: [cyan]http://<this-machine-ip-or-tailscale-name>:{port}/?token={token}[/cyan]\n"
        f"Local: [cyan]http://{shown_host}:{port}/?token={token}[/cyan]",
        soft_wrap=True,  # keep the login links copy-pasteable on narrow terminals
    )


def _parse_tier(tier: Optional[int]) -> Optional[HardwareTier]:
    if tier is None:
        return None
    if tier not in (0, 1, 2, 3):
        raise typer.BadParameter("Tier must be 0 (Ultra-Light), 1 (Consumer), 2 (Prosumer), or 3 (Cluster).")
    return HardwareTier(tier)


def _build_backend(
    mock: bool,
    models_dir: Optional[Path],
    *,
    registry: Optional[ModelRegistry] = None,
    speculative: bool = False,
) -> InferenceBackend:
    if mock:
        return MockBackend()
    return LlamaServerBackend(
        models_dir=models_dir,
        registry=registry,
        enable_speculative=speculative,
    )


@app.command()
def doctor(
    tier: Optional[int] = typer.Option(None, "--tier", help="Simulate a hardware tier (0, 1, 2, 3)."),
    smoke: bool = typer.Option(False, "--smoke", help="Run a live llama-server smoke test on the recommended Coder model."),
) -> None:
    """Inspect local hardware and recommend optimal open-weight specialists."""
    profile = HardwareProfiler.detect(override_tier=_parse_tier(tier))
    registry = ModelRegistry.load_default()
    lineup = registry.recommend_for_profile(profile)

    gpu_text = (
        ", ".join(f"{g.name} ({g.vram_total_gb} GB VRAM)" for g in profile.gpus)
        if profile.gpus
        else "No NVIDIA GPU detected (CPU / Unified Memory mode)"
    )

    console.print(
        Panel.fit(
            f"[bold cyan]Detected Tier:[/bold cyan] {profile.tier.label}\n"
            f"[bold]OS / CPU:[/bold] {profile.os_name} ({profile.cpu_arch}) — {profile.cpu_cores_physical} physical / {profile.cpu_cores_logical} logical cores\n"
            f"[bold]RAM:[/bold] {profile.ram_total_gb} GB total ({profile.ram_available_gb} GB available)\n"
            f"[bold]GPU:[/bold] {gpu_text}\n"
            f"[bold]Safe Memory Budget:[/bold] {profile.safe_memory_budget_gb} GB "
            f"(max concurrent models: {profile.recommended_max_concurrent_models})",
            title="LocalMesh Hardware Doctor",
        )
    )

    table = Table(title="Recommended Specialist Lineup")
    table.add_column("Role", style="cyan", no_wrap=True)
    table.add_column("Model", style="bold")
    table.add_column("Quant", justify="center")
    table.add_column("Params", justify="right")
    table.add_column("Est. Memory", justify="right")
    table.add_column("Context", justify="right")
    table.add_column("HuggingFace Repo", style="dim")

    for role, model in lineup.items():
        mem = model.estimated_memory_gb(profile.use_gpu)
        table.add_row(
            role.value,
            model.name,
            model.quantization,
            f"{model.params_b:.1f}B",
            f"{mem:.1f} GB",
            str(model.ctx_size),
            model.hf_repo,
        )

    console.print(table)

    if smoke:
        target = lineup.get(SpecialistRole.CODER) or lineup.get(SpecialistRole.WRITER)
        if target is None:
            console.print("[red]No specialist available for smoke test.[/red]")
            raise typer.Exit(code=1)
        console.print(f"\n[bold cyan]Running live smoke test on {target.id}...[/bold cyan]")
        backend = LlamaServerBackend(registry=registry)
        try:
            load_ms = backend.load(target, profile)
            tuned = backend.last_tuned_config
            gen = backend.generate(
                target,
                target.system_prompt,
                "Reply with a 1-line Python function `def add(a, b): return a + b`.",
                max_tokens=96,
                temperature=0.0,
            )
            ok_non_empty = bool(gen.content.strip())
            ok_ctx = tuned is not None and tuned.ctx_size >= (8192 if profile.tier == HardwareTier.TIER_2_PROSUMER else 2048)
            status = "[bold green]PASS[/bold green]" if (ok_non_empty and ok_ctx) else "[bold red]WARN[/bold red]"
            notes_txt = "; ".join(tuned.notes) if (tuned and tuned.notes) else "None"
            console.print(
                Panel.fit(
                    f"Status: {status}\n"
                    f"Model: {target.id} | Load: {load_ms/1000:.2f}s | Speed: {gen.tokens_per_second:.1f} tok/s\n"
                    f"Effective ctx_size: {tuned.ctx_size if tuned else '-'} | gpu_layers: {tuned.gpu_layers if tuned else '-'}\n"
                    f"Tuning notes: {notes_txt}\n"
                    f"Sample output: {gen.content.strip()[:140]}",
                    title="LocalMesh Smoke Test",
                )
            )
            if not ok_non_empty:
                raise typer.Exit(code=1)
        finally:
            backend.close()


@app.command()
def run(
    prompt: str = typer.Argument(..., help="Prompt to run through the specialized AI pipeline."),
    mock: bool = typer.Option(True, "--mock/--real", help="Use MockBackend (--mock) or real llama-server (--real)."),
    tier: Optional[int] = typer.Option(None, "--tier", help="Simulate a hardware tier (0, 1, 2, 3)."),
    roles: Optional[str] = typer.Option(
        None,
        "--roles",
        help="Force a comma-separated specialist sequence (e.g. reasoner,coder,writer).",
    ),
    use_router_model: bool = typer.Option(
        True,
        "--router-model/--heuristic-router",
        help="Use the LLM router model or zero-memory heuristic router.",
    ),
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Directory containing local .gguf files."),
    speculative: bool = typer.Option(
        False,
        "--speculative/--no-speculative",
        help="Enable speculative decoding with a same-family draft model when available.",
    ),
) -> None:
    """Execute a request by orchestrating local specialist models."""
    profile = HardwareProfiler.detect(override_tier=_parse_tier(tier))
    registry = ModelRegistry.load_default()
    backend = _build_backend(mock=mock, models_dir=models_dir, registry=registry, speculative=speculative)

    explicit_roles: Optional[list[SpecialistRole]] = None
    if roles:
        explicit_roles = [SpecialistRole(r.strip().lower()) for r in roles.split(",") if r.strip()]

    def _on_step(idx: int, total: int, role: SpecialistRole, model_id: str) -> None:
        console.print(f"[cyan]Step {idx}/{total}[/cyan] -> [bold]{role.value}[/bold] ([dim]{model_id}[/dim])")

    with ModelPoolManager(backend, profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool)
        res = pipeline.run(
            prompt,
            use_router_model=use_router_model,
            explicit_roles=explicit_roles,
            on_step_start=_on_step,
        )

    console.print(Panel(res.final_answer, title="Final Answer", border_style="green"))

    summary_table = Table(title="Pipeline Telemetry")
    summary_table.add_column("Step", style="cyan")
    summary_table.add_column("Model")
    summary_table.add_column("Swap (ms)", justify="right")
    summary_table.add_column("Gen (ms)", justify="right")
    summary_table.add_column("tok/s", justify="right")

    for s in res.steps:
        summary_table.add_row(
            s.role.value,
            s.model_id,
            f"{s.swap_time_ms:.1f}",
            f"{s.generation_time_ms:.1f}",
            f"{s.tokens_per_second:.1f}",
        )

    console.print(summary_table)
    console.print(
        f"[dim]Estimated peak memory: {res.pool_stats.peak_memory_gb:.2f} GB / "
        f"{profile.safe_memory_budget_gb:.2f} GB | "
        f"Total swaps: {res.pool_stats.swap_count} ({res.total_swap_time_ms:.1f} ms)[/dim]"
    )


@app.command()
def bench(
    mock: bool = typer.Option(True, "--mock/--real", help="Use MockBackend (--mock) or real llama-server (--real)."),
    tier: Optional[int] = typer.Option(None, "--tier", help="Simulate a hardware tier (0, 1, 2, 3)."),
    out: Path = typer.Option(Path("benchmarks"), "--out", help="Output directory for JSON/Markdown reports."),
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Directory containing local .gguf files."),
    speculative: bool = typer.Option(False, "--speculative/--no-speculative", help="Enable speculative decoding."),
) -> None:
    """Run the reproducible benchmark suite and save JSON and Markdown reports."""
    profile = HardwareProfiler.detect(override_tier=_parse_tier(tier))
    registry = ModelRegistry.load_default()
    backend = _build_backend(mock=mock, models_dir=models_dir, registry=registry, speculative=speculative)

    runner = BenchmarkRunner(registry, profile, backend)
    report = runner.run()
    json_path, md_path = report.save(out)

    table = Table(title=f"LocalMesh Benchmark — {profile.tier.label}")
    table.add_column("Task", style="bold")
    table.add_column("Roles", style="cyan")
    table.add_column("tok/s", justify="right")
    table.add_column("Swap (ms)", justify="right")
    table.add_column("Peak Mem (GB)", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Status", justify="center")

    for c in report.cases:
        badge = "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]"
        table.add_row(
            c.case_name,
            " -> ".join(c.roles_used),
            f"{c.avg_tokens_per_second:.1f}",
            f"{c.total_swap_time_ms:.1f}",
            f"{c.peak_memory_gb:.2f}",
            f"{c.quality_score:.2f}",
            badge,
        )

    console.print(table)
    console.print(f"[green]Reports saved to:[/green] {json_path} and {md_path}")


@app.command()
def compare(
    baseline: Path = typer.Argument(..., help="Path to baseline JSON report."),
    candidate: Path = typer.Argument(..., help="Path to candidate JSON report."),
) -> None:
    """Compare two benchmark reports (e.g., baseline vs. new open-weight model)."""
    rep_a = load_report(baseline)
    rep_b = load_report(candidate)
    diff = compare_reports(rep_a, rep_b)

    table = Table(title="LocalMesh Benchmark Comparison")
    table.add_column("Metric", style="cyan")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Delta", justify="right", style="bold")

    table.add_row(
        "Average throughput (tok/s)",
        f"{diff.tps_baseline:.1f}",
        f"{diff.tps_candidate:.1f}",
        f"{diff.tps_delta_pct:+.1f}%",
    )
    table.add_row(
        "Average swap overhead (ms)",
        f"{diff.swap_ms_baseline:.1f}",
        f"{diff.swap_ms_candidate:.1f}",
        f"{diff.swap_delta_ms:+.1f} ms",
    )
    table.add_row(
        "Peak memory (GB)",
        f"{diff.peak_mem_baseline_gb:.2f}",
        f"{diff.peak_mem_candidate_gb:.2f}",
        f"{diff.peak_mem_delta_gb:+.2f} GB",
    )
    table.add_row(
        "Average quality (0–1)",
        f"{diff.avg_quality_baseline:.2f}",
        f"{diff.avg_quality_candidate:.2f}",
        f"{diff.quality_delta:+.2f}",
    )
    table.add_row(
        "Pass rate",
        f"{diff.pass_rate_baseline * 100:.0f}%",
        f"{diff.pass_rate_candidate * 100:.0f}%",
        f"{(diff.pass_rate_candidate - diff.pass_rate_baseline) * 100:+.0f}%",
    )

    console.print(table)


@app.command()
def pull(
    tier: Optional[int] = typer.Option(None, "--tier", help="Target hardware tier (0, 1, 2, 3)."),
    roles: Optional[str] = typer.Option(
        None,
        "--roles",
        help="Comma-separated roles to download (e.g. coder,writer). Default: all recommended roles.",
    ),
    install_engine: bool = typer.Option(
        True,
        "--install-engine/--no-install-engine",
        help="Automatically download llama-server if missing.",
    ),
    force: bool = typer.Option(False, "--force", help="Re-download even if already present locally."),
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Destination directory for .gguf files."),
    bin_dir: Optional[Path] = typer.Option(None, "--bin-dir", help="Destination directory for llama-server."),
) -> None:
    """Automatically download llama-server and recommended GGUF models for your hardware."""
    profile = HardwareProfiler.detect(override_tier=_parse_tier(tier))
    registry = ModelRegistry.load_default()
    lineup = registry.recommend_for_profile(profile)

    selected_roles = (
        [SpecialistRole(r.strip().lower()) for r in roles.split(",") if r.strip()]
        if roles
        else list(lineup.keys())
    )

    target_models_dir = models_dir or default_models_dir()
    target_bin_dir = bin_dir or default_bin_dir()

    if install_engine:
        console.print("[cyan]Checking llama-server inference engine...[/cyan]")
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Downloading llama-server", total=None)

            def _engine_cb(done: int, total: int) -> None:
                if total > 0:
                    progress.update(task_id, total=total, completed=done)

            res = install_llama_server(
                bin_dir=target_bin_dir,
                prefer_cuda=any(g.vendor == "nvidia" for g in profile.gpus),
                prefer_vulkan=any(g.vendor in {"amd", "intel"} for g in profile.gpus),
                force=force,
                progress_callback=_engine_cb,
            )

        if res.already_installed:
            console.print(f"[green]llama-server ready:[/green] {res.binary_path}")
        else:
            console.print(f"[green]llama-server installed ({res.release_tag}):[/green] {res.binary_path}")

    for role in selected_roles:
        model = lineup.get(role) or registry.select_best_model(role, profile)
        console.print(f"[cyan]Model [{role.value}]:[/cyan] {model.name} ({model.filename})")
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task(f"Downloading {model.id}", total=None)

            def _model_cb(done: int, total: int, task_id=task_id) -> None:
                if total > 0:
                    progress.update(task_id, total=total, completed=done)

            dl = download_model(
                model,
                models_dir=target_models_dir,
                force=force,
                progress_callback=_model_cb,
            )

        size_mb = dl.size_bytes / (1024**2)
        if dl.already_downloaded:
            console.print(f"  [dim]Already present ({size_mb:.1f} MB): {dl.file_path}[/dim]")
        else:
            console.print(f"  [green]Downloaded ({size_mb:.1f} MB):[/green] {dl.file_path}")


@app.command()
def status(
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Directory containing local .gguf files."),
    bin_dir: Optional[Path] = typer.Option(None, "--bin-dir", help="Directory containing llama-server."),
) -> None:
    """Show the installation status of llama-server and downloaded local GGUF models."""
    target_models_dir = models_dir or default_models_dir()
    target_bin_dir = bin_dir or default_bin_dir()
    engine_path = find_llama_server(target_bin_dir)

    engine_str = f"[green]Installed[/green] ({engine_path})" if engine_path else "[yellow]Not installed[/yellow] (run `localmesh pull`)"
    console.print(Panel.fit(f"[bold]llama-server engine:[/bold] {engine_str}\n[bold]Models directory:[/bold] {target_models_dir}", title="LocalMesh Status"))

    registry = ModelRegistry.load_default()
    table = Table(title="Catalog Models")
    table.add_column("ID", style="cyan")
    table.add_column("Role")
    table.add_column("Tier", justify="center")
    table.add_column("Local Status", justify="center")
    table.add_column("Size", justify="right")

    for m in registry.models:
        p = target_models_dir / m.filename
        if p.exists() and p.stat().st_size > 0:
            state = "[green]Ready[/green]"
            size_str = f"{p.stat().st_size / (1024**2):.0f} MB"
        else:
            state = "[dim]Not downloaded[/dim]"
            size_str = "-"
        table.add_row(m.id, m.role.value, str(m.min_tier), state, size_str)

    console.print(table)


@app.command(name="mesh-status")
def mesh_status_cmd(
    config: Optional[Path] = typer.Option(None, "--config", help="Path to mesh.yaml config file."),
    peer: Optional[list[str]] = typer.Option(None, "--peer", help="URL of one or more LocalMesh peers (e.g. http://100.x.y.z:8000)."),
) -> None:
    """Check connectivity and latency of LocalMesh peers on your Tailscale / LAN network."""
    if peer:
        coordinator = MeshCoordinator.from_peer_urls(peer)
    else:
        cfg_path = config or (Path.cwd() / "config" / "mesh.yaml")
        if not cfg_path.exists():
            cfg_path = Path(__file__).resolve().parents[2] / "config" / "mesh.yaml"
        coordinator = MeshCoordinator.from_file(cfg_path)

    results = coordinator.probe_all()
    table = Table(title="LocalMesh — Tailscale / LAN Peers")
    table.add_column("Node", style="cyan")
    table.add_column("URL")
    table.add_column("Status", justify="center")
    table.add_column("Latency", justify="right")
    table.add_column("Tier / Backend")

    for r in results:
        state_lbl = "[green]ONLINE[/green]" if r.online else "[red]OFFLINE[/red]"
        lat = f"{r.latency_ms:.1f} ms" if r.online else "-"
        info = f"{r.tier_label} ({r.backend})" if r.online else (r.error or "Unreachable")
        table.add_row(r.name, r.url, state_lbl, lat, info)

    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", help="HTTP port for the Web UI and OpenAI-compatible API."),
    mock: bool = typer.Option(True, "--mock/--real", help="Use MockBackend (--mock) or real llama-server (--real)."),
    tier: Optional[int] = typer.Option(None, "--tier", help="Simulate a hardware tier (0, 1, 2, 3)."),
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Directory containing local .gguf files."),
    speculative: bool = typer.Option(
        False,
        "--speculative/--no-speculative",
        help="Enable speculative decoding with a same-family draft model when available.",
    ),
    peer: Optional[list[str]] = typer.Option(
        None,
        "--peer",
        help="Remote LocalMesh peer URL over Tailscale/LAN to offload heavy specialists.",
    ),
    mesh_config: Optional[Path] = typer.Option(None, "--mesh-config", help="Path to mesh.yaml peer configuration."),
    token: Optional[str] = typer.Option(
        None,
        "--token",
        envvar="LOCALMESH_TOKEN",
        help="Optional Bearer token to protect API and UI routes over LAN or Tailscale.",
    ),
    engine: str = typer.Option(
        "auto",
        "--engine",
        help="Inference backend engine: auto (uses MLX on Apple Silicon if mlx-lm is installed, else llama-server), llama, or mlx.",
    ),
    allow_code_exec: bool = typer.Option(
        False,
        "--allow-code-exec/--no-code-exec",
        help="Opt-in to execute LLM-generated Python scripts in a temporary folder (disabled by default for security).",
    ),
    rpc: Optional[list[str]] = typer.Option(
        None,
        "--rpc",
        help="Optional llama.cpp RPC worker address(es) (e.g. 192.168.1.50:50052) for wired LAN VRAM pooling.",
    ),
    no_auth: bool = typer.Option(False, "--no-auth", help=_NO_AUTH_HELP),
    external: Optional[list[str]] = typer.Option(
        None,
        "--external",
        envvar="LOCALMESH_EXTERNAL",
        help="MODEL=URL: use a llama-server another service already runs for this catalog model "
        "(e.g. qwen4-35b-a3b=http://127.0.0.1:11450) instead of loading a second copy. Repeatable.",
    ),
    external_pause: Optional[Path] = typer.Option(
        None,
        "--external-pause",
        envvar="LOCALMESH_EXTERNAL_PAUSE",
        help="Marker file another job creates while it stops the --external server on purpose (e.g. a FLUX GPU turn). "
        "While it exists, requests wait for the server instead of falling back to small local models.",
    ),
    gpu_neighbor: Optional[list[str]] = typer.Option(
        None,
        "--gpu-neighbor",
        envvar="LOCALMESH_GPU_NEIGHBORS",
        help="NAME=HEALTH_URL of another service that shares the GPU (e.g. an image worker). Read-only: LocalMesh "
        "shows who holds the card and why a request waits. Repeatable.",
    ),
    external_wait: float = typer.Option(
        1200.0, "--external-wait", help="Longest wait (seconds) for a paused --external server before falling back.",
    ),
    agent_model: str = typer.Option(
        "local",
        "--agent-model",
        envvar="LOCALMESH_AGENT_MODEL",
        help="Model for the project agent: 'local' (this node's coder) or the name of a paired mesh peer whose coder "
        "to use (e.g. a GPU node), while commands still run in this node's sandbox.",
    ),
    allow_blender: bool = typer.Option(
        False,
        "--allow-blender",
        envvar="LOCALMESH_ALLOW_BLENDER",
        help="Let this node run model-written Blender scripts (3D scenes). Blender runs arbitrary Python as your "
        "user, with no sandbox on Windows and macOS: off by default.",
    ),
    chat_priority: bool = typer.Option(
        False,
        "--chat-priority",
        envvar="LOCALMESH_CHAT_PRIORITY",
        help="When a chat waits for the GPU and a --gpu-neighbor holds it with its model loaded but idle (not "
        "rendering), ask that neighbour to unload (POST /unload) so the chat runs sooner. Never interrupts a render.",
    ),
    image_worker: Optional[str] = typer.Option(
        None,
        "--image-worker",
        envvar="LOCALMESH_IMAGE_WORKER",
        help="URL of a FLUX image worker (POST /generate). Enables /v1/images/generations; LocalMesh waits while "
        "the worker takes the GPU in turns with the chat model.",
    ),
    speech_url: Optional[str] = typer.Option(
        None,
        "--speech-url",
        envvar="LOCALMESH_SPEECH_URL",
        help="URL of a Speaches server, or of another LocalMesh that has one. Enables /v1/audio/transcriptions, "
        "/v1/audio/speech and voice in the web app. Its key, if any: LOCALMESH_SPEECH_KEY.",
    ),
    speech_voice: Optional[str] = typer.Option(
        None, "--speech-voice", envvar="LOCALMESH_SPEECH_VOICE",
        help="Default voice for /v1/audio/speech (e.g. if_sara for Italian with Kokoro).",
    ),
    gpu_governor: bool = typer.Option(
        False, "--gpu-governor", envvar="LOCALMESH_GPU_GOVERNOR",
        help="LocalMesh decides who holds the GPU: one queue for the --external chat model, the --image-worker and "
        "video; it stops and starts the chat server with LOCALMESH_GPU_LLM_STOP_CMD / LOCALMESH_GPU_LLM_START_CMD "
        "and unloads idle Ollama models (LOCALMESH_GPU_OLLAMA, comma-separated URLs). The image worker's own turns "
        "must be switched off.",
    ),
    log_level: str = typer.Option("info", "--log-level", envvar="LOCALMESH_LOG_LEVEL",
                                  help="debug | info | warning | error. Logs also go to ~/.localmesh/logs/."),
) -> None:
    """Start the Consumer Web UI and local OpenAI-compatible server (/v1/chat/completions)."""
    from localmesh.logs import setup_logging

    log_file = setup_logging(log_level)
    console.print(f"Logs: {log_file}")
    explicit_token = bool(token)
    token = resolve_access_token(host, token, allow_no_token=no_auth)
    mesh: Optional[MeshCoordinator] = None
    if peer:
        mesh = MeshCoordinator.from_peer_urls(peer)
    elif mesh_config and mesh_config.exists():
        mesh = MeshCoordinator.from_file(mesh_config)

    mesh_line = f"\n[bold]Mesh Peers:[/bold] {len(mesh.peers)} configured" if mesh else ""
    rpc_line = f"\n[bold]LAN VRAM Pool (--rpc):[/bold] {', '.join(rpc)}" if rpc else ""
    if external:
        rpc_line += f"\n[bold]External llama-server:[/bold] {', '.join(external)}"
        if external_pause:
            rpc_line += f" (waits while {external_pause} exists)"
    auth_line = "\n[bold]Security:[/bold] Bearer Token enabled" if token else ""
    exec_line = "\n[bold]Python Auto-Exec:[/bold] [yellow]Enabled (--allow-code-exec)[/yellow]" if allow_code_exec else "\n[bold]Python Auto-Exec:[/bold] Disabled (safe default)"
    console.print(
        Panel.fit(
            f"[bold green]LocalMesh is live![/bold green]\n"
            f"[bold]Consumer Web UI:[/bold] http://{host}:{port}\n"
            f"[bold]OpenAI API:[/bold] http://{host}:{port}/v1/chat/completions\n"
            f"[bold]Mode:[/bold] {'Simulated (--mock)' if mock else 'Real GGUF (--real)'}\n"
            f"[bold]Speculative Decoding:[/bold] {'Enabled' if speculative else 'Disabled'}{mesh_line}{rpc_line}{auth_line}{exec_line}",
            title="LocalMesh Server",
        )
    )
    if mock:
        console.print(
            "[bold yellow]Simulated mode:[/bold yellow] answers are canned demo text. "
            "Add [cyan]--real[/cyan] to run your downloaded GGUF models."
        )
    _print_access(host, port, token, explicit_token)
    if not token and host not in {"127.0.0.1", "localhost", "::1"}:
        console.print(
            "[bold red]Security Warning:[/bold red] --no-auth on a network bind: anyone who can reach this port "
            "can read your chats, delete models and run tools."
        )
    fastapi_app = create_app(
        mock=mock,
        override_tier=_parse_tier(tier),
        models_dir=models_dir,
        speculative=speculative,
        mesh=mesh,
        auth_token=token,
        enable_lan_discovery=(host == "0.0.0.0"),
        advertise_port=port,
        backend_engine=engine if engine in {"auto", "llama", "mlx"} else "auto",
        allow_code_exec=allow_code_exec,
        rpc_workers=rpc,
        external_servers=external,
        external_pause_file=external_pause,
        external_wait_s=external_wait,
        gpu_neighbors=gpu_neighbor,
        chat_priority=chat_priority,
        allow_blender=allow_blender,
        agent_model=agent_model,
        image_worker=image_worker,
        image_worker_token=os.environ.get("LOCALMESH_IMAGE_WORKER_TOKEN") or None,
        speech_url=speech_url,
        speech_api_key=os.environ.get("LOCALMESH_SPEECH_KEY") or None,
        speech_voice=speech_voice,
        gpu_governor=gpu_governor,
        gpu_llm_stop_cmd=os.environ.get("LOCALMESH_GPU_LLM_STOP_CMD") or None,
        gpu_llm_start_cmd=os.environ.get("LOCALMESH_GPU_LLM_START_CMD") or None,
        gpu_ollama=[u.strip() for u in os.environ.get("LOCALMESH_GPU_OLLAMA", "").split(",") if u.strip()] or None,
        video_python=os.environ.get("LOCALMESH_VIDEO_PYTHON") or None,
        video_model=os.environ.get("LOCALMESH_VIDEO_MODEL") or None,
        music_python=os.environ.get("LOCALMESH_MUSIC_PYTHON") or None,
        music_dir=os.environ.get("LOCALMESH_MUSIC_DIR") or None,
        music_model=os.environ.get("LOCALMESH_MUSIC_MODEL") or None,
        gpu_lock_path=os.environ.get("LOCALMESH_GPU_LOCK") or None,
        gpu_alt=os.environ.get("LOCALMESH_GPU_ALT") or None,
        gpu_alt_cmd=os.environ.get("LOCALMESH_GPU_ALT_CMD") or None,
        gpu_alts=[(os.environ[f"LOCALMESH_GPU_ALT_{n}"], os.environ[f"LOCALMESH_GPU_ALT_{n}_CMD"]) for n in range(2, 6)
                  if os.environ.get(f"LOCALMESH_GPU_ALT_{n}") and os.environ.get(f"LOCALMESH_GPU_ALT_{n}_CMD")] or None,
    )
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command(name="update")
def update_cmd(
    check: bool = typer.Option(False, "--check", help="Only check for updates without modifying files."),
    channel: Optional[str] = typer.Option(
        None, "--channel", help="Git checkouts only: main follows every commit (developer use). Default: GitHub releases."
    ),
) -> None:
    """Update LocalMesh to the newest GitHub release (the one update channel), the right way for this install."""
    _INSTALL_LABELS = {"git": "git checkout", "bundle": "desktop bundle", "pip": "pip package", "docker": "Docker image"}
    status = check_app_update(channel=channel)
    console.print(f"[dim]LocalMesh {status.installed_version} · {_INSTALL_LABELS.get(status.install_type, status.install_type)}"
                  f" · channel {status.channel}[/dim]")
    if check:
        if status.update_available:
            how = "Run [cyan]localmesh update[/cyan] to install." if status.can_self_update else status.instructions
            console.print(f"[bold yellow]{status.message}[/bold yellow]\n{how}")
        else:
            console.print(f"[green]{status.message}[/green]")
        return

    if not status.can_self_update:
        console.print(f"[yellow]{status.message}[/yellow]")
        if status.instructions and status.instructions not in status.message:
            console.print(status.instructions)
        raise typer.Exit(code=0 if not status.update_available and status.install_type != "git" else 1)

    if not status.update_available and status.latest_commit:
        console.print(f"[green]{status.message}[/green]")
        return

    console.print(f"[cyan]Updating LocalMesh ({status.installed_commit} -> {status.latest_version or status.latest_commit or 'latest'})...[/cyan]")
    res = apply_app_update(channel=channel)
    if res.updated:
        console.print(f"[bold green]{res.message}[/bold green]")
    elif res.refused or "Could not" in res.message:
        console.print(f"[bold red]{res.message}[/bold red]")
        raise typer.Exit(code=1)
    else:
        console.print(f"[green]{res.message}[/green]")


@app.command(name="rpc-worker")
def rpc_worker_cmd(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind address for llama.cpp rpc-server (use trusted wired LAN only)."),
    port: int = typer.Option(50052, "--port", help="TCP port for llama.cpp rpc-server."),
    mem_mb: Optional[int] = typer.Option(None, "--mem-mb", help="Optional VRAM/RAM cap in MiB exposed to remote coordinator."),
    bin_dir: Optional[Path] = typer.Option(None, "--bin-dir", help="Directory containing rpc-server binary."),
) -> None:
    """Expose this machine's GPU/VRAM as a llama.cpp RPC worker for wired LAN VRAM pooling."""
    import subprocess

    rpc_bin = find_rpc_server(bin_dir)
    if rpc_bin is None:
        console.print(
            "[bold red]rpc-server binary not found.[/bold red]\n"
            "Prebuilt llama.cpp releases may not bundle [cyan]rpc-server[/cyan] with GGML_RPC=ON.\n"
            "Build llama.cpp with [cyan]-DGGML_RPC=ON[/cyan] and place [cyan]rpc-server[/cyan] in "
            f"[cyan]{bin_dir or default_bin_dir()}[/cyan] (or in your PATH)."
        )
        raise typer.Exit(code=1)

    console.print(
        Panel.fit(
            f"[bold green]LocalMesh LAN VRAM Worker (llama.cpp RPC)[/bold green]\n"
            f"[bold]Binary:[/bold] {rpc_bin}\n"
            f"[bold]Listening:[/bold] {host}:{port}\n"
            f"[bold yellow]Security Note:[/bold yellow] rpc-server has no built-in authentication. "
            "Run ONLY on a trusted wired home LAN (never on public Wi-Fi).\n"
            f"Connect from your primary node with: [cyan]localmesh serve --real --rpc <THIS_LAN_IP>:{port}[/cyan]",
            title="LAN VRAM Pooling",
        )
    )
    cmd = [str(rpc_bin), "-H", host, "-p", str(port)]
    if mem_mb is not None and mem_mb > 0:
        cmd.extend(["-m", str(mem_mb)])
    try:
        raise typer.Exit(code=subprocess.call(cmd, cwd=str(rpc_bin.parent)))
    except KeyboardInterrupt:
        raise typer.Exit(code=0)


@app.command(name="app")
def desktop_app_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address (use 0.0.0.0 to share on LAN/Tailscale)."),
    port: int = typer.Option(8000, "--port", help="Preferred HTTP port (falls back to a free port if busy)."),
    mock: bool = typer.Option(False, "--mock/--real", help="Use real GGUF inference (--real) or MockBackend (--mock)."),
    tier: Optional[int] = typer.Option(None, "--tier", help="Simulate a hardware tier (0, 1, 2, 3)."),
    peer: Optional[list[str]] = typer.Option(None, "--peer", help="Remote LocalMesh peer URL over Tailscale/LAN."),
    token: Optional[str] = typer.Option(None, "--token", envvar="LOCALMESH_TOKEN", help="Optional Bearer token."),
    no_auth: bool = typer.Option(False, "--no-auth", help=_NO_AUTH_HELP),
) -> None:
    """Launch LocalMesh in 1-click desktop mode (starts server and opens your browser automatically)."""
    explicit_token = bool(token)
    token = resolve_access_token(host, token, allow_no_token=no_auth)
    _print_access(host, port, token, explicit_token)
    mesh = MeshCoordinator.from_peer_urls(peer) if peer else None
    console.print(f"[bold green]Launching LocalMesh Desktop App...[/bold green] (http://{host}:{port})")
    launch_desktop_app(
        host=host,
        port=port,
        mock=mock,
        override_tier=_parse_tier(tier),
        mesh=mesh,
        auth_token=token,
        open_browser=True,
    )


@app.command(name="mcp")
def mcp_stdio_cmd(
    mock: bool = typer.Option(False, "--mock/--real", help="Use real GGUF inference (--real) or MockBackend (--mock)."),
    tier: Optional[int] = typer.Option(None, "--tier", help="Simulate a hardware tier (0, 1, 2, 3)."),
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Directory containing local .gguf files."),
    speculative: bool = typer.Option(False, "--speculative/--no-speculative", help="Enable speculative decoding."),
    peer: Optional[list[str]] = typer.Option(None, "--peer", help="Remote LocalMesh peer URL over Tailscale/LAN."),
) -> None:
    """Start LocalMesh as a stdio MCP (Model Context Protocol) server for Claude Desktop, Cursor, or VS Code."""
    profile = HardwareProfiler.detect(override_tier=_parse_tier(tier))
    registry = ModelRegistry.load_default()
    backend = _build_backend(mock=mock, models_dir=models_dir, registry=registry, speculative=speculative)
    mesh = MeshCoordinator.from_peer_urls(peer) if peer else None
    with ModelPoolManager(backend, profile) as pool:
        pipeline = CollaborationPipeline(registry, profile, pool, mesh=mesh)
        server = LocalMeshMCPServer(pipeline=pipeline, profile=profile, pool=pool, mesh=mesh)
        server.serve_stdio()


@app.command(name="voice")
def voice_cmd(
    action: str = typer.Argument("list", help="list (installed voices) or install."),
    voices: Optional[list[str]] = typer.Argument(
        None, help="Piper voice names (e.g. it_IT-paola-medium en_GB-cori-high), or 'whisper' for local transcription."),
) -> None:
    """Local voices for the voice mode (Piper, on the CPU): `localmesh voice install it_IT-paola-medium`.

    Piper is installed in its own environment under ~/.localmesh/piper (it is GPL-3.0 and runs as a separate
    process). Voice names: https://huggingface.co/rhasspy/piper-voices

    `localmesh voice install whisper` adds Whisper large-v3-turbo (~/.localmesh/whisper, about 1.6 GB): this node
    then transcribes speech itself, more accurately than Whisper small on a speech server.
    """
    from localmesh.runtime.piper import PREFERRED, PiperError, PiperTTS
    from localmesh.runtime.whisper import LocalWhisper

    tts = PiperTTS()
    stt = LocalWhisper()
    if action == "install":
        if not voices:
            console.print(f"[yellow]Name the voices to install, e.g.: localmesh voice install {' '.join(PREFERRED.values())}[/yellow]")
            raise typer.Exit(code=1)
        for name in voices:
            try:
                say = lambda m: console.print(f"[cyan]{m}[/cyan]")  # noqa: E731
                path = stt.install(say=say) if name == "whisper" else tts.install(name, say=say)
            except (PiperError, subprocess.CalledProcessError, OSError) as exc:
                console.print(f"[bold red]{name}: {exc}[/bold red]")
                raise typer.Exit(code=1) from exc
            console.print(f"[green]Installed {name}[/green] ({path})")
        console.print("Restart LocalMesh to use them.")
        return
    if action != "list":
        console.print("[yellow]Use: localmesh voice list | localmesh voice install <voice>...[/yellow]")
        raise typer.Exit(code=1)
    installed = tts.voices()
    if not installed:
        console.print(f"No Piper voice installed. Try: [cyan]localmesh voice install {' '.join(PREFERRED.values())}[/cyan]")
    for name in installed:
        console.print(name)
    console.print(f"Transcription: {'Whisper large-v3-turbo (local)' if stt.installed() else 'the speech server (localmesh voice install whisper for a local one)'}")


@app.command(name="character-loops")
def character_loops_cmd(
    character: str = typer.Argument(..., help="Character id (a folder in ~/.localmesh/characters)."),
    url: str = typer.Option("http://127.0.0.1:8000", "--url", help="The node with the video model (GPU governor)."),
    token_file: Optional[Path] = typer.Option(None, "--token-file", help="Token for that node (default ~/.localmesh/token)."),
    variants: int = typer.Option(2, "--variants", min=1, max=5, help="Clips per expression (different seeds)."),
    expression: Optional[list[str]] = typer.Option(None, "--expression", help="Only these expressions (repeatable)."),
) -> None:
    """Render a character's expression loops (listen, think, smile, nod, surprised) on the GPU node."""
    from localmesh.character_loops import EXPRESSIONS, render_loops
    from localmesh.characters import characters_dir

    folder = characters_dir() / character
    if not (folder / "character.json").exists():
        console.print(f"[red]No character '{character}' in {characters_dir()}[/red]")
        raise typer.Exit(code=1)
    bad = [e for e in (expression or []) if e not in EXPRESSIONS]
    if bad:
        console.print(f"[red]Unknown expressions: {', '.join(bad)} (known: {', '.join(EXPRESSIONS)})[/red]")
        raise typer.Exit(code=1)
    path = token_file or Path.home() / ".localmesh" / "token"
    token = os.environ.get("LOCALMESH_TOKEN") or (path.read_text(encoding="utf-8").strip() if path.exists() else None)
    done = render_loops(folder, url, token, expressions=expression or None, variants=variants,
                        say=lambda m: console.print(m))
    console.print(f"[green]{len(done)} clips rendered into {folder / 'face' / 'loops'}[/green]")


@app.command(name="gpu-mcp")
def gpu_mcp_cmd(
    url: str = typer.Option("http://127.0.0.1:8000", "--url", help="The LocalMesh node whose GPU governor to use."),
    token_file: Optional[Path] = typer.Option(
        None, "--token-file", help="File with the owner token or an api-scope device token (default: LOCALMESH_TOKEN, "
        "then ~/.localmesh/token)."
    ),
) -> None:
    """Stdio MCP server with gpu_status / gpu_acquire / gpu_renew / gpu_release (leases on the node's GPU)."""
    from localmesh.mcp.gpu_server import GpuMCPServer

    token = os.environ.get("LOCALMESH_TOKEN") if token_file is None else None
    path = token_file or Path.home() / ".localmesh" / "token"
    if not token and path.exists():
        token = path.read_text(encoding="utf-8").strip()
    GpuMCPServer(url, token or None).serve_stdio()


@app.command(name="kb-add")
def kb_add_cmd(
    folder: Path = typer.Argument(..., help="Local folder to index into the persistent Knowledge Base."),
) -> None:
    """Recursively index a local folder (Markdown, PDF, Excel, code, CSV) into LocalMesh's FTS5 Knowledge Base."""
    kb = KnowledgeBase()
    stats = kb.index_folder(folder)
    console.print(
        f"[green]Indexed {stats['files_indexed']} files ({stats['chunks_indexed']} chunks)[/green] from {folder}"
    )


@app.command(name="kb-search")
def kb_search_cmd(
    query: str = typer.Argument(..., help="Search query across your indexed local folders."),
    top_k: int = typer.Option(5, "--top-k", help="Number of top BM25 excerpts to return."),
) -> None:
    """Search your persistent local Knowledge Base."""
    kb = KnowledgeBase()
    hits = kb.search(query, top_k=top_k)
    if not hits:
        console.print("[yellow]No matching excerpts found.[/yellow]")
        return
    for h in hits:
        console.print(Panel(h.content[:500], title=f"{h.source} (#{h.chunk_index}, score {h.score})", border_style="cyan"))


@app.command(name="bench-models")
def bench_models_cmd(
    models: Optional[str] = typer.Option(None, "--models", help="Comma-separated catalog ids. Default: every downloaded text model."),
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Directory containing local .gguf files."),
    bin_dir: Optional[Path] = typer.Option(None, "--bin-dir", help="Directory containing llama-server."),
    speculative: bool = typer.Option(True, "--speculative/--no-speculative", help="Use MTP / draft decoding as `serve --speculative` does."),
    external: Optional[list[str]] = typer.Option(None, "--external", envvar="LOCALMESH_EXTERNAL", help="MODEL=URL, as for `serve`."),
) -> None:
    """Measure each model on this machine: code tasks with real tests, writing and reading speed.

    Loads the models itself, so stop `localmesh serve` first (or use the "Measure models" button of a
    running server, which queues the measurement with normal requests)."""
    from localmesh.benchmark.keys import BenchKeys
    from localmesh.benchmark.model_bench import BenchStore, bench_candidates, bench_model
    from localmesh.runtime.downloader import default_bin_dir, default_models_dir
    from localmesh.runtime.external import external_for, parse_external_specs
    from localmesh.runtime.local_import import model_files_present

    registry = ModelRegistry.load_default()
    profile = HardwareProfiler.detect()
    mdir = models_dir or default_models_dir()
    ext = parse_external_specs(external or [], registry)
    if ext:
        registry.served_externally = lambda m: external_for(m, ext) is not None
    backend = LlamaServerBackend(models_dir=mdir, bin_dir=bin_dir or default_bin_dir(), registry=registry,
                                 enable_speculative=speculative, external_servers=ext)
    wanted = [m.strip() for m in models.split(",") if m.strip()] if models else None
    todo = bench_candidates(
        registry, lambda m: external_for(m, ext) is not None or model_files_present(mdir, m), model_ids=wanted
    )
    if not todo:
        console.print("[yellow]No downloaded or externally served model to measure.[/yellow]")
        raise typer.Exit(code=1)
    store = BenchStore()
    store.keys = BenchKeys(models_dir=mdir, bin_dir=bin_dir or default_bin_dir(), external=ext,
                           cache_path=store.path.parent / "weights_ids.json")
    table = Table(title="Model benchmark on this machine")
    for col in ("Model", "Code tasks", "Write tok/s", "First token ms", "Read tok/s", "Found the fact", "Load s",
                "Measured on", "Notes"):
        table.add_column(col)
    with ModelPoolManager(backend, profile) as pool:
        for model in todo:
            console.print(f"Measuring [cyan]{model.id}[/cyan] ...")
            console.print("  weights id (hashed once, then cached)", style="dim")
            key = store.key_for(model, compute=True)
            res = bench_model(pool, model, key=key, on_progress=lambda text: console.print(f"  {text}", style="dim"))
            store.save(res)
            pool.unload_all()
            table.add_row(
                model.id, f"{res.tasks_passed}/{res.tasks_total}", f"{res.write_tok_s:g}", f"{res.ttft_ms:g}",
                f"{res.read_tok_s:g}", {True: "yes", False: "no", None: "-"}[res.needle_ok], f"{res.load_ms / 1000:.1f}",
                (f"{key.weights_id.removeprefix('parts:')[:12]} · {key.engine_id} · test v{key.test_version}"
                 if key is not None else "-"),
                res.error or (("failed: " + ", ".join(res.failed_tasks)) if res.failed_tasks else res.settings),
            )
    backend.close()
    console.print(table)
    console.print(f"Saved to {store.path}")


@app.command(name="stats")
def stats_cmd(
    hours: float = typer.Option(24.0, "--hours", help="Look back this many hours (up to 90 days are kept)."),
) -> None:
    """Show per-model speed, waits, errors and notices recorded by `localmesh serve`."""
    from localmesh.storage.metrics import MetricsStore

    store = MetricsStore()
    data = store.summary(hours=hours)
    for a in store.speed_alerts():
        console.print(f"[bold red]Slower after an engine update:[/bold red] {a['model_id']} ({a['source']}) "
                      f"{a['tps_before']:g} -> {a['tps_after']:g} tok/s (-{a['drop_pct']}%), "
                      f"{a['engine_before']} -> {a['engine_after']} since {a['since']}")
    if not data["generations"]:
        console.print(f"No generations recorded in the last {hours:g} h.")
        return
    table = Table(title=f"LocalMesh generations, last {hours:g} h ({data['generations']})")
    for col in ("Model", "Where", "Runs", "Errors", "tok/s (median)", "First token ms", "Queue ms", "Load ms"):
        table.add_column(col)
    for m in data["models"]:
        if m["source"] == "notice":
            continue
        table.add_row(m["model_id"], m["source"], str(m["generations"]), str(m["errors"]),
                      f"{m['tokens_per_second_median']:g}", f"{m['ttft_ms_median']:g}",
                      f"{m['wait_ms_median']:g}", f"{m['load_ms_median']:g}")
    console.print(table)
    for pr in data["problems"][-10:]:
        console.print(f"[yellow]{pr['ts']}[/yellow] {pr['model_id']}: {pr['error'] or pr['notice']}")


@app.command(name="launch", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def launch_cmd(
    ctx: typer.Context,
    agent: str = typer.Argument(..., help="claude | codex | opencode | pi"),
    url: str = typer.Option("http://127.0.0.1:8000", "--url", envvar="LOCALMESH_URL", help="The LocalMesh node."),
    token: Optional[str] = typer.Option(None, "--token", help="Access token (default: LOCALMESH_TOKEN, or this "
                                        "machine's token for a local URL). Prefer a device token with --scope api."),
    model: str = typer.Option("qwen4-35b-a3b", "--model", help="A model id from the node's /v1/models."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the command and environment (token hidden), do not start."),
) -> None:
    """Start a coding agent (Claude Code, Codex, OpenCode, Pi) against a LocalMesh node, configured for it.
    Arguments after the agent's name go to the agent, e.g. `localmesh launch claude -- -p "fix the tests"`."""
    from localmesh.launch import LaunchError, launch

    try:
        raise typer.Exit(launch(agent, url=url, token=token, model=model, extra=list(ctx.args), dry_run=dry_run))
    except LaunchError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc


@app.command(name="link")
def link_cmd(
    port: int = typer.Option(8000, "--port", help="The port LocalMesh listens on."),
) -> None:
    """Print the one-tap login link of this node (with its access token). Run it in a terminal: services do not
    print the token in their logs."""
    token = (os.environ.get("LOCALMESH_TOKEN") or "").strip()
    if not token:
        try:
            token = default_token_path().read_text(encoding="utf-8").strip()
        except OSError:
            token = ""
    if not token:
        console.print("This node has no access token (it listens on this machine only, or runs with --no-auth).")
        raise typer.Exit(1)
    console.print(f"Open on phone/other PCs: [cyan]http://<this-machine-ip-or-tailscale-name>:{port}/?token={token}[/cyan]",
                  soft_wrap=True)
    console.print("Better: give each device its own revocable token with `localmesh devices add \"Phone\"`.")


@app.command(name="devices")
def devices_cmd(
    action: str = typer.Argument("list", help="list | add | scope | revoke"),
    value: Optional[str] = typer.Argument(None, help="add: the device name; scope/revoke: its id (from list)"),
    scope: str = typer.Option("full", "--scope", help="full (a phone or laptop: everything but devices, pairing, "
                              "peers and updates) | api (only /v1 and /flux, for an app such as a game) | peer"),
) -> None:
    """One access token per device: list them, add one (the token is shown once), change its scope or revoke it.
    Changes apply to a running server at once (it re-reads ~/.localmesh/devices.json)."""
    from localmesh.devices import DeviceTokens

    store = DeviceTokens()
    if action == "list":
        devices = store.list()
        if not devices:
            console.print("No device tokens yet. Add one with: localmesh devices add \"Phone\"")
            return
        table = Table(title="Device tokens")
        for col in ("Id", "Name", "Scope", "Created", "Last used"):
            table.add_column(col)
        for d in devices:
            table.add_row(d["id"], d["name"], d.get("scope", "full"), d["created"], d.get("last_used") or "never")
        console.print(table)
    elif action == "add":
        if not value:
            raise typer.BadParameter("Give the device a name: localmesh devices add \"Phone\"")
        try:
            device, token = store.add(value, scope)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        console.print(f"Added [bold]{device['name']}[/bold] (id {device['id']}). Its token, shown only now:")
        print(token)
    elif action == "scope":
        try:
            ok = bool(value) and store.set_scope(value, scope)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if not ok:
            raise typer.BadParameter("Give the id of an existing device (see: localmesh devices list).")
        console.print(f"{value} now has scope {scope}.")
    elif action == "revoke":
        if not value or not store.revoke(value):
            raise typer.BadParameter("Give the id of an existing device (see: localmesh devices list).")
        console.print(f"Revoked {value}: that token no longer works.")
    else:
        raise typer.BadParameter("Use list, add, scope or revoke.")


@app.command(name="verify-models")
def verify_models_cmd(
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Directory containing local .gguf files."),
) -> None:
    """Hash downloaded models once and flag copies that are older than the tested upload."""
    from localmesh.runtime.gguf_meta import compute_sha256, known_sha256, write_sha256_sidecar
    from localmesh.runtime.local_import import resolve_model_file

    target = models_dir or default_models_dir()
    registry = ModelRegistry.load_default()
    seen: set[str] = set()
    outdated = 0
    for spec in registry.models:
        if not spec.sha256 or spec.filename in seen:
            continue
        seen.add(spec.filename)
        path = resolve_model_file(target, spec.filename)
        if not path.exists():
            continue
        digest = known_sha256(path)
        if digest is None:
            console.print(f"Hashing {spec.filename} ({path.stat().st_size / 1e9:.1f} GB)...")
            digest = compute_sha256(path)
            if path.parent.resolve() == target.resolve():
                write_sha256_sidecar(path, digest)
        if digest == spec.sha256.lower():
            console.print(f"[green]OK[/green] {spec.filename}")
        else:
            outdated += 1
            console.print(
                f"[yellow]OUTDATED[/yellow] {spec.filename}: {digest[:12]}… is not the tested upload "
                f"{spec.sha256[:12]}… — delete it and download again (or `localmesh import-local`)."
            )
    if outdated:
        raise typer.Exit(code=1)


@app.command(name="import-local")
def import_local_cmd(
    extra_dir: Optional[list[Path]] = typer.Option(
        None, "--dir", help="Extra folder to scan for .gguf files (repeatable), e.g. a manual llama.cpp download."
    ),
) -> None:
    """Discover and zero-copy link existing GGUF models from Ollama, LM Studio, and HuggingFace cache."""
    from localmesh.runtime.local_import import discover_and_link_local_models

    registry = ModelRegistry.load_default()
    report = discover_and_link_local_models(registry, extra_dirs=list(extra_dir or []))
    if report["linked_count"] > 0:
        for item in report["linked"]:
            console.print(
                f"[green]Linked[/green] {item['filename']} ({item['size_gb']} GB) "
                f"from [cyan]{item['source']}[/cyan] ({item['source_label']}) via {item['link_mode']}"
            )
        console.print(f"[bold green]Saved {report['saved_gb']} GB of disk space and bandwidth![/bold green]")
    else:
        console.print("[yellow]No new matching local GGUFs found in Ollama / LM Studio / HuggingFace cache.[/yellow]")


@app.command()
def tray(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (use 0.0.0.0 for LAN / Tailscale)."),
    port: int = typer.Option(8000, "--port", help="HTTP port."),
    real: bool = typer.Option(True, "--real/--mock", help="Run with real llama-server GGUF backend."),
    speculative: bool = typer.Option(True, "--speculative/--no-speculative", help="Enable speculative decoding."),
    tier: Optional[int] = typer.Option(None, "--tier", min=0, max=3, help="Override hardware tier (0-3)."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Start in tray without opening a browser window."),
    token: Optional[str] = typer.Option(None, "--token", envvar="LOCALMESH_TOKEN", help="Optional Bearer token."),
    no_auth: bool = typer.Option(False, "--no-auth", help=_NO_AUTH_HELP),
) -> None:
    """Launch LocalMesh in the desktop System Tray (Windows, macOS, Linux)."""
    from localmesh.logs import setup_logging
    from localmesh.tray import run_tray_app

    setup_logging()
    explicit_token = bool(token)
    token = resolve_access_token(host, token, allow_no_token=no_auth)
    _print_access(host, port, token, explicit_token)

    try:
        run_tray_app(
            host=host,
            port=port,
            real=real,
            speculative=speculative,
            override_tier=tier,
            open_on_start=not no_browser,
            auth_token=token,
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
