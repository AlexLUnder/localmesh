"""Sequential multi-specialist collaboration pipeline with Context Handoff."""

from __future__ import annotations

import json
import re
import threading
from typing import TYPE_CHECKING, Callable, Optional

from pydantic import BaseModel

from localmesh.hardware.profiler import HardwareProfile
from localmesh.orchestrator.handoff import HandoffPacket, StepResult, extract_best_html_block, extract_best_python_block
from localmesh.orchestrator.router import RoutePlan, TaskRouter, detect_3d_intent, detect_diagram_intent, _kw
from localmesh.registry.catalog import ModelRegistry, ModelSpec, SpecialistRole
from localmesh.runtime.code_exec import execute_python_in_tempdir, validate_html_js
from localmesh.runtime.pool import ModelPoolManager, PoolStats

if TYPE_CHECKING:
    from localmesh.mcp.client import MCPClientManager
    from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer


_MCP_CALL_RE = re.compile(r"<mcp_call>\s*(\{.*?\})\s*</mcp_call>", re.DOTALL | re.IGNORECASE)


class PipelineRunResult(BaseModel):
    """Complete output and telemetry of a multi-specialist LocalMesh run."""

    goal: str
    plan: RoutePlan
    steps: list[StepResult]
    final_answer: str
    handoff: HandoffPacket
    pool_stats: PoolStats
    total_generation_time_ms: float
    total_swap_time_ms: float


class StepRoute:
    """One step of a route: `peer` (None = this node, with `local_model`), the reason code, or a refusal."""

    __slots__ = ("role", "peer", "reason", "refusal", "local_model")

    def __init__(self, *, role: SpecialistRole, peer: Optional[MeshPeer] = None, reason: str = "",
                 refusal: Optional[str] = None, local_model: Optional[ModelSpec] = None) -> None:
        self.role = role
        self.peer = peer
        self.reason = reason
        self.refusal = refusal
        self.local_model = local_model


class RoutePreview:
    """Where a request would run: its steps in order, or the refusal a send would get."""

    def __init__(self, *, steps: list[StepRoute], refusal: Optional[str] = None, estimated_plan: bool = False) -> None:
        self.steps = steps
        self.refusal = refusal
        #: the specialists were guessed by the keyword router (the router model picks them at send time)
        self.estimated_plan = estimated_plan


StepStartCallback = Callable[[int, int, SpecialistRole, str], None]
StepDoneCallback = Callable[[int, int, StepResult], None]
#: a whole game is ~25-30K chars: the fix prompt carries the complete file, not a prefix the model must guess past
_FIX_HTML_MAX_CHARS = 60000
#: fix rounds for a web app that fails its checks (each: full rewrite + re-test)
_FIX_HTML_ATTEMPTS = 2


def _short_error(err: str) -> str:
    """One-line summary of a check error for the user (validate_html_js puts it on the first line)."""
    return err.strip().splitlines()[0][:200] if err and err.strip() else "error"
#: (role, cancel_event, notify) -> None: blocks while the external server for that role is paused (GPU turn)
ExternalWaiter = Callable[[SpecialistRole, Optional[threading.Event], Callable[[str], None]], None]
StepTokenCallback = Callable[[int, int, SpecialistRole, str], None]


# Libraries a user may name explicitly. Without one, web apps stay dependency-free (they then also work
# offline). With one, the coder must use it: asked for "Three.js" while told "zero CDN dependencies", Qwen4
# hand-wrote raw WebGL and crashed (only the HUD showed). Versions are pinned; the canvas iframe can load them.
_WEB_LIBRARIES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("three.js", "threejs", "three js"),
        'Three.js via `<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js",'
        '"three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>` and `<script type="module">import * as THREE from '
        "'three';` (never `THREE` as a global).",
    ),
    (("phaser",), 'Phaser via `<script src="https://cdn.jsdelivr.net/npm/phaser@3.80.1/dist/phaser.min.js"></script>`.'),
    (("p5.js", "p5js", "p5 "), 'p5.js via `<script src="https://cdn.jsdelivr.net/npm/p5@1.9.4/lib/p5.min.js"></script>`.'),
    (("chart.js", "chartjs"), 'Chart.js via `<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>`.'),
    (("d3.js", "d3js", " d3 "), 'D3 via `<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>`.'),
    (("tone.js", "tonejs"), 'Tone.js via `<script src="https://cdn.jsdelivr.net/npm/tone@14.7.77/build/Tone.js"></script>`.'),
    (("matter.js", "matter-js", "matterjs"), 'Matter.js via `<script src="https://cdn.jsdelivr.net/npm/matter-js@0.19.0/build/matter.min.js"></script>`.'),
    (("gsap",), 'GSAP via `<script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>`.'),
)


def requested_web_libraries(text: str) -> list[str]:
    """Load instructions for the JS libraries the user explicitly named (empty: keep the app dependency-free)."""
    t = f" {(text or '').lower()} "
    return [how for names, how in _WEB_LIBRARIES if any(n in t for n in names)]


def _continuation_prompt(prompt: str, partial: str) -> str:
    """Ask a model to finish an answer another node started (the user has already seen the start)."""
    return (
        f"{prompt}\n\n---\nThe beginning of your answer was already written and shown to the user; it was cut "
        "off at the end below. Continue it exactly where it stops, mid-sentence or mid-code if needed. Do not "
        "repeat any of it, do not restart, and do not comment on the interruption.\n\n"
        f"<answer_so_far>\n{partial}\n</answer_so_far>"
    )


def _joined(result: StepResult, partial: str, failure: Optional[tuple[str, Exception]]) -> StepResult:
    """A peer's continuation joined to the part a failed peer had already streamed."""
    full = partial + result.output
    notice = f"{failure[0]} stopped mid-answer; {result.model_id.split('/')[0]} continued it." if failure else None
    return result.model_copy(update={"output": full, "compressed_summary": HandoffPacket.compress_text(full),
                                     "notice": notice})


def _peer_failure_notice(failure: tuple[str, Exception], local_model_id: str, *, continued: bool = False) -> str:
    """Tell the user that a step meant for a mesh peer ran here instead, and why (never silently)."""
    import httpx

    peer, exc = failure
    if continued:
        return f"{peer} stopped mid-answer, so this device continued it with {local_model_id}."
    status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
    if status in (401, 403):
        return (
            f"{peer} rejected the request (invalid token), so this step ran on this device with {local_model_id}. "
            f"Pair this device with {peer} again (Mesh, PIN)."
        )
    reason = f"HTTP {status}" if status else type(exc).__name__
    return f"{peer} did not answer ({reason}), so this step ran on this device with {local_model_id}."


def _discard_token(_token: str) -> None:
    """Token sink for intermediate steps that are streamed but not displayed."""


_INCOMPLETE_APP_NOTICE = "The app is incomplete: the answer stopped before the end of the file. Press Regenerate."


def _peer_max_tokens(mesh, peer, local_max: int) -> int:
    """A step sent to a mesh peer may be as long as the PEER writes (gpu-node's Qwen4: 32K), not this node's own,
    smaller limit: a game asked from a small node was cut off mid-file at the small node's reply size."""
    try:
        peer_max = mesh.cached_health(peer).max_output_tokens
    except Exception:
        peer_max = None
    return max(local_max, int(peer_max)) if peer_max else local_max


class CollaborationPipeline:
    """Executes an ordered chain of specialized local models passing compact HandoffPackets."""

    def __init__(
        self,
        registry: ModelRegistry,
        profile: HardwareProfile,
        pool: ModelPoolManager,
        router: Optional[TaskRouter] = None,
        mesh: Optional[MeshCoordinator] = None,
        mcp_client: Optional[MCPClientManager] = None,
        allow_code_exec: bool = False,
        external_waiter: Optional[ExternalWaiter] = None,
        html_smoke_test: Optional[Callable[[str], Optional[str]]] = None,
        metrics_hook: Optional[Callable[..., None]] = None,
    ) -> None:
        #: storage.metrics.MetricsStore.record
        self.metrics_hook = metrics_hook
        self.registry = registry
        self.external_waiter = external_waiter
        #: runs a generated web app briefly and returns its error (runtime.html_smoke.smoke_test_html), or None
        self.html_smoke_test = html_smoke_test
        self.profile = profile
        self.pool = pool
        self.router = router or TaskRouter(registry=registry, profile=profile, pool=pool)
        self.mesh = mesh
        self.mcp_client = mcp_client
        self.allow_code_exec = allow_code_exec

    def _mcp_tools_hint(self) -> str:
        if self.mcp_client is None or not self.mcp_client.servers:
            return ""
        tools = self.mcp_client.list_tools()
        if not tools:
            return ""
        lines = [
            "AVAILABLE EXTERNAL MCP TOOLS (optional — only call when needed by outputting "
            '<mcp_call>{"server": "<server>", "tool": "<tool>", "arguments": {...}}</mcp_call>):'
        ]
        for t in tools[:12]:
            desc = (t.description or "").strip()[:120]
            lines.append(f"  - {t.server}/{t.name}: {desc}")
        return "\n".join(lines)

    def _execute_mcp_calls(self, text: str, handoff: HandoffPacket) -> None:
        if self.mcp_client is None:
            return
        for raw_json in _MCP_CALL_RE.findall(text)[:3]:
            try:
                call = json.loads(raw_json)
                srv = str(call.get("server") or "").strip()
                tool = str(call.get("tool") or "").strip()
                args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
                if not srv or not tool:
                    continue
                res = self.mcp_client.call_tool(srv, tool, args)
                content_blocks = res.get("content") or []
                rendered = "\n".join(
                    str(b.get("text", "")) for b in content_blocks if isinstance(b, dict) and b.get("text")
                ).strip() or json.dumps(res, ensure_ascii=False)
                handoff.artifacts[f"mcp::{srv}/{tool}"] = rendered
                handoff.compressed_context = (
                    f"{handoff.compressed_context}\n- [mcp:{srv}/{tool}]: {rendered[:500]}"
                ).strip()
            except Exception as exc:
                handoff.artifacts["mcp_error"] = str(exc)

    # -- routing: one set of functions for the scheduler (run) and the route preview ------------------------
    def plan_steps(
        self,
        user_request: str,
        *,
        routing_prompt: Optional[str] = None,
        has_images: bool = False,
        use_router_model: bool = True,
        explicit_roles: Optional[list[SpecialistRole]] = None,
    ) -> RoutePlan:
        """The specialists a request goes through, in order (what `run` executes and the preview shows)."""
        if explicit_roles:
            return RoutePlan(
                steps=explicit_roles,
                rationale="Explicitly specified specialist sequence.",
                used_router_model=False,
            )
        if has_images:
            return RoutePlan(
                steps=[SpecialistRole.VISION],
                rationale="Image attached; routing directly to the multimodal Vision specialist.",
                used_router_model=False,
            )
        return self.router.plan(routing_prompt or user_request, use_model=use_router_model)

    def route_step(self, role: SpecialistRole, *, exclude: Optional[set[str]] = None,
                   preferred: Optional[str] = None) -> StepRoute:
        """Where one step runs: a mesh peer, or this node (`peer` None), or a refusal for a forced peer that cannot
        be used. `run` and `preview_route` both call this, so the preview is the scheduler's own decision."""
        if self.mesh is None:
            return StepRoute(role=role, peer=None, reason="single_node")
        decision = self.mesh.decide_peer(role, int(self.profile.tier), exclude=exclude, preferred=preferred)
        return StepRoute(role=role, peer=decision.peer, reason=decision.reason, refusal=decision.refusal)

    def local_model_for(self, role: SpecialistRole) -> ModelSpec:
        """The model this node uses for a step it runs itself."""
        return self.registry.select_best_model(role, self.profile, prefer_available=True)

    def preview_route(
        self,
        user_request: str,
        *,
        routing_prompt: Optional[str] = None,
        has_images: bool = False,
        use_router_model: bool = False,
        explicit_roles: Optional[list[SpecialistRole]] = None,
        preferred: Optional[str] = None,
    ) -> RoutePreview:
        """Where a request would run, without running it. With the router model on, the specialists come from the
        keyword router (asking the model would cost a generation); the node decision is the scheduler's own."""
        plan = self.plan_steps(user_request, routing_prompt=routing_prompt, has_images=has_images,
                               use_router_model=False, explicit_roles=explicit_roles)
        steps: list[StepRoute] = []
        for role in plan.steps:
            route = self.route_step(role, preferred=preferred)
            if route.refusal:
                return RoutePreview(steps=[route], refusal=route.refusal,
                                    estimated_plan=bool(use_router_model and not explicit_roles and not has_images))
            if route.peer is None:
                try:
                    route.local_model = self.local_model_for(role)
                except (RuntimeError, ValueError):
                    route.local_model = None
            steps.append(route)
        return RoutePreview(steps=steps, estimated_plan=bool(use_router_model and not explicit_roles and not has_images))

    def run(
        self,
        user_request: str,
        *,
        routing_prompt: Optional[str] = None,
        attached_files: Optional[dict[str, str]] = None,
        attached_images: Optional[list[str]] = None,
        execute_coder_python: Optional[bool] = None,
        use_router_model: bool = True,
        explicit_roles: Optional[list[SpecialistRole]] = None,
        token_budget: int = 600,
        max_tokens: int = 1024,
        think_mode: str = "fast",
        cancel_event: Optional[threading.Event] = None,
        on_step_start: Optional[StepStartCallback] = None,
        on_step_done: Optional[StepDoneCallback] = None,
        on_token: Optional[StepTokenCallback] = None,
        on_plan: Optional[Callable[[RoutePlan], None]] = None,
        on_last_generated: Optional[Callable[[], None]] = None,
    ) -> PipelineRunResult:
        """Route, execute specialists sequentially with hot-swapping, and return the result. `on_plan` hears the
        steps before the first one runs (e.g. the chat's own model cannot do one of them); `on_last_generated`
        runs once the last step's text exists, before tests, fixes and tools (e.g. the run's GPU lease ends)."""
        plan = self.plan_steps(user_request, routing_prompt=routing_prompt, has_images=bool(attached_images),
                               use_router_model=use_router_model, explicit_roles=explicit_roles)

        if on_plan is not None:
            on_plan(plan)
        handoff = HandoffPacket(original_goal=user_request, token_budget=token_budget)
        total_steps = len(plan.steps)
        mcp_hint = self._mcp_tools_hint()
        wants_chart = _kw((routing_prompt or user_request).lower(), (
                "grafico",
                "grafici",
                "plot",
                "chart",
                "graph",
                "draw",
                "disegna",
                "istogramma",
                "histogram",
                "bar chart",
                "barre",
                "scatter",
                "visualize",
            )
        )
        wants_3d_model = detect_3d_intent(routing_prompt or user_request)
        wants_diagram = detect_diagram_intent(routing_prompt or user_request)
        # "Disegna un modello 3D in Blender" / "disegna un diagramma" also match the chart verbs ("disegna",
        # "draw"): a 3D model or a diagram is never a matplotlib chart, otherwise the coder gets two
        # contradictory REQUIRED instructions and writes a hybrid script Blender cannot run.
        if wants_3d_model or wants_diagram:
            wants_chart = False
        wants_web_app = not wants_3d_model and not wants_diagram and _kw((routing_prompt or user_request).lower(), (
                "html",
                "mini-app",
                "webapp",
                "web app",
                "game",
                "gioco",
                "playable",
                "giocabile",
                "interactive",
                "interattiv",
                "timer",
                "calculator",
                "calcolatrice",
                "dashboard",
                "widget",
                "snake",
                "tetris",
                "pong",
                "flappy",
                "breakout",
                "arcade",
            )
        )

        for idx, role in enumerate(plan.steps):
            if cancel_event is not None and cancel_event.is_set():
                break

            if (
                total_steps == 1
                and role == SpecialistRole.WRITER
                and not handoff.compressed_context
                and not handoff.artifacts
            ):
                # Avoid wrapping standalone writer prompts in a meta-template that small 1B-4B models may misread as setup instructions
                max_chars = token_budget * 4
                prompt = (
                    user_request
                    if len(user_request) <= max_chars
                    else user_request[: max_chars - 24] + "\n...[compressed context]"
                )
            else:
                render_packet = handoff
                if role == SpecialistRole.CODER and (wants_3d_model or wants_diagram or wants_web_app) and not attached_files:
                    # The generic coder instruction mentions matplotlib charts; for 3D / diagrams / web apps that
                    # only competes with the REQUIRED format appended below.
                    render_packet = handoff.model_copy(
                        update={"next_instruction": "Produce exactly what the user asked for, following the REQUIRED output format below."}
                    )
                prompt = render_packet.render_for_specialist(role)
            if role == SpecialistRole.CODER and (attached_files or wants_chart):
                file_hint = (
                    f"FILES AVAILABLE IN CURRENT DIRECTORY: {', '.join(attached_files.keys())}\n"
                    if attached_files
                    else ""
                )
                chart_hint = (
                    "REQUIRED: create the chart using `matplotlib.pyplot`, add clear labels/titles, and save it via `plt.savefig('chart.png', dpi=140, bbox_inches='tight')`.\n"
                    if wants_chart
                    else ""
                )
                prompt += (
                    f"\n\n{file_hint}{chart_hint}"
                    "Use ONLY the Python standard library (`csv`, `json`, `statistics`, `math`) and `matplotlib.pyplot` (DO NOT import pandas or seaborn). "
                    "Handle empty cells or non-numeric strings cleanly using try/except float. "
                    "Write ONE complete, immediately runnable ```python ... ``` block that prints exact computed results using print()."
                )
            elif role == SpecialistRole.CODER and wants_3d_model:
                prompt += (
                    "\n\nREQUIRED: write ONE complete, immediately runnable Blender Python (`bpy`) script inside a single ```python ... ``` code block "
                    "that starts with `import bpy`, clears the scene (`bpy.ops.wm.read_factory_settings(use_empty=True)`), and creates the requested 3D model "
                    "using clean primitive/mesh geometry and colored Principled BSDF materials. "
                    "Do NOT save or export files in the script (LocalMesh automatically runs Blender headless, exports `.glb`, and renders the interactive 3D Canvas preview)."
                )
            elif role == SpecialistRole.CODER and wants_diagram:
                prompt += (
                    "\n\nREQUIRED: output ONE clean, valid Mermaid diagram inside a single ```mermaid ... ``` code block "
                    "(e.g. `flowchart TD`, `sequenceDiagram`, `erDiagram`, `mindmap`, or `classDiagram`). "
                    "Use simple ASCII node IDs and double-quoted labels for any text containing parentheses, brackets, or punctuation."
                )
            elif role == SpecialistRole.CODER and wants_web_app:
                libs = requested_web_libraries(routing_prompt or user_request)
                deps_rule = (
                    "Load ONLY these libraries the user asked for, exactly as written (pinned CDN builds; no other external "
                    "dependencies): " + " ".join(libs) + " Do not reimplement them by hand. "
                    if libs
                    else "zero external CDN dependencies. "
                )
                prompt += (
                    "\n\nREQUIRED: build a complete, polished, immediately playable single-file HTML5 app inside ONE ```html ... ``` code block "
                    "starting with `<!DOCTYPE html>` and ending with `</html>`, with inline `<style>` and `<script>`, "
                    + deps_rule +
                    "For games/interactive Canvas apps: use `requestAnimationFrame` with clamped delta-time (`dt`), call `e.preventDefault()` on Arrow keys and Space, "
                    "include Start / Playing / Game Over states, particle/trail feedback, visible Score + Best Score, and a clickable Restart button. "
                    "Visual style: follow any style the user names; otherwise choose an art direction that fits the subject "
                    "(e.g. bright blocky voxels for a Minecraft-like game, colorful cartoon for a platformer, natural tones for a farm or nature theme). "
                    "Do not default to a neon/cyberpunk look unless the request calls for it."
                )
            if mcp_hint and role in {SpecialistRole.REASONER, SpecialistRole.CODER}:
                prompt += f"\n\n{mcp_hint}"
            step_max_tokens = (
                min(max_tokens, 512)
                if (role == SpecialistRole.REASONER and think_mode == "fast")
                else max_tokens
            )
            if role == SpecialistRole.REASONER and think_mode == "fast":
                prompt += "\n\nKeep your reasoning concise and directly actionable."
            step_result: Optional[StepResult] = None
            peer_failure: Optional[tuple[str, Exception]] = None

            # Try delegating heavy roles to a stronger online Tailscale/LAN mesh peer. A peer that stops
            # mid-answer is replaced by the next one (or this node) which continues from where it stopped.
            partial = ""
            used_peer = None  # the peer that answered this step: an app fix goes back to it
            if self.mesh is not None:
                from localmesh.mesh.coordinator import PeerStreamBroken

                tried: set[str] = set()
                for _attempt in range(3):
                    route = self.route_step(role, exclude=set(tried))
                    if route.refusal:
                        from localmesh.mesh.coordinator import ForcedPeerUnavailable

                        raise ForcedPeerUnavailable(route.refusal)
                    remote_peer = route.peer
                    if remote_peer is None or remote_peer.name in tried:
                        break
                    tried.add(remote_peer.name)
                    if on_step_start:
                        on_step_start(idx + 1, total_steps, role, f"{remote_peer.name}/{role.value}")
                    try:
                        remote_cb = None
                        if on_token is not None and idx == total_steps - 1:
                            remote_cb = lambda tok, _i=idx + 1, _t=total_steps, _r=role: on_token(_i, _t, _r, tok)
                        peer_max = _peer_max_tokens(self.mesh, remote_peer, max_tokens)
                        step_result = self.mesh.invoke_remote(
                            remote_peer,
                            role,
                            _continuation_prompt(prompt, partial) if partial else prompt,
                            max_tokens=peer_max,
                            on_token=remote_cb,
                            cancel_event=cancel_event,
                        )
                        if partial:
                            step_result = _joined(step_result, partial, peer_failure)
                        used_peer = remote_peer
                        break
                    except Exception as exc:
                        import sys as _sys

                        print(f"[LocalMesh Mesh] Remote peer '{remote_peer.name}' failed: {exc}", file=_sys.stderr)
                        self.mesh.invalidate_health(remote_peer.name)
                        if isinstance(exc, PeerStreamBroken):
                            partial += exc.partial
                        if self.mesh.preferred_node.lower() == remote_peer.name.lower() and not partial:
                            raise RuntimeError(f"Forced Mesh peer '{remote_peer.name}' failed: {exc}") from exc
                        step_result = None  # next peer, then this node
                        peer_failure = (remote_peer.name, exc)
                    if cancel_event is not None and cancel_event.is_set():
                        break

            ran_on_peer = step_result is not None
            if step_result is None:
                if self.external_waiter is not None:
                    # e.g. Qwen4 stopped for a FLUX image turn: wait for it rather than answer with a tiny model
                    _i = idx + 1
                    self.external_waiter(
                        role, cancel_event,
                        lambda label, _i=_i, _r=role: on_step_start and on_step_start(_i, total_steps, _r, label),
                    )
                    if cancel_event is not None and cancel_event.is_set():
                        break
                asked = model = self.local_model_for(role)
                # name the model that really answers (the chat's own model, the node's alternate); the pool gets the
                # one asked for, so a substitute that cannot load falls back to it (Auto)
                effective = getattr(self.pool, "effective_model", None)
                if effective is not None:
                    model = effective(model, bool(attached_images) and role == SpecialistRole.VISION)
                if on_step_start:
                    on_step_start(idx + 1, total_steps, role, model.id)

                # Every local step streams internally (even when only the last one is shown): the HTTP timeout
                # then applies between tokens instead of to the whole step, and Stop interrupts it immediately.
                step_token_cb = _discard_token
                if on_token is not None and idx == total_steps - 1:
                    step_num = idx + 1
                    step_role = role
                    step_token_cb = lambda tok, _i=step_num, _t=total_steps, _r=step_role: on_token(_i, _t, _r, tok)

                def _queued(ahead: int, _i=idx + 1, _r=role, _m=model.id) -> None:
                    # every slot of the model server is busy (another device or app): show the position
                    if on_step_start:
                        on_step_start(_i, total_steps, _r, f"{_m} · queued ({ahead} ahead)" if ahead else _m)

                gen, swap_ms = self.pool.generate(
                    asked,
                    asked.system_prompt,
                    _continuation_prompt(prompt, partial) if partial else prompt,
                    on_queue=_queued,
                    max_tokens=step_max_tokens,
                    on_token=step_token_cb,
                    cancel_event=cancel_event,
                    images=attached_images if role == SpecialistRole.VISION else None,
                )

                step_result = StepResult(
                    role=role,
                    model_id=gen.model_id or model.id,  # a fallback at load time (Auto) answered: say which
                    output=partial + gen.content,
                    compressed_summary=HandoffPacket.compress_text(partial + gen.content),
                    ttft_ms=gen.ttft_ms,
                    generation_time_ms=gen.total_time_ms,
                    swap_time_ms=swap_ms,
                    tokens_per_second=gen.tokens_per_second,
                    prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens,
                    notice=(_peer_failure_notice(peer_failure, model.id, continued=bool(partial))
                            if peer_failure else None),
                )

            if on_last_generated is not None and idx == total_steps - 1:
                on_last_generated()
            next_role = plan.steps[idx + 1] if (idx + 1) < total_steps else None
            handoff = handoff.record_step(step_result, next_role=next_role)
            if self.mcp_client is not None and "<mcp_call>" in step_result.output.lower():
                self._execute_mcp_calls(step_result.output, handoff)

            # HTML5/JS self-healing: syntax check (node --check per script type), then a short real run in headless
            # Chromium when available; on an error the coder fixes the COMPLETE file once and the fix is re-tested.
            if (
                role == SpecialistRole.CODER
                and wants_web_app
                and not (cancel_event is not None and cancel_event.is_set())
            ):
                html_block = extract_best_html_block(step_result.output)
                out_lower = step_result.output.lower()
                if not html_block and ("```html" in out_lower or "<!doctype html" in out_lower) and "</html>" not in out_lower:
                    # the answer stopped before the end of the file (reply limit, connection): say so instead of
                    # handing over a half game that cannot run
                    step_result = step_result.model_copy(update={"notice": "\n".join(filter(None, [
                        step_result.notice, _INCOMPLETE_APP_NOTICE]))})
                    handoff.completed_steps[-1] = step_result
                if html_block:
                    _i, _model_id = idx + 1, step_result.model_id

                    def _status(label: str, _i=_i, _r=role) -> None:
                        if on_step_start:
                            on_step_start(_i, total_steps, _r, label)

                    html_err = validate_html_js(html_block)
                    if html_err is None and self.html_smoke_test is not None:
                        _status(f"{_model_id} · testing the app")
                        html_err = self.html_smoke_test(html_block)
                    first_err = html_err
                    current_html, current_output = html_block, None
                    for _attempt in range(_FIX_HTML_ATTEMPTS):
                        if not html_err or (cancel_event is not None and cancel_event.is_set()):
                            break
                        _status(f"{_model_id} · fixing the app")
                        fix_html_prompt = (
                            f"{prompt}\n\n"
                            f"YOUR PREVIOUS HTML5/JS APP FAILED WITH THIS ERROR:\n{html_err}\n\n"
                            f"PREVIOUS HTML (complete):\n```html\n{current_html[:_FIX_HTML_MAX_CHARS]}\n```\n\n"
                            "Fix that bug (and any other obvious one), keep everything else (features, style, text) as it "
                            "is, and return the COMPLETE corrected file in ONE ```html ... ``` block ending with </html>."
                        )
                        # the fix goes to the model that wrote the app: the same mesh peer when the step ran there
                        # (this node may have no coder weights at all), else this node's coder
                        try:
                            if used_peer is not None and self.mesh is not None:
                                retry_content = self.mesh.invoke_remote(
                                    used_peer, SpecialistRole.CODER, fix_html_prompt,
                                    max_tokens=_peer_max_tokens(self.mesh, used_peer, max_tokens),
                                    cancel_event=cancel_event,
                                ).output
                            else:
                                coder_model = self.registry.select_best_model(
                                    SpecialistRole.CODER, self.profile, prefer_available=True)
                                retry_gen, _ = self.pool.generate(
                                    coder_model,
                                    coder_model.system_prompt,
                                    fix_html_prompt,
                                    max_tokens=max_tokens,
                                    cancel_event=cancel_event,
                                )
                                retry_content = retry_gen.content
                        except Exception as exc:
                            # a failed fix (peer gone, no local weights) must not lose the app already written:
                            # keep it with the "may not work" notice below
                            import sys as _sys

                            print(f"[LocalMesh] app fix failed: {exc}", file=_sys.stderr)
                            break
                        fixed_html = extract_best_html_block(retry_content)
                        if not fixed_html:
                            continue  # no usable file: try again with the same error
                        current_html, current_output = fixed_html, retry_content
                        html_err = validate_html_js(fixed_html)
                        if html_err is None and self.html_smoke_test is not None:
                            _status(f"{_model_id} · testing the app")
                            html_err = self.html_smoke_test(fixed_html)
                    if first_err and current_output is not None and html_err is None:
                        step_result = step_result.model_copy(update={
                            "output": current_output,
                            "notice": "\n".join(filter(None, [
                                step_result.notice,
                                f"The app crashed in a test run ({_short_error(first_err)}), so it was fixed automatically.",
                            ])),
                        })
                        handoff.completed_steps[-1] = step_result
                    elif first_err:
                        step_result = step_result.model_copy(update={"notice": "\n".join(filter(None, [
                            step_result.notice,
                            f"The app may not work: a test run failed ({_short_error(first_err)}). "
                            "Use Fix it in the canvas or Regenerate.",
                        ]))})
                        handoff.completed_steps[-1] = step_result

            # If coder produced Python code, only run it when code execution is explicitly enabled
            should_exec_python = self.allow_code_exec if execute_coder_python is None else bool(execute_coder_python)
            if (
                should_exec_python
                and role == SpecialistRole.CODER
                and "coder_code" in handoff.artifacts
                and (attached_files or wants_chart or "matplotlib" in handoff.artifacts["coder_code"] or "savefig" in handoff.artifacts["coder_code"])
            ):
                code_to_run = handoff.artifacts["coder_code"]
                exec_res = execute_python_in_tempdir(code_to_run, files=attached_files)

                needs_retry = (
                    (not exec_res.executed or exec_res.returncode != 0)
                    or (wants_chart and not exec_res.charts)
                )
                if needs_retry and not (cancel_event is not None and cancel_event.is_set()):
                    err_feedback = exec_res.blocked_reason or exec_res.stderr or "No PNG chart was generated."
                    fix_prompt = (
                        f"{prompt}\n\n"
                        f"YOUR PREVIOUS SCRIPT FAILED WITH THIS ERROR:\n{err_feedback}\n\n"
                        f"PREVIOUS CODE:\n```python\n{code_to_run}\n```\n\n"
                        "Fix the bug (use ONLY csv + matplotlib.pyplot, handle empty/non-numeric cells with try/except float, "
                        "and save with plt.savefig('chart.png', dpi=140, bbox_inches='tight')). "
                        "Return ONLY the corrected ```python``` block."
                    )
                    coder_model = self.registry.select_best_model(SpecialistRole.CODER, self.profile, prefer_available=True)
                    retry_gen, _ = self.pool.generate(
                        coder_model,
                        coder_model.system_prompt,
                        fix_prompt,
                        max_tokens=max_tokens,
                        cancel_event=cancel_event,
                    )
                    fixed_code = extract_best_python_block(retry_gen.content)
                    if fixed_code:
                        handoff.artifacts["coder_code"] = fixed_code
                        exec_res = execute_python_in_tempdir(fixed_code, files=attached_files)

                if exec_res.executed and exec_res.returncode == 0:
                    if exec_res.stdout:
                        handoff.artifacts["coder_execution_output"] = exec_res.stdout
                        handoff.compressed_context = (
                            f"{handoff.compressed_context}\n"
                            f"- [python-exec]: Script computed output:\n{exec_res.stdout[:700]}"
                        ).strip()
                    if exec_res.charts:
                        for chart in exec_res.charts:
                            prefix = "chart_png" if chart.kind == "image" else "chart_svg"
                            handoff.artifacts[f"{prefix}::{chart.filename}"] = chart.content
                        handoff.compressed_context = (
                            f"{handoff.compressed_context}\n"
                            "- [chart-ready]: PNG chart generated successfully and already visible in the right-side Canvas!"
                        ).strip()
                elif exec_res.stderr or exec_res.blocked_reason:
                    err_msg = exec_res.blocked_reason or exec_res.stderr
                    handoff.artifacts["coder_execution_output"] = f"[Python Execution Error]\n{err_msg}"

            if self.metrics_hook is not None and (ran_on_peer or step_result.notice):
                # local generations are logged by the pool; here: steps a peer ran, and notices (fallbacks, fixes)
                try:
                    self.metrics_hook(
                        model_id=step_result.model_id,
                        role=role.value,
                        source="peer" if ran_on_peer else "notice",
                        prompt_tokens=step_result.prompt_tokens if ran_on_peer else 0,
                        completion_tokens=step_result.completion_tokens if ran_on_peer else 0,
                        ttft_ms=step_result.ttft_ms if ran_on_peer else 0.0,
                        total_ms=step_result.generation_time_ms if ran_on_peer else 0.0,
                        tokens_per_second=step_result.tokens_per_second if ran_on_peer else 0.0,
                        notice=step_result.notice or "",
                    )
                except Exception:
                    pass
            if on_step_done:
                on_step_done(idx + 1, total_steps, step_result)

        final_answer = handoff.completed_steps[-1].output if handoff.completed_steps else ""
        total_gen_ms = round(sum(s.generation_time_ms for s in handoff.completed_steps), 2)
        total_swap_ms = round(
            plan.router_swap_time_ms + sum(s.swap_time_ms for s in handoff.completed_steps),
            2,
        )

        return PipelineRunResult(
            goal=user_request,
            plan=plan,
            steps=handoff.completed_steps,
            final_answer=final_answer,
            handoff=handoff,
            pool_stats=self.pool.stats(),
            total_generation_time_ms=total_gen_ms,
            total_swap_time_ms=total_swap_ms,
        )
