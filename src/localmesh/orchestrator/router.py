"""Task router that maps user requests to an ordered sequence of specialist roles."""

from __future__ import annotations

import json
import re
from typing import Optional

from pydantic import BaseModel, Field

from localmesh.hardware.profiler import HardwareProfile
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.pool import ModelPoolManager


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)

_VALID_EXECUTION_ROLES = {
    SpecialistRole.REASONER,
    SpecialistRole.CODER,
    SpecialistRole.WRITER,
    SpecialistRole.SUMMARIZER,
}

_CREATION_VERBS = (
    "crea",
    "fammi",
    "genera",
    "costruisci",
    "disegna",
    "modella",
    "fai",
    "scrivi",
    "mostra",
    "realizza",
    "progetta",
    "create",
    "make",
    "build",
    "generate",
    "model",
    "draw",
    "render",
    "design",
    "write",
    "show",
    "craft",
)
_EXPLAIN_ONLY_HINTS = (
    "cos'è",
    "cos'e",
    "cosa è",
    "cosa e",
    "what is",
    "come funziona",
    "how does",
    "differenza tra",
    "difference between",
    "spiega",
    "explain",
)
_WEB_GAME_EXCLUSIONS = (
    "html",
    "three.js",
    "threejs",
    "webgl",
    "gioco",
    "game",
    "playable",
    "giocabile",
    "webapp",
    "web app",
    "browser",
)


def detect_3d_intent(text: str) -> bool:
    """Detect natural Italian/English requests to generate a 3D model for Blender."""
    t = (text or "").lower()
    if any(k in t for k in ("blender", "bpy")):
        return True
    if any(k in t for k in _WEB_GAME_EXCLUSIONS):
        return False
    has_creation = any(v in t for v in _CREATION_VERBS)
    is_explain_only = any(e in t for e in _EXPLAIN_ONLY_HINTS) and not has_creation
    if is_explain_only:
        return False
    explicit_3d = any(
        k in t
        for k in (
            "modello 3d",
            "oggetto 3d",
            "scena 3d",
            "mesh 3d",
            "3d model",
            "3d object",
            "3d scene",
            "3d mesh",
            "low-poly",
            "low poly",
        )
    )
    has_3d_token = "3d" in t
    return explicit_3d or (has_3d_token and has_creation)


def detect_diagram_intent(text: str) -> bool:
    """Detect natural Italian/English requests to draw a Mermaid flowchart/diagram/mindmap."""
    t = (text or "").lower()
    has_creation = any(v in t for v in _CREATION_VERBS)
    is_explain_only = any(e in t for e in _EXPLAIN_ONLY_HINTS) and not has_creation
    if is_explain_only:
        return False
    if any(
        k in t
        for k in (
            "mermaid",
            "flowchart",
            "sequence diagram",
            "er diagram",
            "mindmap",
            "mappa mentale",
            "organigramma",
            "gantt",
        )
    ):
        return True
    if any(k in t for k in ("diagramma", "diagram")):
        return True
    has_arch_word = any(k in t for k in ("schema", "flusso", "architettura", "architecture"))
    return has_arch_word and has_creation


class RoutePlan(BaseModel):
    """Ordered list of specialist roles selected for a user request."""

    steps: list[SpecialistRole] = Field(min_length=1)
    rationale: str = ""
    used_router_model: bool = False
    router_swap_time_ms: float = 0.0


class TaskRouter:
    """Routes user prompts using either a lightweight router model or fast heuristics."""

    def __init__(
        self,
        registry: ModelRegistry,
        profile: HardwareProfile,
        pool: Optional[ModelPoolManager] = None,
    ) -> None:
        self.registry = registry
        self.profile = profile
        self.pool = pool

    def plan(self, user_request: str, *, use_model: bool = True) -> RoutePlan:
        """Return an ordered specialist plan for `user_request`."""
        if use_model and self.pool is not None:
            try:
                router_model = self.registry.select_best_model(SpecialistRole.ROUTER, self.profile)
                prompt = (
                    "Return ONLY a JSON object formatted as "
                    '{"steps": ["reasoner", "coder", "writer"], "rationale": "..."} '
                    f"for this request:\n{user_request}"
                )
                result, swap_ms = self.pool.generate(
                    router_model,
                    router_model.system_prompt,
                    prompt,
                    max_tokens=128,
                    temperature=0.0,
                )
                parsed = self._parse_router_output(result.content)
                if parsed:
                    steps, rationale = parsed
                    return RoutePlan(
                        steps=steps,
                        rationale=rationale,
                        used_router_model=True,
                        router_swap_time_ms=swap_ms,
                    )
            except Exception:
                # Graceful fallback to deterministic routing
                pass

        return self.heuristic_plan(user_request)

    @staticmethod
    def heuristic_plan(user_request: str) -> RoutePlan:
        """Zero-overhead deterministic router suitable for ultra-light devices and fallbacks."""
        text = user_request.lower()
        steps: list[SpecialistRole] = []

        needs_reasoning = any(
            k in text
            for k in (
                "analyze",
                "analizza",
                "confronta",
                "pianifica",
                "progetta",
                "architett",
                "strateg",
                "perché",
                "why",
                "reason",
                "compare",
                "plan",
                "design",
            )
        )
        needs_code = any(
            k in text
            for k in (
                "codice",
                "script",
                "python",
                "javascript",
                "rust",
                "funzione",
                "function",
                "bug",
                "debug",
                "csv",
                "json",
                "sql",
                "api",
                "code",
                "program",
                "html",
                "app ",
                "mini-app",
                "timer",
                "calculator",
                "calcolatrice",
                "grafico",
                "grafici",
                "disegna",
                "draw",
                "plot",
                "chart",
                "bar chart",
                "histogram",
                "istogramma",
                "worst",
                "best",
                "peggiori",
                "migliori",
                "ranking",
                "classifica",
                "top ",
                "calculate",
                "calcola",
                "sort",
                "ordina",
                "filter",
                "filtra",
                "develop",
                "svilupp",
                "implement",
                "build a",
                "create a",
                "crea un",
                "game",
                "gioco",
                "playable",
                "giocabile",
                "interactive",
                "interattiv",
                "webapp",
                "web app",
                "widget",
                "dashboard",
                "canvas",
                "arcade",
                "snake",
                "tetris",
                "pong",
                "flappy",
                "breakout",
                "css",
            )
        )
        needs_summary = any(k in text for k in ("riassumi", "sintetizza", "estrai", "summarize", "summary", "extract", "tldr"))
        needs_writing = any(
            k in text
            for k in (
                "spiega",
                "scrivi",
                "dimmi",
                "descrivi",
                "tratta",
                "email",
                "articolo",
                "article",
                "italiano",
                "english",
                "document",
                "documenta",
                "guida",
                "guide",
                "explain",
                "write",
                "describe",
            )
        )

        wants_3d = detect_3d_intent(text)
        wants_diagram = detect_diagram_intent(text)
        is_self_contained_app = (
            wants_3d
            or wants_diagram
            or any(
                k in text
                for k in (
                    "html",
                    "mini-app",
                    "single-file",
                    "single complete",
                    "pomodoro",
                    "playable",
                    "giocabile",
                    "game",
                    "gioco",
                    "widget",
                    "dashboard",
                    "webapp",
                    "web app",
                    "snake",
                    "tetris",
                    "pong",
                    "flappy",
                    "breakout",
                )
            )
        )

        if needs_reasoning and not is_self_contained_app:
            steps.append(SpecialistRole.REASONER)
        if needs_code or wants_3d or wants_diagram:
            steps.append(SpecialistRole.CODER)
        if needs_summary and not is_self_contained_app:
            steps.append(SpecialistRole.SUMMARIZER)
        if (
            (needs_writing and not is_self_contained_app)
            or (not steps)
            or (SpecialistRole.CODER in steps and not is_self_contained_app and SpecialistRole.WRITER not in steps)
        ):
            steps.append(SpecialistRole.WRITER)

        return RoutePlan(
            steps=steps,
            rationale="Lightweight heuristic routing based on request intent.",
            used_router_model=False,
            router_swap_time_ms=0.0,
        )

    @staticmethod
    def _parse_router_output(raw: str) -> Optional[tuple[list[SpecialistRole], str]]:
        match = _JSON_OBJ_RE.search(raw)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

        raw_steps = data.get("steps", [])
        if not isinstance(raw_steps, list):
            return None

        valid_steps: list[SpecialistRole] = []
        for item in raw_steps:
            try:
                role = SpecialistRole(str(item).strip().lower())
            except ValueError:
                continue
            if role in _VALID_EXECUTION_ROLES and role not in valid_steps:
                valid_steps.append(role)

        if not valid_steps:
            return None
        rationale = str(data.get("rationale", "")).strip()
        return valid_steps, rationale
