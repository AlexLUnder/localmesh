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

_KW_CACHE: dict[str, re.Pattern[str]] = {}


def _kw_pattern(keyword: str) -> re.Pattern[str]:
    pat = _KW_CACHE.get(keyword)
    if pat is None:
        k = keyword.strip().lower()
        # Always anchor at a word start ("api" must not match "capire", "plan" not "explanation").
        # Short keywords must be whole words; longer ones act as stems ("interattiv" -> "interattivo").
        body = re.escape(k)
        tail = r"(?!\w)" if len(k) <= 4 or keyword.endswith(" ") else ""
        pat = re.compile(r"(?<!\w)" + body + tail)
        _KW_CACHE[keyword] = pat
    return pat


def _kw(text: str, keywords) -> bool:
    """True if any keyword occurs in `text` on a word boundary (Unicode-aware, IT/EN)."""
    return any(_kw_pattern(k).search(text) for k in keywords)


# Ranking/aggregation verbs only imply code when there is data to compute on
# ("migliori ristoranti a Roma" is a writing question; "top 5 righe del csv" is a data task).
_DATA_OPS = (
    "worst", "best", "peggiori", "migliori", "ranking", "classifica", "top ",
    "calculate", "calcola", "sort", "ordina", "filter", "filtra",
)
_DATA_HINTS = (
    "csv", "excel", "xlsx", "xls", "dataset", "dati", "data", "tabella", "table", "colonna", "column",
    "righe", "rows", "file", "foglio", "spreadsheet", "allegat", "attached", "json", "sql",
)
_3D_PRINT_HINTS = ("stampa 3d", "stampante 3d", "stampare in 3d", "3d print", "3d printer", "3d printing")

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
    has_creation = _kw(t, _CREATION_VERBS)
    if _kw(t, ("bpy",)):
        return True
    if _kw(t, ("blender",)) and (has_creation or _kw(t, ("3d", "scena", "scene", "script", "modello", "mesh"))):
        return True
    if _kw(t, _WEB_GAME_EXCLUSIONS) or _kw(t, _3D_PRINT_HINTS):
        return False
    is_explain_only = _kw(t, _EXPLAIN_ONLY_HINTS) and not has_creation
    if is_explain_only:
        return False
    explicit_3d = _kw(t, (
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
    has_3d_token = _kw(t, ("3d",))
    return explicit_3d or (has_3d_token and has_creation)


def detect_diagram_intent(text: str) -> bool:
    """Detect natural Italian/English requests to draw a Mermaid flowchart/diagram/mindmap."""
    t = (text or "").lower()
    has_creation = _kw(t, _CREATION_VERBS)
    is_explain_only = _kw(t, _EXPLAIN_ONLY_HINTS) and not has_creation
    if is_explain_only:
        return False
    if _kw(t, (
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
    if _kw(t, ("diagramma", "diagram")):
        return True
    has_arch_word = _kw(t, ("schema", "flusso", "architettura", "architecture"))
    # "scrivi una mail sul flusso di cassa" is prose, not a diagram: require a visual verb.
    has_visual_verb = _kw(
        t,
        ("disegna", "crea", "genera", "fammi", "mostra", "rappresenta", "visualizza",
         "draw", "create", "generate", "show", "make", "render", "visualize", "sketch"),
    )
    return has_arch_word and has_visual_verb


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
                router_model = self.registry.select_best_model(SpecialistRole.ROUTER, self.profile, prefer_available=True)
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

        needs_reasoning = _kw(text, (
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
        needs_code = _kw(text, (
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
        if not needs_code and _kw(text, _DATA_OPS) and _kw(text, _DATA_HINTS):
            needs_code = True
        # Pure "what is / explain" questions ("Cos'è il codice fiscale?") are prose unless real code is pasted.
        explain_only = _kw(text, _EXPLAIN_ONLY_HINTS) and not _kw(text, _CREATION_VERBS)
        if needs_code and explain_only and "```" not in user_request:
            needs_code = False  # an empty plan falls back to the writer below
        needs_summary = _kw(text, ("riassumi", "sintetizza", "estrai", "summarize", "summary", "extract", "tldr"))
        needs_writing = _kw(text, (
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
            or _kw(text, (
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
