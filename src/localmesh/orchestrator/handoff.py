"""Structured Context Handoff protocol for passing compact state between specialists."""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

from localmesh.registry.catalog import SpecialistRole


_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_best_python_block(text: str) -> Optional[str]:
    """Select the most likely runnable Python block (avoiding bash/pip blocks)."""
    matches = _CODE_BLOCK_RE.findall(text)
    if not matches:
        return None
    py_blocks: list[str] = []
    other_blocks: list[str] = []
    for raw_lang, raw_body in matches:
        lang = (raw_lang or "").strip().lower()
        body = raw_body.strip()
        if not body:
            continue
        if lang in {"python", "py"}:
            py_blocks.append(body)
        elif lang in {"", "text"}:
            other_blocks.append(body)
    candidates = py_blocks or other_blocks
    if not candidates:
        return None
    candidates.sort(
        key=lambda b: (("matplotlib" in b or "plt." in b), ("csv" in b or "open(" in b), len(b)),
        reverse=True,
    )
    return candidates[0]


def extract_best_html_block(text: str) -> Optional[str]:
    """Select the largest HTML5 document block from markdown output."""
    matches = _CODE_BLOCK_RE.findall(text)
    html_blocks: list[str] = []
    for raw_lang, raw_body in matches:
        lang = (raw_lang or "").strip().lower()
        body = raw_body.strip()
        if not body:
            continue
        lower = body.lower()
        if lang == "html" or "<!doctype html" in lower or "<html" in lower:
            html_blocks.append(body)
    if not html_blocks:
        return None
    html_blocks.sort(key=len, reverse=True)
    return html_blocks[0]


_DATA_URI_RE = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=\s]{64,}")


def _textual_artifact(content: str) -> str:
    """Replace inline base64 payloads (charts, images) with a short placeholder."""
    return _DATA_URI_RE.sub("[binary image omitted - shown in Canvas]", content or "")


def _clip_middle(text: str, limit: int) -> str:
    """Trim `text` to `limit` chars keeping its beginning and end (where instructions usually live)."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = "\n...[trimmed]...\n"
    if limit <= len(marker) + 20:
        return text[:limit]
    head = (limit - len(marker)) * 2 // 3
    tail = limit - len(marker) - head
    return text[:head] + marker + text[-tail:]


class StepResult(BaseModel):
    """Execution output and telemetry for a single specialist step."""

    role: SpecialistRole
    model_id: str
    output: str
    compressed_summary: str
    ttft_ms: float = Field(ge=0.0)
    generation_time_ms: float = Field(ge=0.0)
    swap_time_ms: float = Field(ge=0.0)
    tokens_per_second: float = Field(ge=0.0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    #: shown to the user, e.g. why a step ran locally instead of on the chosen mesh peer
    notice: Optional[str] = None


class HandoffPacket(BaseModel):
    """Compact structured state handed from one specialist model to the next.

    Avoids passing full raw chat transcripts so small models stay fast and within KV limits.
    """

    original_goal: str
    completed_steps: list[StepResult] = Field(default_factory=list)
    compressed_context: str = ""
    artifacts: dict[str, str] = Field(default_factory=dict)
    next_instruction: str = ""
    token_budget: int = Field(default=600, ge=128)

    def render_for_specialist(self, role: SpecialistRole) -> str:
        """Render a concise, budget-aware prompt for the next specialist.

        The task instruction is always kept intact; the goal, prior context and artifacts share the
        remaining budget, and binary payloads (base64 images) are never inlined.
        """
        max_chars = self.token_budget * 4
        instruction = self.next_instruction or self._default_instruction(role)
        task = f"YOUR TASK ({role.value.upper()}):\n{instruction}"
        # The task survives; only on very small budgets is its (long, generic) wording trimmed.
        task = _clip_middle(task, min(len(task), int(max_chars * 0.6)))
        remaining = max(0, max_chars - len(task) - 8)

        goal_budget = int(remaining * 0.45)
        goal = _clip_middle(self.original_goal, goal_budget)
        remaining -= len(goal) + len("USER GOAL:\n") + 2

        sections = [f"USER GOAL:\n{goal}"]

        artifact_lines = [
            f"[{name}]\n{_textual_artifact(content)}" for name, content in self.artifacts.items()
        ]
        artifacts_text = "\n\n".join(artifact_lines)
        context_text = self.compressed_context

        if artifacts_text and context_text:
            ctx_budget = min(len(context_text), max(160, remaining // 3))
            art_budget = max(0, remaining - ctx_budget - 60)
        else:
            ctx_budget = art_budget = max(0, remaining - 40)

        if context_text and ctx_budget > 0:
            # Most recent steps matter most: keep the tail of the context.
            ctx = context_text if len(context_text) <= ctx_budget else "..." + context_text[-(ctx_budget - 3):]
            sections.append(f"CONTEXT FROM PREVIOUS STEPS:\n{ctx}")
        if artifacts_text and art_budget > 0:
            sections.append("PRODUCED ARTIFACTS:\n" + _clip_middle(artifacts_text, art_budget))

        body = "\n\n".join(sections)
        body = _clip_middle(body, max(0, max_chars - len(task) - 2))
        return f"{body}\n\n{task}" if body else task

    def record_step(
        self,
        step: StepResult,
        *,
        next_role: Optional[SpecialistRole] = None,
    ) -> HandoffPacket:
        """Return an updated HandoffPacket incorporating the completed specialist step."""
        new_artifacts = dict(self.artifacts)
        best_py = extract_best_python_block(step.output)
        if best_py:
            new_artifacts[f"{step.role.value}_code"] = best_py

        summary_line = f"- [{step.role.value} | {step.model_id}]: {step.compressed_summary}"
        combined_context = (
            f"{self.compressed_context}\n{summary_line}".strip()
            if self.compressed_context
            else summary_line
        )

        # Keep compressed context strictly bounded
        max_ctx_chars = self.token_budget * 2
        if len(combined_context) > max_ctx_chars:
            combined_context = combined_context[-max_ctx_chars:]

        next_instr = self._default_instruction(next_role) if next_role else ""
        return HandoffPacket(
            original_goal=self.original_goal,
            completed_steps=[*self.completed_steps, step],
            compressed_context=combined_context,
            artifacts=new_artifacts,
            next_instruction=next_instr,
            token_budget=self.token_budget,
        )

    @staticmethod
    def compress_text(text: str, max_chars: int = 320) -> str:
        """Fast extractive compression for handoff summaries (strips <think> reasoning blocks)."""
        without_think = _THINK_BLOCK_RE.sub("", text)
        cleaned = " ".join(
            line.strip()
            for line in without_think.splitlines()
            if line.strip() and not line.strip().startswith("```")
        )
        if len(cleaned) <= max_chars:
            return cleaned
        return cleaned[: max_chars - 3].rstrip() + "..."

    @staticmethod
    def _default_instruction(role: SpecialistRole) -> str:
        instructions = {
            SpecialistRole.REASONER: "Analyze the problem, identify constraints, and produce a concise execution plan.",
            SpecialistRole.CODER: (
                "Implement a clean, working solution in a single ```python``` block (or ```html``` for an interactive web mini-app). "
                "If files are attached (e.g. data.csv), read them directly by filename in the current working directory, print exact numeric results with print(), "
                "and if a chart is requested, generate a matplotlib.pyplot figure saved via plt.savefig('chart.png', dpi=140, bbox_inches='tight')."
            ),
            SpecialistRole.WRITER: (
                "Produce a clear, direct final answer in the same language as the user's request. "
                "When presenting rankings, comparisons, statistics, or structured data, always use clean Markdown tables (| Column | Value |). "
                "If 'coder_execution_output' exists in artifacts, use those exact computed numbers; "
                "if a PNG/SVG chart or HTML mini-app was generated, confirm to the user that it is visible in the right-side Canvas."
            ),
            SpecialistRole.SUMMARIZER: "Compress the previous findings while preserving only key facts, metrics, and decisions.",
            SpecialistRole.ROUTER: "Decide which specialist roles to activate.",
            SpecialistRole.VISION: "Inspect the attached image(s) carefully, extract key details/text/numbers, and answer directly in the user's language.",
        }
        return instructions[role]
