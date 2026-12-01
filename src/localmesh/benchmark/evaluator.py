"""Multi-criteria quality evaluator for benchmark outputs (AST Python validation + coverage + structure)."""

from __future__ import annotations

import ast
import re

from pydantic import BaseModel, Field


_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)?\n(.*?)```", re.DOTALL | re.IGNORECASE)


class QualityEvaluation(BaseModel):
    """Structured quality assessment of a pipeline response."""

    score: float = Field(ge=0.0, le=1.0)
    keyword_score: float = Field(ge=0.0, le=1.0)
    code_valid: bool | None = None
    non_empty: bool
    no_repetition_loop: bool
    notes: list[str] = Field(default_factory=list)


def evaluate_output(
    *,
    final_answer: str,
    all_step_outputs: list[str],
    expected_keywords: list[str],
    expect_python_code: bool = False,
) -> QualityEvaluation:
    """Evaluate response quality using deterministic checks (no external judge required)."""
    combined = (final_answer + "\n" + "\n".join(all_step_outputs)).strip()
    non_empty = len(final_answer.strip()) >= 20
    notes: list[str] = []

    # 1. Keyword coverage
    if expected_keywords:
        lower = combined.lower()
        hits = sum(1 for kw in expected_keywords if kw.lower() in lower)
        keyword_score = round(hits / len(expected_keywords), 2)
    else:
        keyword_score = 1.0 if non_empty else 0.0

    # 2. Degenerate repetition check (common failure mode in tiny/over-quantized models)
    words = final_answer.lower().split()
    no_loop = True
    if len(words) >= 30:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.25:
            no_loop = False
            notes.append(f"Rilevata ripetizione degenerativa (unique_ratio={unique_ratio:.2f}).")

    # 3. Python AST syntax check when code is expected
    code_valid: bool | None = None
    if expect_python_code:
        blocks = _PYTHON_BLOCK_RE.findall(combined)
        if not blocks:
            code_valid = False
            notes.append("Nessun blocco di codice Python trovato.")
        else:
            parsed_any = False
            for block in blocks:
                try:
                    ast.parse(block.strip())
                    parsed_any = True
                    break
                except SyntaxError:
                    continue
            code_valid = parsed_any
            if not parsed_any:
                notes.append("Il codice Python estratto contiene errori di sintassi.")

    # Weighted composite score
    weights: list[tuple[float, float]] = [
        (keyword_score, 0.50),
        (1.0 if non_empty else 0.0, 0.15),
        (1.0 if no_loop else 0.0, 0.15),
    ]
    if code_valid is not None:
        weights.append((1.0 if code_valid else 0.0, 0.20))
    else:
        # Redistribute code weight to keyword coverage
        weights[0] = (keyword_score, 0.70)

    total_score = round(sum(val * w for val, w in weights), 2)
    return QualityEvaluation(
        score=total_score,
        keyword_score=keyword_score,
        code_valid=code_valid,
        non_empty=non_empty,
        no_repetition_loop=no_loop,
        notes=notes,
    )
