"""Structured UI Artifact extraction for the right-side Canvas / Preview drawer."""

from __future__ import annotations

import re
import uuid
from typing import Literal

from pydantic import BaseModel


_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
# A whole HTML document, also when the model never closed its ```html fence (seen with Qwen4 games)
_HTML_DOC_RE = re.compile(r"(<!doctype html|<html[\s>])(.*?)</html\s*>", re.IGNORECASE | re.DOTALL)


def _whole_html_document(text: str) -> str:
    """The HTML document inside `text`, from <!doctype>/<html> to its closing </html>; '' when there is none.

    Anything after </html> is dropped: a continuation pass once appended "The game is complete — the file
    above ends with `</html>`…" there, which itself contains </html>, so the FIRST closing tag is used."""
    m = _HTML_DOC_RE.search(text)
    return m.group(0).strip() if m else ""

_LANG_EXT = {
    "python": "py",
    "py": "py",
    "html": "html",
    "svg": "svg",
    "javascript": "js",
    "js": "js",
    "typescript": "ts",
    "ts": "ts",
    "json": "json",
    "sql": "sql",
    "css": "css",
    "bash": "sh",
    "sh": "sh",
    "markdown": "md",
    "md": "md",
    "mermaid": "mmd",
    "csv": "csv",
}


class UIArtifact(BaseModel):
    """Displayable artifact rendered in the right-side Canvas drawer."""

    id: str
    title: str
    kind: Literal["html", "svg", "mermaid", "model3d", "image", "code", "document", "csv", "output"]
    language: str = ""
    content: str
    filename: str


def extract_artifacts_from_run(
    *,
    final_answer: str,
    step_outputs: list[str],
    handoff_artifacts: dict[str, str],
) -> list[UIArtifact]:
    """Extract displayable HTML apps, SVGs, Mermaid diagrams, PNG charts, code scripts, execution outputs, and rich docs."""
    results: list[UIArtifact] = []
    seen_contents: set[str] = set()

    def _add(
        title: str,
        kind: Literal["html", "svg", "mermaid", "model3d", "image", "code", "document", "csv", "output"],
        language: str,
        content: str,
        filename: str,
    ) -> None:
        key = content.strip()[:200]
        if not key or key in seen_contents:
            return
        seen_contents.add(key)
        results.append(
            UIArtifact(
                id=f"art-{uuid.uuid4().hex[:8]}",
                title=title,
                kind=kind,
                language=language,
                content=content.strip(),
                filename=filename,
            )
        )

    # 0. Any generated PNG/SVG charts from coder Python execution (highest visual priority!)
    for key, val in handoff_artifacts.items():
        if key.startswith("chart_png::"):
            fname = key.split("::", 1)[1]
            _add(title=f"Chart ({fname})", kind="image", language="png", content=val, filename=fname)
        elif key.startswith("chart_svg::"):
            fname = key.split("::", 1)[1]
            _add(title=f"SVG Chart ({fname})", kind="svg", language="svg", content=val, filename=fname)

    # 1. Scan fenced code blocks across final answer first, then intermediate steps
    all_texts = [final_answer, *step_outputs]
    code_idx = 1
    for text in all_texts:
        for raw_lang, raw_body in _FENCED_BLOCK_RE.findall(text):
            body = raw_body.strip()
            if len(body) < 20:
                continue
            lang = (raw_lang or "").strip().lower()
            lower_body = body.lower()

            if lang == "html" or "<!doctype html" in lower_body or "<html" in lower_body:
                _add(
                    title="HTML Mini-App (Live Preview)",
                    kind="html",
                    language="html",
                    content=_whole_html_document(body) or body,
                    filename=f"app_{code_idx}.html",
                )
            elif lang == "svg" or lower_body.startswith("<svg"):
                _add(
                    title="SVG Graphic",
                    kind="svg",
                    language="svg",
                    content=body,
                    filename=f"graphic_{code_idx}.svg",
                )
            elif lang == "mermaid":
                _add(
                    title="Interactive Diagram (Mermaid)",
                    kind="mermaid",
                    language="mermaid",
                    content=body,
                    filename=f"diagram_{code_idx}.mmd",
                )
            else:
                ext = _LANG_EXT.get(lang, "txt")
                label = lang.upper() if lang else "Code"
                _add(
                    title=f"{label} Script",
                    kind="code",
                    language=lang or "text",
                    content=body,
                    filename=f"snippet_{code_idx}.{ext}",
                )
            code_idx += 1

    # 1b. A complete HTML document outside any closed fence (unclosed ```html, or raw HTML answer)
    if not any(a.kind == "html" for a in results):
        for text in all_texts:
            doc = _whole_html_document(text)
            if len(doc) >= 40:
                _add(
                    title="HTML Mini-App (Live Preview)",
                    kind="html",
                    language="html",
                    content=doc,
                    filename="app_1.html",
                )
                break

    # 2. Include Python sandbox execution output if available
    exec_out = handoff_artifacts.get("coder_execution_output", "").strip()
    if exec_out:
        _add(
            title="Python Execution Output",
            kind="output",
            language="text",
            content=exec_out,
            filename="execution_output.txt",
        )

    # 3. If final answer is a rich structured document/report (no visual app/chart), offer Document view
    has_visual = any(a.kind in {"html", "svg", "mermaid", "model3d", "image"} for a in results)
    looks_structured = (
        len(final_answer.strip()) >= 420
        and ("\n*" in final_answer or "\n-" in final_answer or "\n#" in final_answer or "\n1." in final_answer)
    )
    if looks_structured and not has_visual:
        _add(
            title="Report / Document",
            kind="document",
            language="markdown",
            content=final_answer.strip(),
            filename="report.md",
        )

    return results
