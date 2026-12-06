"""CI check for the UI's design tokens.

* every ``var(--name)`` used in the stylesheet, index.html or the UI modules is defined in styles.css
  (a typo such as ``--surface-1`` silently falls back to nothing);
* small text sizes and corners use the scale on ``:root`` (``--fs-*``, ``--r-*``), not literals, in styles.css
  and in inline styles. Large headings (>= 0.96rem) and special shapes (2-3px, 20px+) stay literal.

    python scripts/ui_tokens_check.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "src" / "localmesh" / "ui"
VENDOR = {"highlight.min.js", "marked.min.js", "mermaid.min.js", "purify.min.js", "qrcode.js", "sw.js"}
SCALE_RADII = {6, 7, 8, 9, 10, 11, 12, 14, 16, 999}

css = (UI / "styles.css").read_text(encoding="utf-8")
defined = set(re.findall(r"(--[\w-]+)\s*:", css))
sources = {"styles.css": css, "index.html": (UI / "index.html").read_text(encoding="utf-8")}
for f in sorted(UI.glob("*.js")):
    if f.name not in VENDOR:
        sources[f.name] = f.read_text(encoding="utf-8")

# the canvas viewers are standalone documents (iframe srcdoc) with their own literal styles
def strip_srcdocs(text: str) -> str:
    return re.sub(r"<!doctype html>.*?</html>", "", text, flags=re.S | re.I)

problems: list[str] = []
for name, text in sources.items():
    body = strip_srcdocs(text) if name.endswith(".js") else text
    line_of = lambda i, body=body: body.count("\n", 0, i) + 1  # noqa: E731
    for m in re.finditer(r"var\((--[\w-]+)", body):
        if m.group(1) not in defined:
            problems.append(f"{name}:{line_of(m.start())}: {m.group(1)} is not defined in styles.css")
    if name == "styles.css":
        scope = body[body.index("--r-pill") :]  # after the token definitions
        offset = body.index("--r-pill")
        hits = [(offset + m.start(), m.group(0)) for m in re.finditer(r"font-size:\s*0?\.\d+rem|border-radius:\s*\d+px(?=\s*[;}])", scope)]
    else:
        hits = [(m.start(), m.group(0)) for s in re.finditer(r'style="([^"]*)"', body)
                for m in re.finditer(r"font-size:\s*0?\.\d+rem|border-radius:\s*\d+px", s.group(0))]
    for pos, lit in hits:
        if lit.startswith("font-size") and float(re.search(r"[\d.]+", lit).group()) >= 0.96:
            continue
        if lit.startswith("border-radius") and int(re.search(r"\d+", lit).group()) not in SCALE_RADII:
            continue
        problems.append(f"{name}:{line_of(pos)}: {lit} (use the --fs-* / --r-* tokens)")

print(f"ui tokens: {len(sources)} files checked, {len(problems)} problem(s).")
for p in problems:
    print("  " + p)
sys.exit(1 if problems else 0)
