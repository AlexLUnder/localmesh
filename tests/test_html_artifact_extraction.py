"""HTML mini-apps must reach the canvas even when the model never closes its ```html fence."""

from __future__ import annotations

from localmesh.orchestrator.artifacts import extract_artifacts_from_run
from localmesh.runtime.backend import _only_fence_missing

GAME = """<!DOCTYPE html>
<html lang="it"><head><meta charset="UTF-8"><title>NEON RUNNER</title></head>
<body><script type="importmap">{ "imports": { "three": "https://unpkg.com/three@0.160.0/build/three.module.js" } }</script>
<script type="module">import * as THREE from 'three'; console.log(THREE.REVISION);</script>
</body>
</html>"""


def _html(answer: str):
    arts = extract_artifacts_from_run(final_answer=answer, step_outputs=[answer], handoff_artifacts={})
    return [a for a in arts if a.kind == "html"]


def test_unclosed_fence_with_chatter_after_html_still_gives_a_playable_app() -> None:
    # the real Qwen4 answer on gpu-node: no closing fence, a continuation sentence glued after </html>
    answer = (
        "```html\n" + GAME + "The game is complete — the file above ends with `</html>` and a closing code fence.\n\n"
        "**Features**\n- three lanes\n- touch controls\n"
    )
    html = _html(answer)
    assert len(html) == 1
    assert html[0].content.startswith("<!DOCTYPE html>") and html[0].content.endswith("</html>")
    assert "The game is complete" not in html[0].content


def test_closed_fence_and_raw_html_answers() -> None:
    assert _html("```html\n" + GAME + "\n```\nEnjoy!")[0].content == GAME
    assert _html("Here you go:\n\n" + GAME + "\n\nHave fun.")[0].content == GAME


def test_only_the_missing_fence_is_closed_locally() -> None:
    assert _only_fence_missing("```html\n" + GAME + "\n")
    assert not _only_fence_missing("```html\n" + GAME + "\n```")
    assert not _only_fence_missing("```html\n<!DOCTYPE html><html><body><div>")  # really unfinished: continue
