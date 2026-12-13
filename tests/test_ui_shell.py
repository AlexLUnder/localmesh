"""The 0.7.0 shell (D7, issues #142 / #143): served modules, the node name for the top bar, the page skeleton."""

from __future__ import annotations

import re
from pathlib import Path

from localmesh.api import create_app
from localmesh.hardware import HardwareTier

UI = Path(__file__).resolve().parents[1] / "src" / "localmesh" / "ui"


def _routes(tmp_path: Path) -> dict:
    app = create_app(mock=True, override_tier=HardwareTier.TIER_0_ULTRALIGHT, models_dir=tmp_path, bin_dir=tmp_path,
                     db_path=tmp_path / "sessions.db")
    return {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}


def test_every_precached_module_is_served(tmp_path: Path) -> None:
    routes = _routes(tmp_path)
    sw = (UI / "sw.js").read_text(encoding="utf-8")
    assets = re.findall(r'"/assets/([\w.-]+)"', sw)
    assert "layout.js" in assets and "home.js" in assets
    for name in assets:
        resp = routes["/assets/{filename}"](name)
        assert resp.status_code == 200, name
    # every module the page imports is precached, so the installed app works offline
    for f in UI.glob("*.js"):
        for imported in re.findall(r'from "/assets/([\w.-]+)"', f.read_text(encoding="utf-8")):
            assert imported in assets, f"{f.name} imports {imported}, missing from sw.js"


def test_system_info_names_the_node(tmp_path: Path) -> None:
    info = _routes(tmp_path)["/api/system"]()
    assert isinstance(info["node_name"], str)
    assert "." not in info["node_name"] and len(info["node_name"]) <= 40


def test_page_skeleton_follows_d7() -> None:
    html = (UI / "index.html").read_text(encoding="utf-8")
    topbar = html[html.index('<header class="topbar">'):html.index("</header>")]
    # menu · title (node dot) · search · Canvas; Casual/Pro and Export moved out
    for needed in ('id="sidebarToggleBtn"', 'id="activeTargetPill"', "data-node-dot", 'id="paletteBtn"', 'id="toggleCanvasBtn"'):
        assert needed in topbar, needed
    for gone in ("uxCasualBtn", "uxProBtn", "exportChatBtn"):
        assert gone not in html, gone
    assert re.search(r'id="toggleCanvasBtn"[^>]*\bhidden\b', topbar), "the Canvas button starts hidden (no results yet)"
    # one polite live region; the chat log is not a live region (streaming would be read token by token)
    assert html.count("aria-live") == 1 and 'id="liveRegion"' in html
    assert re.search(r'id="splitHandle"[^>]*role="separator"', html) and 'aria-orientation="vertical"' in html
    assert 'id="uxSelect"' in html  # Casual/Pro lives in Settings
    assert "workModeSelect" not in html and 'id="profileSelect"' not in topbar  # the work mode is the composer's chip


def test_breakpoints_moved_to_600_and_1024() -> None:
    css = (UI / "styles.css").read_text(encoding="utf-8")
    queries = re.findall(r"@media[^{]*\{", css)
    assert not any(q for q in queries if re.search(r"\((?:max|min)-width: (?:900|901|420|1180|1000|720|1199)px\)", q)), queries
    assert "(max-width: 1023px)" in css and "(min-width: 1024px)" in css and "(max-width: 599px)" in css


def test_layers_trap_focus_and_handle_esc() -> None:
    """The voice dialog traps the focus; the hub takes its Esc (so one Esc closes one layer); the palette closes
    on Esc from any of its results; the Canvas sheet has a focus sentinel after the mini-app iframe."""
    ui = UI
    voice = (ui / "voice.js").read_text(encoding="utf-8")
    assert "trapFocus(panel" in voice and "releaseFocus()" in voice
    hub = (ui / "hub.js").read_text(encoding="utf-8")
    assert 'e.key === "Escape" && !e.defaultPrevented) { e.preventDefault(); close(); }' in hub
    palette = (ui / "palette.js").read_text(encoding="utf-8")
    assert '$(".palette", back).addEventListener("keydown"' in palette
    html = (ui / "index.html").read_text(encoding="utf-8")
    body = html.index('id="canvasBody"')
    assert html.index('id="canvasSentinel"', body) < html.index("</section>", body)
    assert 'aria-valuemin="20" aria-valuemax="80" aria-valuenow="45"' in html  # initSplit's limits and default
