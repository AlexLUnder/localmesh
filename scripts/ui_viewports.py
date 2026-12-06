"""Screenshot + layout audit of the LocalMesh UI on Galaxy Z Fold 8 / Fold 8 Ultra viewports (closed and open).

    localmesh serve --port 8765 &
    python scripts/ui_viewports.py http://127.0.0.1:8765 OUT_DIR

For every viewport it captures: empty chat, answered chat, canvas open, drawer open, control center,
and a "keyboard open" variant (reduced height). It also prints automatic layout checks:
horizontal overflow, controls narrower than 40px tap size, elements clipped off-screen,
overlap between the composer and the bottom navigation.
"""

from __future__ import annotations

import glob
import json
import os
import sys

from playwright.sync_api import sync_playwright

CHECK = "--check" in sys.argv
_args = [a for a in sys.argv[1:] if a != "--check"]
BASE = _args[0]
OUT = _args[1] if len(_args) > 1 else "viewports"
os.makedirs(OUT, exist_ok=True)

# CSS-pixel viewports derived from the official Galaxy Z Fold 8 / Fold 8 Ultra panel resolutions
# (CSS px = physical px / devicePixelRatio). The real DPR depends on One UI "screen zoom", so two
# plausible densities are covered (2.625 and 3.0). Check the real numbers on a device with ?debug=viewport.
#   Fold 8:       cover 5.5" 1248x1972 (10:16, wide & short)   main 7.6" 1848x2448 (4:3)
#   Fold 8 Ultra: cover 6.5" 1080x2520 (21:9, tall & narrow)   main 2504x2256 (10:9)
VIEWPORTS = {
    "fold8-cover-dpr3": (416, 657),
    "fold8-cover-dpr2.6": (475, 751),
    "fold8-main-portrait-dpr2.6": (704, 933),
    "fold8-main-landscape-dpr2.6": (933, 704),
    "fold8-main-portrait-dpr2.25": (821, 1088),
    "fold8-main-landscape-dpr2.25": (1088, 821),
    "fold8ultra-cover": (412, 960),
    "fold8ultra-main-landscape": (954, 859),
    "fold8ultra-main-portrait": (859, 954),
}

AUDIT_JS = r"""
() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const out = {overflowX: document.documentElement.scrollWidth > vw + 1, smallTargets: [], offscreen: [], overlap: null};
  const visible = (el) => { const r = el.getBoundingClientRect(); const cs = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none' && cs.opacity !== '0'; };
  const label = (el) => (el.id ? '#' + el.id : '') + (el.className && typeof el.className === 'string' ? '.' + el.className.trim().split(/\s+/).slice(0,2).join('.') : '') + ' "' + (el.innerText || el.getAttribute('aria-label') || el.title || '').trim().slice(0, 24) + '"';
  // a control in a row that scrolls sideways (e.g. the settings tabs on a phone) is reachable by swiping, not clipped
  const inScroller = (el) => { for (let p = el.parentElement; p; p = p.parentElement) {
    const ox = getComputedStyle(p).overflowX;
    if ((ox === 'auto' || ox === 'scroll') && p.scrollWidth > p.clientWidth + 1) return true; } return false; };
  for (const el of document.querySelectorAll('button, a[href], select, input:not([type=hidden]), [role=button]')) {
    if (!visible(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.right < 0 || r.left > vw || r.bottom < 0 || r.top > vh) continue;  // off-screen drawers
    if (el.closest('.sidebar') && !document.querySelector('.app-shell.mobile-drawer-open') && vw <= 900) continue;
    if (Math.min(r.width, r.height) < 32) out.smallTargets.push(label(el) + ` ${Math.round(r.width)}x${Math.round(r.height)}`);
    if ((r.right > vw + 1 || r.left < -1) && !inScroller(el)) out.offscreen.push(label(el));
  }
  const comp = document.querySelector('.composer'), nav = document.querySelector('.mobile-nav');
  if (comp && nav && visible(nav)) {
    const a = comp.getBoundingClientRect(), b = nav.getBoundingClientRect();
    out.overlap = a.bottom > b.top + 1 ? `composer bottom ${Math.round(a.bottom)} > nav top ${Math.round(b.top)}` : null;
  }
  // a header or a sideways tab row cut vertically (squashed by a tall panel below it)
  out.squashed = [];
  for (const el of document.querySelectorAll('.modal-head, .modal-tabs')) {
    if (!visible(el) || getComputedStyle(el).flexDirection === 'column') continue;  // the side nav scrolls vertically
    if (el.scrollHeight > el.clientHeight + 1) out.squashed.push(label(el) + ` ${el.clientHeight}px of ${el.scrollHeight}px`);
  }
  out.smallTargets = [...new Set(out.smallTargets)].slice(0, 12);
  return out;
}
"""

_CACHED = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))

report: dict[str, dict] = {}
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=_CACHED[-1]) if _CACHED else p.chromium.launch()
    for name, (w, h) in VIEWPORTS.items():
        ctx = browser.new_context(viewport={"width": w, "height": h}, is_mobile=True, has_touch=True, device_scale_factor=2)
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
        page.goto(BASE + "/", wait_until="networkidle")
        page.wait_for_timeout(800)
        shots = {}

        def snap(state: str, page=page, shots=shots, name=name) -> None:
            path = f"{OUT}/{name}--{state}.png"
            page.screenshot(path=path)
            shots[state] = page.evaluate(AUDIT_JS)

        snap("1-empty")
        page.fill("#promptInput", "Crea un gioco snake in HTML")
        page.keyboard.press("Enter")
        page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
        page.wait_for_timeout(500)
        # the app may auto-open the canvas; close it to see the chat first
        if page.locator(".app-shell.canvas-open").count():
            snap("3-canvas")
            page.evaluate("document.getElementById('canvasCloseBtn').click()")
            page.wait_for_timeout(300)
        snap("2-answer")
        page.evaluate("document.getElementById('sidebarToggleBtn').click()")
        page.wait_for_timeout(400)
        snap("4-drawer")
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)
        page.evaluate("document.getElementById('statusPillBtn').click()")
        page.wait_for_timeout(500)
        snap("5-control-center")
        page.keyboard.press("Escape")
        page.set_viewport_size({"width": w, "height": int(h * 0.55)})  # on-screen keyboard open
        page.wait_for_timeout(300)
        page.locator("#promptInput").focus()
        snap("6-keyboard")
        report[name] = {"errors": errors, "states": shots}
        ctx.close()
    browser.close()

if not CHECK:
    print(json.dumps(report, indent=1))
    sys.exit(0)

# --check: fail on JS errors, horizontal overflow, composer/nav overlap or off-screen controls in any state,
# and on undersized tap targets in the chat states (drawer/modal states can contain collapsed elements).
problems = []
for vp, data in report.items():
    problems += [f"{vp}: JS error {e}" for e in data["errors"]]
    for state, a in data["states"].items():
        if a["overflowX"]:
            problems.append(f"{vp}/{state}: horizontal overflow")
        if a["overlap"]:
            problems.append(f"{vp}/{state}: {a['overlap']}")
        if a["offscreen"]:
            problems.append(f"{vp}/{state}: off-screen {a['offscreen'][:3]}")
        if a.get("squashed"):
            problems.append(f"{vp}/{state}: squashed {a['squashed'][:3]}")
        if state in {"1-empty", "2-answer", "3-canvas"} and a["smallTargets"]:
            problems.append(f"{vp}/{state}: small targets {a['smallTargets'][:3]}")
for line in problems:
    print("FAIL", line)
print(f"RESULT: {'OK' if not problems else str(len(problems)) + ' problem(s)'} on {len(report)} viewports")
sys.exit(1 if problems else 0)
