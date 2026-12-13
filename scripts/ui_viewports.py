"""Screenshot + layout audit of the LocalMesh UI on Galaxy Z Fold 8 / Fold 8 Ultra viewports (closed and open).

    localmesh serve --port 8765 &
    python scripts/ui_viewports.py http://127.0.0.1:8765 OUT_DIR

For every viewport it captures: empty chat (Home), answered chat, canvas open, drawer open, control center,
and a "keyboard open" variant (reduced height). It also prints automatic layout checks:
horizontal overflow, controls narrower than 32px, elements clipped off-screen,
overlap between the composer and the bottom navigation, and the D7 layout per breakpoint
(cover < 600 px, opened 600-1023 px: bottom navigation, Canvas as a sheet; desktop >= 1024 px: sidebar,
Canvas beside the chat with a 56 px rail and a resize handle), primary touch targets of 44 px below 1024 px,
and focused controls never hidden behind the top bar or the bottom navigation (WCAG 2.4.11).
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
    # the D7 reference frames: Fold closed, Fold opened, the smallest desktop, a laptop
    "fold8-cover-d7": (411, 880),
    "fold8-opened-d7": (820, 900),
    "fold8-opened-wide": (884, 1000),
    "desktop-1024": (1024, 768),
    "desktop-1440": (1440, 900),
}
DESKTOP_MIN = 1024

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
    if (el.closest('.sidebar') && !document.querySelector('.app-shell.mobile-drawer-open') && vw < 1024) continue;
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
  // D7 layout: which pieces are on screen at this width
  const shell = document.querySelector('.app-shell');
  const canvasOpen = shell.classList.contains('canvas-open');
  const pane = document.getElementById('canvasPane'), handle = document.getElementById('splitHandle');
  const rail = document.querySelector('.sidebar-rail');
  out.layout = {
    nav: Boolean(nav && visible(nav)),
    canvasOpen,
    sheet: canvasOpen && getComputedStyle(pane).position === 'fixed',
    rail: Boolean(rail && visible(rail)) ? Math.round(rail.parentElement.getBoundingClientRect().width) : 0,  // the sidebar column
    handle: Boolean(handle && visible(handle)),
    sidebarInFlow: getComputedStyle(document.querySelector('.sidebar')).position !== 'fixed',
    navWidth: nav && visible(nav) ? Math.round(nav.lastElementChild.getBoundingClientRect().right - nav.firstElementChild.getBoundingClientRect().left) : 0,
    feedWidth: Math.round(document.getElementById('feedInner').getBoundingClientRect().width),
  };
  // primary touch targets below 1024 px: 44 px (top bar and bottom navigation); 24 px minimum everywhere
  out.touch = [];
  for (const el of document.querySelectorAll('.topbar-btn, #activeTargetPill, #toggleCanvasBtn, .mobile-nav-btn')) {
    if (!visible(el) || el.closest('[inert]')) continue;
    const r = el.getBoundingClientRect();
    const need = vw < 1024 ? 44 : 24;
    if (r.top > vh || r.bottom < 0) continue;
    if (Math.min(r.width, r.height) < need - 0.5) out.touch.push(label(el) + ` ${Math.round(r.width)}x${Math.round(r.height)} < ${need}`);
  }
  return out;
}
"""

# Focus every control of the page (not inside a closed layer) and check it is not covered by the top bar or the
# bottom navigation when focused (WCAG 2.4.11 Focus Not Obscured). Returns the covered ones.
OBSCURED_JS = r"""
() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const bars = [...document.querySelectorAll('.topbar, .mobile-nav')].filter((b) => b.getClientRects().length && getComputedStyle(b).display !== 'none');
  const out = [];
  const sel = 'button:not([disabled]), a[href], input:not([type=hidden]), select, textarea, [tabindex="0"]';
  const prev = document.activeElement;
  for (const el of [...document.querySelectorAll(sel)].slice(0, 160)) {
    if (bars.some((b) => b.contains(el))) continue;
    const cs = getComputedStyle(el);
    if (!el.getClientRects().length || cs.visibility === 'hidden' || el.closest('[hidden], [inert], .sidebar') && !document.querySelector('.mobile-drawer-open')) continue;
    el.focus({ preventScroll: false });
    if (document.activeElement !== el) continue;
    const r = el.getBoundingClientRect();
    if (r.bottom <= 0 || r.top >= vh || r.width === 0) continue;
    const cx = Math.min(vw - 1, Math.max(0, r.left + r.width / 2)), cy = Math.min(vh - 1, Math.max(0, r.top + r.height / 2));
    const hit = document.elementFromPoint(cx, cy);
    const bar = hit && bars.find((b) => b.contains(hit));
    if (bar) out.push(((el.id && '#' + el.id) || el.className || el.tagName) + ' under ' + (bar.className.split(' ')[0]));
  }
  if (prev && prev.focus) prev.focus();
  return [...new Set(out)].slice(0, 8);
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
            if state in {"1-empty", "2-answer", "7-projects", "8-project", "8b-project-media", "8c-project-results"}:
                shots[state]["obscured"] = page.evaluate(OBSCURED_JS)

        snap("1-empty")
        page.fill("#promptInput", "Crea un gioco snake in HTML")
        page.keyboard.press("Enter")
        page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
        page.wait_for_timeout(500)
        # the app may auto-open the canvas; open it otherwise (its top-bar button exists once there is a result)
        if not page.locator(".app-shell.canvas-open").count() and page.locator("#toggleCanvasBtn:not([hidden])").count():
            page.evaluate("document.getElementById('toggleCanvasBtn').click()")
            page.wait_for_timeout(400)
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
        page.wait_for_timeout(300)
        # Projects (#152): the Projects page, a project's home (one chat in it) and the New project dialog
        # (on desktop the "4-drawer" step collapsed the sidebar: it comes back for these)
        page.evaluate("document.getElementById('appShell').classList.remove('sidebar-collapsed', 'mobile-drawer-open')")
        page.evaluate("""async () => {
            const { apiFetch } = await import('/assets/api.js');
            const json = (r) => r.json();
            let p = ((await apiFetch('/api/projects').then(json)).projects || []).find((x) => x.name === 'Viewport project');
            if (!p) p = (await apiFetch('/api/projects', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name: 'Viewport project', color: 'vi' }) }).then(json)).project;
            const { state } = await import('/assets/state.js');
            await apiFetch('/api/sessions/' + encodeURIComponent(state.sessionId), { method: 'PATCH',
                headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ project_id: p.project_id }) });
            window.dispatchEvent(new Event('lm:sessions-changed'));
        }""")
        page.wait_for_timeout(600)
        page.evaluate("document.querySelector('#sessionList .proj-all').click()")
        page.wait_for_selector(".app-shell.view-projects .pcard", timeout=8000)
        page.wait_for_timeout(300)
        snap("7-projects")
        page.evaluate("[...document.querySelectorAll('.pcard')].find((c) => c.textContent.includes('Viewport project')).querySelector('.pcard-open').click()")
        page.wait_for_selector(".app-shell.view-project .ph-list .session-item", timeout=8000)
        page.wait_for_timeout(300)
        snap("8-project")
        # step 4: the Media and Results tabs (empty states, the New run button)
        page.evaluate("document.querySelector('.ph-tab[data-tab=media]').click()")
        page.wait_for_selector(".ph-panel-media .ph-empty, .ph-panel-media .ph-media-tile", timeout=8000)
        snap("8b-project-media")
        page.evaluate("document.querySelector('.ph-tab[data-tab=results]').click()")
        page.wait_for_selector(".ph-panel-results .ph-newrun", timeout=8000)
        page.wait_for_timeout(300)
        snap("8c-project-results")
        page.evaluate("document.querySelector('.ph-tab[data-tab=chat]').click()")
        page.evaluate("document.querySelector('#sessionList .side-section-add').click()")
        page.wait_for_selector(".pdlg", timeout=5000)
        page.wait_for_timeout(300)
        snap("9-new-project")
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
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
        if state in {"1-empty", "2-answer", "3-canvas", "7-projects", "8-project", "8b-project-media", "8c-project-results",
                     "9-new-project"} and a["smallTargets"]:
            problems.append(f"{vp}/{state}: small targets {a['smallTargets'][:3]}")
        if state in {"1-empty", "2-answer", "7-projects", "8-project", "8b-project-media", "8c-project-results"} \
                and a.get("touch"):
            problems.append(f"{vp}/{state}: touch targets {a['touch'][:3]}")
        if a.get("obscured"):
            problems.append(f"{vp}/{state}: focus obscured {a['obscured'][:3]}")
        # D7 breakpoints (the keyboard state shrinks the height, which hides the navigation on purpose)
        w = VIEWPORTS[vp][0]
        lay = a.get("layout") or {}
        if state in {"1-empty", "2-answer"}:
            if w < DESKTOP_MIN and (not lay.get("nav") or lay.get("sidebarInFlow")):
                problems.append(f"{vp}/{state}: below {DESKTOP_MIN}px expected the bottom navigation and the sidebar as a drawer")
            if w >= DESKTOP_MIN and (lay.get("nav") or not lay.get("sidebarInFlow")):
                problems.append(f"{vp}/{state}: from {DESKTOP_MIN}px expected the sidebar and no bottom navigation")
            if 600 <= w < DESKTOP_MIN and lay.get("navWidth", 0) > 581:
                problems.append(f"{vp}/{state}: bottom navigation {lay['navWidth']}px wide (max 580)")
            if lay.get("feedWidth", 0) > 761:
                problems.append(f"{vp}/{state}: reading column {lay['feedWidth']}px (max 760)")
        if state == "3-canvas":
            if w < DESKTOP_MIN and not lay.get("sheet"):
                problems.append(f"{vp}/{state}: below {DESKTOP_MIN}px the Canvas should be a sheet over the chat")
            if w >= DESKTOP_MIN and (lay.get("sheet") or lay.get("rail") != 56 or not lay.get("handle")):
                problems.append(f"{vp}/{state}: desktop Canvas expects a 56px rail and the split handle ({lay})")
for line in problems:
    print("FAIL", line)
print(f"RESULT: {'OK' if not problems else str(len(problems)) + ' problem(s)'} on {len(report)} viewports")
sys.exit(1 if problems else 0)
