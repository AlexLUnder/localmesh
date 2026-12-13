"""Touch and on-screen-keyboard audit of the LocalMesh UI on the Galaxy Z Fold 8 (cover and inner screen).

    localmesh serve --port 8765 &
    python scripts/ui_touch.py [--check] http://127.0.0.1:8765 [TOKEN] [OUT_DIR]

ui_viewports.py measures the layout (overflow, breakpoints); this one drives the menus a finger uses, with a
mobile Samsung user agent, touch events and a real device pixel ratio, with and without the keyboard open (the
viewport meta uses interactive-widget=resizes-content, so the keyboard is emulated by a viewport ~40% shorter).

For the composer's model menu (the "Auto" chip), the + menu and a chat's ⋯ menu in the drawer it checks that:
  - the menu is inside the visual viewport and not under the top bar or the bottom navigation;
  - with more items than fit, it scrolls inside itself when dragged with a finger, and the page behind it
    does not scroll, and the menu stays open;
  - every item is at least 44 px tall (WCAG 2.5.8 asks 24, the app's touch rule is 44);
  - the checked item is visible when the menu opens;
  - Esc closes it and gives the focus back to its button, and a tap outside closes it;
  - no toast covers the composer's buttons.
The model list is made long on purpose (fake models added to /api/system in the browser only), and so is the
chat list (fake rows cloned from a real chat), so scrolling is always exercised. Exit code 1 on any failure
with --check.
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
TOKEN = _args[1] if len(_args) > 1 else ""
OUT = _args[2] if len(_args) > 2 else "ui-touch"
os.makedirs(OUT, exist_ok=True)

# Galaxy Z Fold 8 in CSS px (DPR ~2.6): the cover screen, the inner screen opened in portrait (two densities)
# and in landscape. Every one is also run with the on-screen keyboard open (height - 40%).
DEVICES = {
    "cover": (412, 915),
    "inner-portrait": (750, 832),
    "inner-wide": (884, 1000),
    "inner-landscape": (832, 750),
}
KEYBOARD = 0.6
DPR = 2.625
UA = ("Mozilla/5.0 (Linux; Android 16; SM-F966B) AppleWebKit/537.36 (KHTML, like Gecko) "
      "SamsungBrowser/29.0 Chrome/136.0.0.0 Mobile Safari/537.36")
FAKE_MODELS = [
    {"id": f"touch-model-{i}", "name": f"Touch test model {i} {'with a rather long name ' if i % 3 == 0 else ''}{i}B",
     "node": f"node-{i % 3}", "tenant": None, "vision": False, "default": False}
    for i in range(1, 15)
]
FAKE_CHATS = 24

_CACHED = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
EXE = _CACHED[-1] if _CACHED else None

AUTH = "{headers: {Authorization: 'Bearer ' + (localStorage.getItem('localmesh_token') || '')}}"

# Geometry of an open menu against the visual viewport and the fixed bars.
MENU_JS = r"""
(sel) => {
  const m = document.querySelector(sel);
  if (!m) return null;
  const vv = window.visualViewport || { height: innerHeight, width: innerWidth, offsetTop: 0, offsetLeft: 0 };
  const r = m.getBoundingClientRect();
  const vis = (el) => el && el.getClientRects().length && getComputedStyle(el).display !== 'none' && getComputedStyle(el).visibility !== 'hidden';
  const top = document.querySelector('.topbar'), nav = document.querySelector('.mobile-nav');
  const items = [...m.querySelectorAll('[role^="menuitem"]')].filter((el) => el.getClientRects().length);
  const heights = items.map((el) => Math.round(el.getBoundingClientRect().height));
  const checked = m.querySelector('[aria-checked="true"]');
  let checkedVisible = true;
  if (checked) {
    const c = checked.getBoundingClientRect(), mr = m.getBoundingClientRect();
    checkedVisible = c.top >= mr.top - 1 && c.bottom <= mr.bottom + 1;
  }
  const label = (el) => ((el.id && '#' + el.id) || el.className.split(' ')[0]) + ' "' + el.textContent.trim().slice(0, 20) + '"';
  return {
    top: Math.round(r.top), bottom: Math.round(r.bottom), left: Math.round(r.left), right: Math.round(r.right),
    vvTop: Math.round(vv.offsetTop), vvBottom: Math.round(vv.offsetTop + vv.height), vvWidth: Math.round(vv.width),
    topbarBottom: vis(top) ? Math.round(top.getBoundingClientRect().bottom) : 0,
    navTop: vis(nav) ? Math.round(nav.getBoundingClientRect().top) : null,
    scrollable: m.scrollHeight > m.clientHeight + 1,
    overscroll: getComputedStyle(m).overscrollBehaviorY,
    items: items.length,
    small: items.filter((el) => el.getBoundingClientRect().height < 43.5).map((el) => label(el) + ' ' + Math.round(el.getBoundingClientRect().height) + 'px').slice(0, 4),
    minItem: heights.length ? Math.min(...heights) : 0,
    checkedVisible,
    position: getComputedStyle(m).position,
  };
}
"""

# Scroll positions of everything that could move behind a menu.
SCROLLS_JS = r"""
(sel) => {
  const m = document.querySelector(sel);
  const out = { win: Math.round(scrollY), menu: m ? Math.round(m.scrollTop) : -1, others: {} };
  for (const el of document.querySelectorAll('.feed, #feed, .session-list, #sessionList, .center-stage, .sidebar, body, html')) {
    out.others[(el.id && '#' + el.id) || el.className.split(' ')[0] || el.tagName] = Math.round(el.scrollTop);
  }
  return out;
}
"""

# Does any toast cover a composer button?
TOAST_JS = r"""
() => {
  const out = [];
  const btns = [...document.querySelectorAll('.composer-row button, #promptInput')].filter((b) => b.getClientRects().length);
  for (const t of document.querySelectorAll('.toast')) {
    const a = t.getBoundingClientRect();
    for (const b of btns) {
      const r = b.getBoundingClientRect();
      if (a.left < r.right && a.right > r.left && a.top < r.bottom && a.bottom > r.top) out.push((b.id || b.className) + ' under "' + t.textContent.slice(0, 30) + '"');
    }
  }
  return out;
}
"""

problems: list[str] = []
report: dict[str, dict] = {}


def fail(where: str, msg: str) -> None:
    problems.append(f"{where}: {msg}")


def on_dialog(d):
    if d.type == "prompt":
        d.accept(TOKEN)
    else:
        d.accept()


def touch_drag(page, cdp, x: float, y: float, dy: float) -> None:
    """A finger drag inside an element: down at (x, y), moved by dy (negative = finger up = scroll down), lifted."""
    steps = 8
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
    for i in range(1, steps + 1):
        cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x, "y": y + dy * i / steps}]})
        page.wait_for_timeout(16)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    page.wait_for_timeout(350)


def check_menu(page, cdp, where: str, btn_sel: str, menu_sel: str, shot: str, *, open_js: str | None = None,
               focus_js: str | None = None, over_topbar: bool = False) -> dict:
    """Open a menu with a tap, measure it, drag inside it, close it with Esc and with a tap outside."""
    res: dict = {}
    if open_js:
        page.evaluate(open_js)
    else:
        page.locator(btn_sel).first.scroll_into_view_if_needed()
        page.locator(btn_sel).first.tap()
    page.wait_for_timeout(300)
    if not page.locator(menu_sel).count() or not page.locator(menu_sel).first.is_visible():
        fail(where, f"{menu_sel} did not open")
        return res
    geo = page.evaluate(MENU_JS, menu_sel)
    res["geo"] = geo
    page.screenshot(path=f"{OUT}/{shot}.png")
    # a menu inside the drawer may go up to the top edge: the drawer covers the top bar
    lo = geo["vvTop"] if over_topbar else max(geo["vvTop"], geo["topbarBottom"])
    hi = geo["vvBottom"] if geo["navTop"] is None else min(geo["vvBottom"], geo["navTop"])
    if geo["top"] < lo - 1 or geo["bottom"] > hi + 1:
        fail(where, f"{menu_sel} {geo['top']}-{geo['bottom']} outside the free area {lo}-{hi} (top bar / keyboard / nav)")
    if geo["left"] < -1 or geo["right"] > geo["vvWidth"] + 1:
        fail(where, f"{menu_sel} {geo['left']}-{geo['right']} wider than the screen {geo['vvWidth']}")
    if geo["small"]:
        fail(where, f"{menu_sel} items under 44 px: {geo['small']}")
    if not geo["checkedVisible"]:
        fail(where, f"{menu_sel}: the checked item is not visible when it opens")
    if geo["scrollable"]:
        if geo["overscroll"] not in ("contain", "none"):
            fail(where, f"{menu_sel} overscroll-behavior is {geo['overscroll']}: a drag past its end scrolls the page")
        box = page.locator(menu_sel).first.bounding_box()
        x = box["x"] + box["width"] / 2
        y0 = box["y"] + box["height"] * 0.75
        before = page.evaluate(SCROLLS_JS, menu_sel)
        touch_drag(page, cdp, x, y0, -box["height"] * 0.5)
        mid = page.evaluate(SCROLLS_JS, menu_sel)
        # keep dragging past the end: the page behind must still not move
        for _ in range(4):
            touch_drag(page, cdp, x, y0, -box["height"] * 0.5)
        after = page.evaluate(SCROLLS_JS, menu_sel)
        res["scroll"] = {"before": before, "mid": mid, "after": after}
        page.screenshot(path=f"{OUT}/{shot}-scrolled.png")
        if mid["menu"] <= before["menu"]:
            fail(where, f"{menu_sel} did not scroll when dragged with a finger ({before['menu']} -> {mid['menu']})")
        if after["win"] != before["win"] or after["others"] != before["others"]:
            fail(where, f"dragging {menu_sel} scrolled the page behind it ({before['others']} -> {after['others']})")
        if not page.locator(menu_sel).first.is_visible():
            fail(where, f"dragging {menu_sel} closed it")
            return res
    # Esc closes and the focus goes back to the button
    page.keyboard.press("Escape")
    page.wait_for_timeout(250)
    if page.locator(menu_sel).count() and page.locator(menu_sel).first.is_visible():
        fail(where, f"Esc did not close {menu_sel}")
    focused = page.evaluate(focus_js or f"(() => {{ const b = document.querySelector({json.dumps(btn_sel)}); return !!b && document.activeElement === b; }})()")
    if not focused:
        fail(where, f"after Esc the focus is not back on {btn_sel}")
    # a tap outside closes it (on the conversation, away from the composer and the bars)
    if open_js:
        page.evaluate(open_js)
    else:
        page.locator(btn_sel).first.tap()
    page.wait_for_timeout(250)
    vv = page.evaluate("[innerWidth, (window.visualViewport || {height: innerHeight}).height]")
    page.touchscreen.tap(vv[0] - 6, max(geo["topbarBottom"] + 6, 60))
    page.wait_for_timeout(300)
    if page.locator(menu_sel).count() and page.locator(menu_sel).first.is_visible():
        fail(where, f"a tap outside did not close {menu_sel}")
    return res


def seed(browser) -> None:
    """One real chat with an answer, so the drawer has a row to clone and the feed has content."""
    ctx = browser.new_context(viewport={"width": 1280, "height": 860})
    page = ctx.new_page()
    page.on("dialog", on_dialog)
    page.goto(BASE + "/", wait_until="networkidle")
    page.wait_for_timeout(800)
    n = page.evaluate(f"fetch('/api/sessions?limit=5', {AUTH}).then((r) => r.json()).then((d) => (d.sessions || []).length)")
    if not n:
        page.fill("#promptInput", "Write a long answer with a code block")
        page.keyboard.press("Enter")
        page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
    ctx.close()


def install_routes(page) -> None:
    def system(route):
        resp = route.fetch()
        try:
            data = resp.json()
        except Exception:  # noqa: BLE001 - not JSON (401 before the token): passed through
            route.fulfill(response=resp)
            return
        if isinstance(data.get("chat_models"), list):
            data["chat_models"] = data["chat_models"] + FAKE_MODELS
        route.fulfill(response=resp, json=data)

    def sessions(route):
        resp = route.fetch()
        url = route.request.url
        try:
            data = resp.json()
        except Exception:  # noqa: BLE001
            route.fulfill(response=resp)
            return
        rows = data.get("sessions") or []
        # the drawer's own list (project=none) and Home's recent chats; not a project's list, not a next page
        own = "project=" not in url or "project=none" in url
        if rows and "archived=1" not in url and own and "before=" not in url:
            base = rows[0]
            fakes = []
            for i in range(FAKE_CHATS):
                r = dict(base)
                r.update(session_id=f"touch-fake-{i}", title=f"Touch test chat {i + 1}", pinned=False, archived=False, project_id=None)
                fakes.append(r)
            data["sessions"] = rows + fakes
            data["next_cursor"] = None
        route.fulfill(response=resp, json=data)

    page.route("**/api/system", system)
    page.route("**/api/sessions?*", sessions)


with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=EXE) if EXE else p.chromium.launch()
    seed(browser)
    for dev, (w, h) in DEVICES.items():
        for kb in (False, True):
            name = dev + ("-keyboard" if kb else "")
            vh = int(h * KEYBOARD) if kb else h
            ctx = browser.new_context(viewport={"width": w, "height": vh}, screen={"width": w, "height": h},
                                      is_mobile=True, has_touch=True, device_scale_factor=DPR, user_agent=UA)
            page = ctx.new_page()
            page.on("dialog", on_dialog)
            errors: list[str] = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            install_routes(page)
            cdp = ctx.new_cdp_session(page)
            page.goto(BASE + "/", wait_until="networkidle")
            page.wait_for_timeout(900)
            data: dict = {}
            if kb:
                page.locator("#promptInput").focus()
                page.wait_for_timeout(200)
            # 1. the composer's work-mode / model menu ("Auto ▾")
            data["model-menu"] = check_menu(page, cdp, f"{name}/model-menu", "#workModeBtn", "#workModeMenu", f"{name}--model-menu")
            # 2. the + menu
            data["plus-menu"] = check_menu(page, cdp, f"{name}/plus-menu", "#toolsMenuBtn", "#toolsPopover", f"{name}--plus-menu")
            # 3. a toast right after "New chat" never covers the composer's buttons
            page.evaluate("document.getElementById('newChatBtn')?.click()")
            page.wait_for_timeout(250)
            toasts = page.evaluate(TOAST_JS)
            if page.locator(".toast").count():
                page.screenshot(path=f"{OUT}/{name}--toast.png")
            if toasts:
                fail(f"{name}/toast", f"a toast covers the composer: {toasts[:2]}")
            # 4. the ⋯ menu of the last chat in the drawer (near the bottom edge: it opens upwards)
            if w < 1024:
                page.evaluate("document.getElementById('sidebarToggleBtn').click()")
                page.wait_for_timeout(400)
                # the last row on screen: its menu has no room below and opens upwards (the list closes the menu
                # when it scrolls, so it is scrolled first and left alone)
                page.evaluate("""() => { const l = document.getElementById('sessionList'); l.scrollTop = l.scrollHeight; }""")
                page.wait_for_timeout(400)
                open_js = """() => { const rows = [...document.querySelectorAll('#sessionList .session-item .session-more')]
                    .filter((b) => { const r = b.getBoundingClientRect(); return r.height && r.bottom <= innerHeight - 4; });
                    rows[rows.length - 1].click(); }"""
                data["row-menu"] = check_menu(page, cdp, f"{name}/row-menu", ".session-more", ".session-menu",
                                              f"{name}--row-menu", open_js=open_js,
                                              focus_js="document.activeElement?.classList.contains('session-more')",
                                              over_topbar=True)
            report[name] = {"errors": errors, **data}
            if errors:
                fail(name, f"JS errors {errors[:2]}")
            ctx.close()
    # a pop-up / split window shorter than the screen: the keyboard closes without a resize, so leaving the text
    # field must bring the bottom navigation back on its own
    ctx = browser.new_context(viewport={"width": 884, "height": 640}, screen={"width": 884, "height": 1000},
                              is_mobile=True, has_touch=True, device_scale_factor=DPR, user_agent=UA)
    page = ctx.new_page()
    install_routes(page)
    page.goto(BASE + "/", wait_until="networkidle")
    page.wait_for_timeout(600)
    page.locator("#promptInput").focus()
    page.wait_for_timeout(200)
    hid = page.evaluate("document.documentElement.classList.contains('kb-open')")
    page.evaluate("document.activeElement.blur()")
    page.wait_for_timeout(700)
    back = page.evaluate("!document.documentElement.classList.contains('kb-open')"
                         " && !!document.querySelector('.mobile-nav')?.getClientRects().length")
    report["popup-window"] = {"hidden_while_typing": hid, "nav_back_after_blur": back}
    if not back:
        fail("popup-window", "the bottom navigation stays hidden after the text field loses the focus")
    ctx.close()
    browser.close()

if not CHECK:
    print(json.dumps(report, indent=1))
for line in problems:
    print("FAIL", line)
print(f"RESULT: {'OK' if not problems else str(len(problems)) + ' problem(s)'} on {len(report)} device states")
sys.exit(1 if problems and CHECK else 0)
