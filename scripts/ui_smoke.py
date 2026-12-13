"""Headless UI smoke test for LocalMesh.

Run against a live demo server:
    localmesh serve --port 8765 &                       # (add --host 0.0.0.0 --token T to test the login flow)
    pip install playwright && playwright install chromium-headless-shell
    python scripts/ui_smoke.py http://127.0.0.1:8765 [TOKEN] [SCREENSHOT_DIR]

Checks: no JS errors, token prompt, streaming answer + canvas, copy feedback, Control Center tabs,
Esc, OpenAI/PIN peer fields, mobile input size and horizontal overflow, the composer (grouped + menu, mode and
attachment chips, work-mode chip, per-chat drafts, Resend); the D7 shell (#142/#143): top bar
(menu · title with the node dot · search · Canvas only with results), Home actions, the desktop Canvas rail and
split handle, the Canvas sheet on the opened Fold, focus traps and focus return, visible keyboard focus, the one
polite live region. Exit code 1 on any failure.
"""

import glob
import os
import sys

from playwright.sync_api import sync_playwright

BASE = sys.argv[1]
TOKEN = sys.argv[2] if len(sys.argv) > 2 else ""
SHOTS = sys.argv[3] if len(sys.argv) > 3 else "."
_CACHED = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
EXE = _CACHED[-1] if _CACHED else None  # fall back to Playwright's own browser resolution

problems: list[str] = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        problems.append(msg)


with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=EXE) if EXE else p.chromium.launch()
    page = browser.new_page(viewport={"width": 1280, "height": 860})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    # the URL goes with the text, so an expected 404 can be told apart from any other
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text} @ {(m.location or {}).get('url', '')}")
            if m.type == "error" else None)
    dialogs: list[str] = []

    def on_dialog(d):
        dialogs.append(d.message)
        if d.type == "prompt":
            d.accept(TOKEN)
        else:
            d.accept()

    page.on("dialog", on_dialog)
    # the composer's model chip must never change the node default (#149)
    variant_posts: list[str] = []
    stream_bodies: list[str] = []

    def on_request(r):
        if "/api/gpu/variant" in r.url:
            variant_posts.append(r.url)
        if r.url.endswith("/api/run/stream"):
            stream_bodies.append(r.post_data or "")

    page.on("request", on_request)

    page.goto(BASE + "/", wait_until="networkidle")
    page.wait_for_timeout(1500)
    if TOKEN:
        check(any("access token" in m for m in dialogs), "token prompt shown on 401")
    title = page.locator("#statusPillTitle").inner_text()
    check("Detecting" not in title and title.strip() != "", f"system info loaded (status pill: {title!r})")
    check(page.locator("#onboardingBanner.show").count() == 1, "demo-mode banner visible")
    check(page.locator("#onboardingBanner .onboarding-link").inner_text().strip() != "", "banner has one link")

    # D7 top bar: menu · title (node dot) · search · Canvas only with results; Casual/Pro and Export are gone
    check(page.locator("#uxCasualBtn, #uxProBtn, #exportChatBtn").count() == 0, "Casual/Pro and Export left the top bar")
    check(page.locator(".topbar #profileSelect").count() == 0 and page.locator("#composer #profileSelect").count() == 1,
          "one work-mode control, in the composer")
    check(page.locator("#toggleCanvasBtn").is_hidden(), "no Canvas button before there is a result")
    node = page.evaluate("fetch('/api/system', {headers: {Authorization: 'Bearer ' + (localStorage.getItem('localmesh_token') || '')}})"
                         ".then(r => r.json()).then(d => d.node_name)")
    check(page.locator("#topbarTitle").inner_text().strip() == (node or "This computer"), f"Home title shows the node ({node!r})")
    check(page.locator("#activeTargetPill [data-node-dot][data-state=warn]").count() == 1, "node dot warns in demo mode")
    label = page.get_attribute("#activeTargetPill", "aria-label") or ""
    check("Demo mode" in label, f"title button spells out the node state ({label[:60]!r})")
    acts = page.eval_on_selector_all("#homeActions .home-card", "els => els.map(e => e.dataset.action)")
    check("create" in acts and page.locator("#emptyState .hero-badge, .example-btn").count() == 0,
          f"Home shows actions from the node's capabilities, no marketing copy ({acts})")
    # the voice conversation's subtitles are its own live text, inside its dialog
    live = page.evaluate("[...document.querySelectorAll('[aria-live], [role=status], [role=alert]')]"
                         ".filter(e => !e.closest('#voicePanel')).map(e => e.id + ':' + e.getAttribute('aria-live'))")
    check(live == ["liveRegion:polite"], f"one polite live region ({live})")
    # keyboard focus is visible on every top-bar control
    page.keyboard.press("Tab")
    page.focus("#sidebarToggleBtn")
    ring = []
    for _ in range(3):
        ring.append(page.evaluate("""() => { const el = document.activeElement, cs = getComputedStyle(el);
            return [el.id, el.matches(':focus-visible') && cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) >= 2]; }"""))
        page.keyboard.press("Tab")
    check([r[0] for r in ring] == ["sidebarToggleBtn", "activeTargetPill", "paletteBtn"] and all(r[1] for r in ring),
          f"Tab walks the top bar with a visible focus ring ({ring})")
    page.focus("#paletteBtn")
    page.keyboard.press("Enter")
    page.wait_for_timeout(200)
    check(page.locator("#paletteBackdrop.open").count() == 1, "desktop search opens the Ctrl+K palette")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.evaluate("document.activeElement.id") == "paletteBtn", "closing the palette gives the focus back")
    page.keyboard.press("Control+k")
    page.wait_for_timeout(200)
    page.keyboard.press("Tab")  # onto a result
    on_item = page.evaluate("document.activeElement.classList.contains('palette-item')")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(on_item and page.locator("#paletteBackdrop.open").count() == 0, "Esc closes the palette with the focus on a result")

    # Send a prompt that produces an HTML mini-app
    page.fill("#promptInput", "Crea un gioco snake in HTML")
    page.keyboard.press("Enter")
    page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
    answer = page.locator(".msg:not(.user) .answer").last
    check(answer.inner_text().strip() != "", "answer rendered")
    check(page.locator(".msg:not(.user) .answer .cursor").count() == 0, "no leftover streaming cursor after done")
    check(page.locator("#appShell.canvas-open, .canvas-open").count() >= 1 or page.locator(".artifact-card").count() >= 1, "canvas/artifact produced")
    page.screenshot(path=f"{SHOTS}/chat.png")
    count = page.locator("#toggleCanvasBtn .topbar-canvas-count").inner_text().strip()
    check(page.locator("#toggleCanvasBtn").is_visible() and count.isdigit() and int(count) >= 1, f"Canvas button appears with a count ({count})")
    check(page.locator("#topbarTitle").inner_text().strip() == "Crea un gioco snake in HTML", "top bar shows the chat title")

    # A crashing mini-app reports its error in the canvas with a "Fix it" button (the demo coder writes HTML)
    if page.locator(".app-shell.canvas-open").count() == 0:
        page.click("#toggleCanvasBtn")
        page.wait_for_timeout(800)
    # desktop with the Canvas open: 56 px rail, resizable split kept per device
    rail_w = page.evaluate("Math.round(document.querySelector('.sidebar').getBoundingClientRect().width)")
    check(page.locator(".sidebar-rail").is_visible() and rail_w == 56 and page.locator("#sessionList").is_hidden(),
          f"Canvas open collapses the sidebar to a 56 px rail ({rail_w}px)")
    chat_w = "Math.round(document.querySelector('.center-stage').getBoundingClientRect().width)"
    before = page.evaluate(chat_w)
    page.focus("#splitHandle")
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(100)
    after = page.evaluate(chat_w)
    saved = page.evaluate("localStorage.getItem('lm_split')")
    check(after < before and saved is not None and page.get_attribute("#splitHandle", "role") == "separator",
          f"split handle resizes with the arrow keys and is saved ({before} -> {after}px, lm_split={saved})")
    page.dblclick("#splitHandle")
    page.wait_for_timeout(100)
    check(page.evaluate("localStorage.getItem('lm_split')") == "45.0", "double click resets the split")
    # a narrower window clamps only what is shown: the saved split and the split shown afterwards stay the user's
    page.focus("#splitHandle")
    page.keyboard.press("End")
    page.wait_for_timeout(100)
    wide = (page.get_attribute("#splitHandle", "aria-valuenow"), page.evaluate("localStorage.getItem('lm_split')"))
    page.set_viewport_size({"width": 1100, "height": 860})
    page.wait_for_timeout(200)
    narrow_now = page.get_attribute("#splitHandle", "aria-valuenow")
    page.set_viewport_size({"width": 1280, "height": 860})
    page.wait_for_timeout(200)
    back = (page.get_attribute("#splitHandle", "aria-valuenow"), page.evaluate("localStorage.getItem('lm_split')"))
    check(back == wide and narrow_now != wide[0], f"narrowing the window keeps the saved split ({wide} -> {narrow_now} -> {back})")
    # crossing below 1024 px with the Canvas open: the sheet, but the message box keeps the focus
    page.focus("#promptInput")
    page.set_viewport_size({"width": 820, "height": 860})
    page.wait_for_timeout(300)
    check(page.locator(".app-shell.canvas-open").count() == 1 and page.evaluate("document.activeElement.id") == "promptInput",
          "crossing below 1024 px keeps the Canvas and the focus in the message box")
    page.set_viewport_size({"width": 1280, "height": 860})
    page.wait_for_timeout(300)
    page.dblclick("#splitHandle")
    page.wait_for_timeout(100)
    page.click("#railChatsBtn")
    page.wait_for_timeout(300)
    check(page.locator("#sessionList").is_visible(), "the rail's Chats opens the full list over the rail")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)

    app_frames = [f for f in page.frames if f != page.main_frame]
    check(bool(app_frames), "HTML mini-app runs in the canvas iframe")
    sandbox = page.get_attribute("iframe.canvas-iframe", "sandbox") or ""
    check("allow-pointer-lock" in sandbox and "allow-same-origin" not in sandbox, "mini-app sandbox: pointer lock, opaque origin")
    if app_frames:
        app_frames[-1].evaluate("setTimeout(() => { throw new TypeError('smoke-test crash'); }, 10)")
        try:
            page.wait_for_selector(".app-error-bar", timeout=5000)
            bar = page.inner_text(".app-error-bar")
            check("smoke-test crash" in bar and page.locator(".app-error-bar button").count() == 1, "app crash shown with Fix button")
        except Exception as exc:  # noqa: BLE001
            check(False, f"app crash shown with Fix button ({exc})")
    errors[:] = [e for e in errors if "smoke-test crash" not in e]  # the crash above is intentional

    # Copy button reports a real result
    page.locator(".copy-msg-btn").last.click()
    page.wait_for_timeout(300)
    toasts = page.locator("#toastWrap .toast").all_inner_texts()
    check(any("copied" in t.lower() or "copy failed" in t.lower() for t in toasts), f"copy gives feedback ({toasts[-1:]})")

    if page.locator(".app-shell.canvas-open").count():  # the full chat list is a rail while the Canvas is open
        page.click("#canvasCloseBtn")
        page.wait_for_timeout(300)
        check(page.evaluate("document.activeElement.id") == "toggleCanvasBtn", "desktop: closing the Canvas focuses its button")

    # Chat list: server-side search with a snippet, the ⋯ menu (keyboard, Esc, focus return), pin, rename
    page.wait_for_selector("#sessionList .session-item .session-more", timeout=10000)
    page.fill("#sessionSearch", "snake")
    try:
        page.wait_for_selector("#sessionList .search-hit mark", timeout=5000)
        check(True, "chat search shows results with highlighted matches")
    except Exception as exc:  # noqa: BLE001
        check(False, f"chat search shows results with highlighted matches ({exc})")
    page.locator("#sessionList .search-hit").first.click()
    page.wait_for_timeout(800)
    check(page.locator("#feedInner [data-msg-index]").count() >= 2, "restored messages carry data-msg-index")
    page.fill("#sessionSearch", "")
    page.wait_for_timeout(400)
    more = page.locator("#sessionList .session-item .session-more").first
    more.focus()
    page.keyboard.press("Enter")
    page.wait_for_timeout(200)
    check(page.locator(".session-menu[role=menu] [role=menuitem]").count() == 6, "chat ⋯ menu opens with 6 actions (with Move to project… and Make a variant)")
    page.keyboard.press("ArrowDown")
    focused = page.evaluate("document.activeElement.textContent.trim()")
    check(focused in ("Pin", "Unpin"), f"arrow keys move through the menu ({focused!r})")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator(".session-menu").count() == 0 and page.evaluate(
        "document.activeElement.classList.contains('session-more')"), "Esc closes the menu and focus returns")
    more.click()
    page.wait_for_selector(".session-menu[role=menu]", timeout=3000)
    page.get_by_role("menuitem", name="Pin", exact=True).click()
    try:  # the list re-renders once the PATCH and the reload are done: wait for it, do not read it once
        page.wait_for_selector("#sessionList .session-item.pinned .session-pin", timeout=8000)
        check(True, "pinned chat shows a pin icon")
    except Exception as exc:  # noqa: BLE001
        check(False, f"pinned chat shows a pin icon ({exc})")
    page.locator("#sessionList .session-item .session-more").first.click()
    page.locator(".session-menu-item", has_text="Rename").click()
    page.wait_for_selector("#sessionList .session-rename", timeout=2000)
    page.fill("#sessionList .session-rename", "Smoke renamed chat")
    page.keyboard.press("Enter")
    try:
        page.wait_for_function("[...document.querySelectorAll('#sessionList .session-title')]"
                               ".some((el) => el.textContent.trim() === 'Smoke renamed chat')", timeout=8000)
        check(True, "inline rename saves on Enter")
    except Exception as exc:  # noqa: BLE001
        check(False, f"inline rename saves on Enter ({exc})")
    check(page.locator("#sessionList .session-archive-toggle").count() == 1, "Archived toggle at the bottom of the list")

    # A list reload (after every turn) waits while the ⋯ menu or a rename is open
    reload_list = "window.dispatchEvent(new Event('lm:sessions-changed'))"
    page.locator("#sessionList .session-item .session-more").first.click()
    page.evaluate(reload_list)
    page.wait_for_timeout(800)  # the reload is done by then; the menu must still be open
    check(page.locator(".session-menu").count() == 1, "the open ⋯ menu survives a list reload")
    page.locator(".session-menu-item", has_text="Rename").click()
    page.wait_for_selector("#sessionList .session-rename", timeout=2000)
    page.fill("#sessionList .session-rename", "half typed")
    page.evaluate(reload_list)
    page.wait_for_timeout(600)
    still = page.evaluate("(() => { const i = document.querySelector('#sessionList .session-rename');"
                          " return i && i.value === 'half typed' && document.activeElement === i; })()")
    check(bool(still), "an inline rename survives a list reload (text and focus kept)")
    page.keyboard.press("Escape")
    page.wait_for_selector("#sessionList .session-rename", state="detached", timeout=5000)
    titles = page.locator("#sessionList .session-title").all_inner_texts()
    check("Smoke renamed chat" in titles and "half typed" not in titles, "Esc after a reload cancels the rename")

    # Open search results follow a deleted chat
    page.fill("#sessionSearch", "Smoke renamed")
    page.wait_for_selector("#sessionList .search-hit", timeout=5000)
    sid = page.locator("#sessionList .search-hit").first.get_attribute("data-sid")
    page.evaluate("""async (sid) => {
        const { apiFetch } = await import('/assets/api.js');
        await apiFetch('/api/sessions/' + encodeURIComponent(sid), { method: 'DELETE' });
        window.dispatchEvent(new Event('lm:sessions-changed'));
    }""", sid)
    try:
        page.wait_for_selector(f'#sessionList .search-hit[data-sid="{sid}"]', state="detached", timeout=8000)
        check(True, "search results refresh after a delete")
    except Exception as exc:  # noqa: BLE001
        check(False, f"search results refresh after a delete ({exc})")
    page.fill("#sessionSearch", "")
    page.wait_for_timeout(400)
    page.screenshot(path=f"{SHOTS}/chat-list.png")

    # Composer (#141): grouped + menu (keyboard), mode chips, attachment chips with ×, work-mode chip, drafts, resend
    page.locator("#newChatBtn").click()
    page.wait_for_timeout(300)
    page.locator("#toolsMenuBtn").focus()
    page.keyboard.press("Enter")
    page.wait_for_timeout(200)
    check(page.get_attribute("#toolsMenuBtn", "aria-expanded") == "true", "+ menu opens from the keyboard (aria-expanded)")
    groups = [g.strip().lower() for g in page.locator("#toolsPopover .tools-group:visible .tools-group-title").all_inner_texts()]
    check(all(g in groups for g in ("attach", "search", "tools")) and groups[0] == "attach",
          f"+ menu grouped Attach / Search / (Create) / Tools ({groups})")
    first = page.evaluate("document.activeElement.id")
    page.keyboard.press("ArrowDown")
    second = page.evaluate("document.activeElement.id")
    check(first == "attachBtn" and second == "photoBtn", f"arrow keys move through the + menu ({first!r} → {second!r})")
    page.keyboard.press("Escape")
    page.wait_for_timeout(150)
    check(page.get_attribute("#toolsMenuBtn", "aria-expanded") == "false"
          and page.evaluate("document.activeElement.id") == "toolsMenuBtn", "Esc closes the + menu and focus returns to +")
    page.locator("#toolsMenuBtn").click()
    page.locator('[data-toggle="deepThinkToggle"]').click()
    check(page.get_attribute('[data-toggle="deepThinkToggle"]', "aria-checked") == "true", "a Tools toggle reports aria-checked")
    page.locator('[data-toggle="useKbToggle"]').click()
    check(page.locator("#activeModeChips .mode-chip").count() == 2, "Search and Tools toggles combine as two chips")
    create = page.locator("#toolsPopover .tool-tile[data-toggle]:visible")
    if create.count():
        create_id = create.first.get_attribute("data-toggle")
        create.first.click()  # a Create mode closes the menu and comes back as a chip
        check(page.locator("#toolsPopover.open").count() == 0 and page.locator("#activeModeChips .mode-chip").count() == 3,
              "choosing a Create mode closes the menu and adds its chip")
        page.locator(f'#activeModeChips .mode-chip[data-mode="{create_id}"] .chip-x').click()
    else:
        page.keyboard.press("Escape")
    page.locator('#activeModeChips .mode-chip[data-mode="deepThinkToggle"] .chip-x').click()
    page.locator('#activeModeChips .mode-chip[data-mode="useKbToggle"] .chip-x').click()
    check(page.locator("#activeModeChips .mode-chip").count() == 0
          and not page.evaluate("document.getElementById('deepThinkToggle').checked"), "a mode chip's × turns the mode off")

    page.set_input_files("#fileInput", files=[{"name": "smoke-notes.txt", "mimeType": "text/plain", "buffer": b"appunti di prova"}])
    try:
        page.wait_for_selector("#attachments .att-chip", timeout=5000)
        page.evaluate("document.getElementById('appShell').classList.remove('canvas-open')")
        x = page.locator("#attachments .att-chip .chip-x")
        check("smoke-notes.txt" in (x.get_attribute("aria-label") or ""), "attachment chip has a labelled ×")
        x.click()
        page.wait_for_selector("#attachments .att-chip", state="detached", timeout=5000)
        sid = page.evaluate("(async () => (await import('/assets/state.js')).state.sessionId)()")
        left = page.evaluate("""async (sid) => { const { apiFetch } = await import('/assets/api.js');
            const r = await apiFetch('/api/upload/remove', { method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ session_id: sid, filename: 'smoke-notes.txt' }) });
            return (await r.json()).removed; }""", sid)
        check(left is False, "× removes the attachment on the server before sending")
    except Exception as exc:  # noqa: BLE001
        check(False, f"attachment chip with × ({exc})")

    check(page.locator("#workModeLabel").inner_text().strip() == "Auto", "a new chat's chip shows Auto")
    page.locator("#workModeBtn").click()
    page.wait_for_selector("#workModeMenu.open", timeout=2000)
    model_items = page.locator("#workModeMenu [data-model-pref]")
    check(page.locator("#workModeMenu [data-profile]").count() == 4 and model_items.count() >= 2
          and model_items.first.get_attribute("data-model-pref") == "",
          "work-mode chip menu: Mode (4) and Model sections, Auto first")
    page.locator('#workModeMenu [data-profile="developer"]').click()
    check(page.evaluate("document.getElementById('profileSelect').value") == "developer"
          and page.locator("#workModeLabel").inner_text().strip() == "Developer · Auto", "work-mode chip sets #profileSelect")
    page.locator("#workModeBtn").click()
    page.locator('#workModeMenu [data-profile="general"]').click()

    # drafts: a second chat with one message, a draft in it, away and back
    page.fill("#promptInput", "second chat for drafts")
    page.keyboard.press("Enter")
    page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
    page.wait_for_timeout(600)
    draft_sid = page.evaluate("(async () => (await import('/assets/state.js')).state.sessionId)()")
    page.fill("#promptInput", "half-written draft")
    page.wait_for_timeout(600)  # debounce
    page.locator("#newChatBtn").click()
    page.wait_for_timeout(300)
    check(page.input_value("#promptInput") == "", "a new chat starts with an empty composer")
    page.locator(f'#sessionList .session-item[data-sid="{draft_sid}"] .session-open, #sessionList [data-sid="{draft_sid}"]').first.click()
    try:
        page.wait_for_function("document.getElementById('promptInput').value === 'half-written draft'", timeout=5000)
        check(True, "the draft comes back when its chat is opened again")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the draft comes back when its chat is opened again ({exc})")

    # the chat's own model (#149): saved with the chat, a new chat on Auto, back when the chat is opened again
    try:
        page.locator("#workModeBtn").click()
        page.wait_for_selector("#workModeMenu.open", timeout=2000)
        first = page.locator('#workModeMenu [data-model-pref]:not([data-model-pref=""])').first
        model_id = first.get_attribute("data-model-pref")
        model_name = first.locator(".wm-label").inner_text().strip()
        variant_before = page.evaluate("document.getElementById('variantSelect').value")
        first.click()
        page.wait_for_function(f"document.getElementById('workModeLabel').textContent.trim() === {model_name!r}", timeout=3000)
        saved = page.evaluate("""async (sid) => { const { apiFetch } = await import('/assets/api.js');
            return (await (await apiFetch('/api/sessions/' + encodeURIComponent(sid))).json()).model_pref; }""", draft_sid)
        check(saved == model_id, f"choosing a model saves it for this chat ({saved!r})")
        check(page.evaluate("document.getElementById('variantSelect').value") == variant_before and not variant_posts,
              "the chat's model leaves the node default alone (no /api/gpu/variant)")
        page.locator("#newChatBtn").click()
        page.wait_for_timeout(300)
        check(page.locator("#workModeLabel").inner_text().strip() == "Auto", "a brand-new chat starts on Auto")
        page.locator(f'#sessionList .session-item[data-sid="{draft_sid}"] .session-open, #sessionList [data-sid="{draft_sid}"]').first.click()
        page.wait_for_function(f"document.getElementById('workModeLabel').textContent.trim() === {model_name!r}", timeout=5000)
        check(True, "switching back to a chat restores its model")
        page.locator("#workModeBtn").click()
        page.locator('#workModeMenu [data-model-pref=""]').click()
        page.wait_for_function("document.getElementById('workModeLabel').textContent.trim() === 'Auto'", timeout=3000)
        # a chat with no message yet: the choice waits beside its draft and is saved with the first turn
        page.locator("#newChatBtn").click()
        page.wait_for_timeout(300)
        new_sid = page.evaluate("(async () => (await import('/assets/state.js')).state.sessionId)()")
        page.locator("#workModeBtn").click()
        page.locator(f'#workModeMenu [data-model-pref="{model_id}"]').click()
        pending = page.evaluate(f"localStorage.getItem('lm_model_pref:{new_sid}')")
        check(pending is not None and model_id in pending, "a new chat's model waits beside its draft (no request yet)")
        page.fill("#promptInput", "first message with a chosen model")
        page.keyboard.press("Enter")
        page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
        page.wait_for_timeout(500)
        saved_new = page.evaluate("""async (sid) => { const { apiFetch } = await import('/assets/api.js');
            return (await (await apiFetch('/api/sessions/' + encodeURIComponent(sid))).json()).model_pref; }""", new_sid)
        check(saved_new == model_id and page.evaluate(f"localStorage.getItem('lm_model_pref:{new_sid}')") is None,
              f"the first turn saves the new chat's model ({saved_new!r})")
        check('"model_pref"' in stream_bodies[-1], "the first request carries the new chat's pending model")
        page.fill("#promptInput", "second message, model already saved")
        page.keyboard.press("Enter")
        page.wait_for_selector(".msg .ribbon-row.done >> nth=-1", timeout=30000)
        page.wait_for_timeout(300)
        check('"model_pref"' not in stream_bodies[-1], "once saved, the server's choice applies (not this device's copy)")
        page.evaluate("document.getElementById('appShell').classList.remove('canvas-open')")  # the sidebar back
        page.locator(f'#sessionList .session-item[data-sid="{draft_sid}"] .session-open, #sessionList [data-sid="{draft_sid}"]').first.click()
        page.wait_for_function("document.getElementById('workModeLabel').textContent.trim() === 'Auto'", timeout=5000)
    except Exception as exc:  # noqa: BLE001
        check(False, f"the chat's own model ({exc})")

    # resend: the stream fails (409), the prompt is kept, Resend sends it once
    page.fill("#promptInput", "")
    page.route("**/api/run/stream", lambda route: route.fulfill(status=409, content_type="application/json",
                                                               body='{"detail": "An answer is already being generated."}'))
    page.fill("#promptInput", "resend this please")
    page.keyboard.press("Enter")
    try:
        page.wait_for_selector("#composerResend:not([hidden])", timeout=5000)
        check(page.input_value("#promptInput") == "resend this please", "a failed send keeps the prompt")
    except Exception as exc:  # noqa: BLE001
        check(False, f"a failed send offers Resend ({exc})")
    page.unroute("**/api/run/stream")
    page.fill("#promptInput", "")
    page.locator("#resendBtn").dblclick()  # a double click must not send twice
    page.wait_for_timeout(300)
    page.wait_for_selector(".msg .ribbon-row.done >> nth=-1", timeout=30000)
    sent = page.locator(".msg.user .user-text", has_text="resend this please").count()
    check(sent == 1 and page.locator("#composerResend[hidden]").count() == 1, f"Resend sends the prompt once ({sent})")
    has_draft = page.evaluate(f"localStorage.getItem('lm_draft:{draft_sid}')")
    check(has_draft is None, "sending clears the chat's draft")
    page.screenshot(path=f"{SHOTS}/composer.png")

    # review fixes on #172: Esc on + after a pointer open, focus after Resend, no Resend for 422, Enter re-send
    # replaces the failed exchange, a dropped connection whose turn was saved is shown (not sent twice)
    page.locator("#toolsMenuBtn").click()
    page.keyboard.press("Escape")
    check(page.get_attribute("#toolsMenuBtn", "aria-expanded") == "false", "Esc closes a + menu opened with a pointer")
    page.route("**/api/run/stream", lambda route: route.fulfill(status=422, content_type="application/json",
                                                               body='{"detail": "prompt: field required"}'))
    page.fill("#promptInput", "invalid request")
    page.keyboard.press("Enter")
    page.wait_for_timeout(800)
    check(page.locator("#composerResend[hidden]").count() == 1 and page.input_value("#promptInput") == "invalid request",
          "a 422 keeps the prompt but offers no Resend")
    page.unroute("**/api/run/stream")
    page.route("**/api/run/stream", lambda route: route.fulfill(status=409, content_type="application/json",
                                                               body='{"detail": "An answer is already being generated."}'))
    page.fill("#promptInput", "enter again please")
    page.keyboard.press("Enter")
    page.wait_for_selector("#composerResend:not([hidden])", timeout=5000)
    page.unroute("**/api/run/stream")
    page.focus("#promptInput")
    page.keyboard.press("Enter")  # the kept prompt, sent again with Enter
    page.wait_for_timeout(300)
    # the chat already has finished replies: wait for this run to end (the send button leaves stop mode), or the
    # next step's New chat is refused while it is still running
    page.wait_for_selector("#sendBtn:not(.stop-mode)", timeout=30000)
    page.wait_for_selector(".msg .ribbon-row.done >> nth=-1", timeout=30000)
    sent = page.locator(".msg.user .user-text", has_text="enter again please").count()
    check(sent == 1, f"Enter after a failure replaces the failed exchange ({sent})")

    page.locator("#newChatBtn").click()
    page.wait_for_timeout(300)
    offline_sid = page.evaluate("(async () => (await import('/assets/state.js')).state.sessionId)()")
    page.route("**/api/run/stream", lambda route: route.abort())
    page.fill("#promptInput", "saved while offline")
    page.keyboard.press("Enter")
    try:
        page.wait_for_selector("#composerResend:not([hidden])", timeout=15000)
        page.unroute("**/api/run/stream")
        sid = page.evaluate("(async () => (await import('/assets/state.js')).state.sessionId)()")
        page.evaluate("""async (sid) => { const { apiFetch } = await import('/assets/api.js');
            const r = await apiFetch('/api/run/stream', { method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ prompt: 'saved while offline', session_id: sid }) });
            await r.text(); }""", sid)
        page.locator("#resendBtn").click()
        page.wait_for_timeout(1500)
        check(page.evaluate("document.activeElement.id") == "promptInput", "Resend gives the focus back to the input")
        sent = page.locator(".msg.user .user-text", has_text="saved while offline").count()
        check(sent == 1 and page.locator("#composerResend[hidden]").count() == 1,
              f"Resend after a dropped connection shows the saved turn instead of sending twice ({sent})")
    except Exception as exc:  # noqa: BLE001
        page.unroute("**/api/run/stream")
        check(False, f"Resend after a dropped connection ({exc})")

    # zero lost turns: an answer that did not complete keeps its question, says why and offers Retry; Retry (or the
    # same question sent again) replaces the interrupted exchange, never a second copy of the question
    try:
        page.locator("#newChatBtn").click()
        page.wait_for_timeout(300)
        cut_sse = ('event: token\ndata: {"index": 0, "total": 1, "role": "writer", "text": "Half an answer"}\n\n'
                   'event: cancelled\ndata: {"message": "Generation cancelled by user."}\n\n')
        page.route("**/api/run/stream", lambda route: route.fulfill(status=200, content_type="text/event-stream",
                                                                   body=cut_sse))
        page.fill("#promptInput", "question cut short")
        page.keyboard.press("Enter")
        page.wait_for_selector(".msg[data-interrupted='1'] .interrupted-note .interrupted-retry", timeout=8000)
        page.unroute("**/api/run/stream")
        cut = page.locator(".msg[data-interrupted='1']").last
        check("Half an answer" in cut.locator(".answer").inner_text() and cut.locator(".regen-msg-btn").count() == 0,
              "a stopped answer keeps its text, says it did not complete and offers Retry (not Regenerate)")
        cut.locator(".interrupted-retry").click()
        page.wait_for_selector(".msg .ribbon-row.done >> nth=-1", timeout=30000)
        page.wait_for_timeout(300)
        n = page.locator(".msg.user .user-text", has_text="question cut short").count()
        check(n == 1 and page.locator(".msg[data-interrupted='1']").count() == 0,
              f"Retry replaces the interrupted exchange ({n} question)")
        # reopened after a restart: the saved mark is shown with Retry on the last exchange
        cut_sid = page.evaluate("(async () => (await import('/assets/state.js')).state.sessionId)()")

        def as_interrupted(route):
            data = route.fetch().json()
            last = data["messages"][-1]
            last.update(content="Half", in_progress=False,
                        telemetry={"interrupted": {"reason": "restart"}, "run_id": "smoke"})
            route.fulfill(json=data)

        page.route(f"**/api/sessions/{cut_sid}", as_interrupted)
        page.evaluate("""async (sid) => { const { restoreSession } = await import('/assets/chat-history.js');
            await restoreSession(sid); }""", cut_sid)
        page.unroute(f"**/api/sessions/{cut_sid}")
        note = page.locator(".msg[data-interrupted='1'] .interrupted-note")
        check(note.count() == 1 and note.locator(".interrupted-retry").count() == 1
              and page.locator(".msg.user .user-text", has_text="question cut short").count() == 1,
              "a reopened chat shows the kept question once and its interrupted answer with Retry")
        for w in (411, 820):  # the note and Retry fit the Fold's cover and opened screens
            page.set_viewport_size({"width": w, "height": 860})
            page.wait_for_timeout(150)
            box = note.bounding_box()
            check(box is not None and box["x"] >= 0 and box["x"] + box["width"] <= w + 1
                  and page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"),
                  f"the interrupted note fits at {w}px")
        page.set_viewport_size({"width": 1280, "height": 860})
    except Exception as exc:  # noqa: BLE001
        page.unroute("**/api/run/stream")
        check(False, f"an interrupted answer keeps its question ({exc})")

    # drafts of deleted chats go (open or not); a draft in a brand-new chat survives a reload
    # two chats of its own (CI starts from an empty database): one left behind, one open
    def new_chat_with_turn(prompt):
        page.locator("#newChatBtn").click()
        page.wait_for_timeout(300)
        page.fill("#promptInput", prompt)
        page.keyboard.press("Enter")
        page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
        sid = page.evaluate("(async () => (await import('/assets/state.js')).state.sessionId)()")
        page.wait_for_selector(f'#sessionList .session-item[data-sid="{sid}"]', timeout=10000)
        return sid

    other_sid = new_chat_with_turn("chat left behind")
    open_sid = new_chat_with_turn("chat kept open")
    page.evaluate("(sid) => localStorage.setItem('lm_draft:' + sid, JSON.stringify({ text: 'orphan', at: Date.now() }))", other_sid)
    page.locator(f'#sessionList .session-item[data-sid="{other_sid}"] .session-more').click()
    page.locator(".session-menu-item", has_text="Delete").click()
    page.wait_for_selector(f'#sessionList .session-item[data-sid="{other_sid}"]', state="detached", timeout=8000)
    check(page.evaluate(f"localStorage.getItem('lm_draft:{other_sid}')") is None, "deleting a chat that is not open drops its draft")
    page.fill("#promptInput", "draft of a chat about to go")
    page.wait_for_timeout(600)
    page.locator(f'#sessionList .session-item[data-sid="{open_sid}"] .session-more').click()
    page.locator(".session-menu-item", has_text="Delete").click()
    page.wait_for_timeout(1000)
    check(page.evaluate(f"localStorage.getItem('lm_draft:{open_sid}')") is None and page.input_value("#promptInput") == "",
          "deleting the open chat drops its draft and empties the box")
    page.locator("#newChatBtn").click()
    new_sid = page.evaluate("(async () => (await import('/assets/state.js')).state.sessionId)()")
    page.fill("#promptInput", "typed in a brand-new chat")
    page.wait_for_timeout(700)
    page.reload(wait_until="networkidle")
    try:
        page.wait_for_function("document.getElementById('promptInput').value === 'typed in a brand-new chat'", timeout=6000)
        check(True, "a draft in a brand-new chat survives a reload")
    except Exception as exc:  # noqa: BLE001
        check(False, f"a draft in a brand-new chat survives a reload ({exc})")
    page.fill("#promptInput", "")
    page.wait_for_timeout(600)

    # Projects (#152, step 2): create one, move a chat in (both lists follow), the composer chip (on and removed),
    # delete the project (its chats are kept). Fetches carry the token: CI also runs this with one.
    api_json = """async (url) => {
        const r = await fetch(url, {headers: {Authorization: 'Bearer ' + (localStorage.getItem('localmesh_token') || '')}});
        return r.ok ? r.json() : {status: r.status};
    }"""
    state_sid = "(async () => (await import('/assets/state.js')).state.sessionId)()"
    page.evaluate("document.getElementById('appShell').classList.remove('sidebar-collapsed')")
    move_sid = new_chat_with_turn("smoke chat to move")
    add_btn = page.locator("#sessionList .side-section-add")
    add_btn.click()
    page.wait_for_selector(".pdlg", timeout=3000)
    page.wait_for_timeout(100)
    check(page.evaluate("document.activeElement.id") == "projNameInput", "New project dialog: the focus goes to the name")
    for _ in range(12):
        page.keyboard.press("Tab")
    check(page.evaluate("!!document.activeElement.closest('.pdlg')"), "New project dialog: Tab stays inside")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator(".pdlg").count() == 0
          and page.evaluate("document.activeElement.classList.contains('side-section-add')"),
          "New project dialog: Esc closes it and the focus goes back to +")
    add_btn.click()
    page.fill("#projNameInput", "Smoke project")
    pressed = page.eval_on_selector_all(".proj-swatch", "els => els.map((e) => e.getAttribute('aria-pressed'))")
    page.locator('.proj-swatch[data-color="am"]').click()
    pressed_after = page.get_attribute('.proj-swatch[data-color="am"]', "aria-pressed")
    check(pressed.count("true") == 1 and pressed_after == "true", "colour swatches report aria-pressed")
    sw_h = page.eval_on_selector(".proj-swatch", "el => el.getBoundingClientRect().height")
    check(sw_h >= 44, f"colour swatches are 44 px ({sw_h})")
    page.locator('.pdlg [data-action="save"]').click()
    try:
        page.wait_for_selector(".app-shell.view-project .project-home h1", timeout=8000)
        check(page.locator(".project-home h1").inner_text().strip() == "Smoke project", "creating a project opens its home")
    except Exception as exc:  # noqa: BLE001
        check(False, f"creating a project opens its home ({exc})")
    projs = page.evaluate(api_json, "/api/projects").get("projects", [])
    proj = next((x for x in projs if x["name"] == "Smoke project"), None)
    check(proj is not None and proj["color"] == "am", "the project is stored with its colour")
    pid = proj["project_id"] if proj else ""
    check(page.locator(f'#sessionList .proj-row[data-pid="{pid}"]').count() == 1, "the project is listed in the sidebar")
    check(page.locator("#projectChip .proj-chip").count() == 1, "the project home's composer carries the project chip")

    # Sources (#153, step 5): the tab, an upload that is read, a scanned PDF that is not (with Replace / Remove),
    # the Link folder dialog (Esc gives the focus back), and the tab at 411 px (no overflow, 44 px targets)
    page.locator("#phTab-sources").click()
    page.wait_for_selector(".ph-panel-sources .src-upload", timeout=5000)
    check(page.get_attribute("#phTab-sources", "aria-selected") == "true" and page.locator(".ph-panel-chat").count() == 0,
          "Sources tab: selected, the chats panel hidden")
    page.focus("#phTab-sources")
    page.keyboard.press("ArrowLeft")
    check(page.evaluate("document.activeElement.id") == "phTab-results" and page.get_attribute("#phTab-results", "aria-selected") == "true",
          "project tabs: the arrow keys move between them")
    page.keyboard.press("ArrowRight")
    page.wait_for_selector(".ph-panel-sources .src-upload", timeout=5000)
    page.locator(".ph-panel-sources .src-file").set_input_files(
        files=[{"name": "note-cucina.md", "mimeType": "text/markdown", "buffer": "Il piano di lavoro e in quarzo.".encode()}])
    try:
        page.wait_for_selector('.ph-panel-sources .src-row.src-ready', timeout=10000)
        check(True, "Sources: an uploaded file is listed as Ready")
    except Exception as exc:  # noqa: BLE001
        check(False, f"Sources: an uploaded file is listed as Ready ({exc})")
    scanned = b""
    try:
        import io as _io

        from pypdf import PdfWriter

        _w = PdfWriter()
        _w.add_blank_page(width=595, height=842)
        _buf = _io.BytesIO()
        _w.write(_buf)
        scanned = _buf.getvalue()
    except ImportError:
        pass
    if scanned:
        page.locator(".ph-panel-sources .src-file").set_input_files(
            files=[{"name": "planimetria.pdf", "mimeType": "application/pdf", "buffer": scanned}])
        try:
            page.wait_for_selector('.ph-panel-sources .src-row.src-unreadable [data-action="replace"]', timeout=10000)
            check(True, "Sources: a scanned PDF is Unreadable, with Replace and Remove")
        except Exception as exc:  # noqa: BLE001
            check(False, f"Sources: a scanned PDF is Unreadable ({exc})")
    if scanned:
        # Replace with a file over the limit: refused here, before sending; the old source stays and nothing is
        # announced as replaced
        too_big = b"a" * (int(page.evaluate(api_json, f"/api/projects/{pid}/sources").get("max_upload_bytes", 0)) + 1)
        page.locator('.ph-panel-sources .src-row.src-unreadable .src-row-actions input[type="file"]').set_input_files(
            files=[{"name": "troppo.txt", "mimeType": "text/plain", "buffer": too_big}])
        page.wait_for_timeout(600)
        toasts = page.locator("#toastWrap .toast").all_inner_texts()
        check(any("troppo.txt" in x and "MB" in x for x in toasts), f"Sources: a file over the limit is named, not sent ({toasts[-1:]})")
        check("replaced" not in page.inner_text("#liveRegion").lower()
              and page.locator(".ph-panel-sources .src-row.src-unreadable").count() == 1,
              "Sources: a failed Replace keeps the old source and announces nothing")
    # numbers follow the UI language, not the page's lang attribute
    nums = page.evaluate("""async () => { const m = await import('/assets/project-sources.js');
        const old = document.documentElement.lang; document.documentElement.lang = 'de';
        try { return m.stateText({ state: 'partial', kind: 'file', detail: { rows_read: 5000, rows_total: 7200 } }).detail; }
        finally { document.documentElement.lang = old; } }""")
    check(nums == "5,000 rows of 7,200", f"Sources: numbers in the UI language ({nums})")
    # a project chat searches its sources, always: the Knowledge base switch is replaced by a fixed chip
    check(page.locator('#activeModeChips [data-mode="projectSources"]').count() == 1
          and page.locator('#activeModeChips [data-mode="useKbToggle"]').count() == 0
          and page.get_attribute('[data-toggle="useKbToggle"]', "aria-disabled") == "true",
          "project chat: 'Project sources (always on)' in place of the Knowledge base switch")
    srcs = page.evaluate(api_json, f"/api/projects/{pid}/sources")
    states = sorted(x["state"] for x in srcs.get("sources", []))
    check(states == (["ready", "unreadable"] if scanned else ["ready"]), f"Sources: the server agrees ({states})")
    check(page.locator("#phTab-sources .ph-tab-n").inner_text().strip() == str(len(states)), "Sources: the tab shows the count")
    link_btn = page.locator(".ph-panel-sources .src-link")
    link_btn.click()
    page.wait_for_selector(".pdlg-link-folder", timeout=3000)
    page.wait_for_timeout(100)
    check(page.evaluate("!!document.activeElement.closest('.pdlg-link-folder')"), "Link folder dialog: it takes the focus")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator(".pdlg-link-folder").count() == 0
          and page.evaluate("document.activeElement.classList.contains('src-link')"),
          "Link folder dialog: Esc closes it and the focus goes back")
    page.screenshot(path=f"{SHOTS}/project-sources.png")
    page.set_viewport_size({"width": 411, "height": 880})
    page.wait_for_timeout(400)
    over = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    small = page.evaluate("""[...document.querySelectorAll('.ph-panel-sources button, .ph-tab')]
        .filter((b) => b.getClientRects().length).map((b) => b.getBoundingClientRect())
        .filter((r) => r.height < 44 || r.width < 44).length""")
    check(not over and small == 0, f"Sources at 411 px: no horizontal overflow, 44 px targets ({over}, {small} small)")
    page.screenshot(path=f"{SHOTS}/project-sources-411.png")
    page.set_viewport_size({"width": 1280, "height": 860})
    page.wait_for_timeout(300)
    page.locator("#phTab-chat").click()

    # Export (#154): ⋯ → Export… opens the dialog with its switches (role=switch, the chats one locked, Results
    # off by default), the fixed "never in the archive" note; Tab stays inside, Esc gives the focus back to ⋯
    page.locator(".project-home .ph-more").click()
    page.locator('.session-menu-item[data-action="export"]').click()
    try:
        page.wait_for_selector(".pdlg-export .exp-row", timeout=8000)
        check(True, "Export dialog: it opens from the project's ⋯ menu with its switches")
    except Exception as exc:  # noqa: BLE001
        check(False, f"Export dialog: it opens from the project's ⋯ menu ({exc})")
    page.wait_for_timeout(150)
    check(page.evaluate("!!document.activeElement.closest('.pdlg-export')"), "Export dialog: it takes the focus")
    sw = page.evaluate("""[...document.querySelectorAll('.pdlg-export .exp-switch')].map((b) => ({
        key: b.closest('.exp-row').dataset.key, role: b.getAttribute('role'), on: b.getAttribute('aria-checked'),
        locked: b.getAttribute('aria-disabled') }))""")
    by_key = {x["key"]: x for x in sw}
    check(all(x["role"] == "switch" for x in sw) and by_key.get("chats", {}).get("locked") == "true"
          and by_key.get("chats", {}).get("on") == "true", f"Export dialog: role=switch, the chats one locked on ({sw})")
    check(by_key.get("results", {}).get("on") == "false" and by_key.get("uploaded_files", {}).get("on") == "true",
          "Export dialog: Results (code agent) is off by default, uploaded files on")
    check(page.locator(".pdlg-export .exp-never").count() == 1 and page.locator(".pdlg-export .exp-total").inner_text().strip() != "",
          "Export dialog: the fixed 'never in the archive' note and the total size")
    page.locator('.pdlg-export .exp-row[data-key="chats"] .exp-switch').click(force=True)
    check(page.get_attribute('.pdlg-export .exp-row[data-key="chats"] .exp-switch', "aria-checked") == "true",
          "Export dialog: the locked switch does not turn off")
    for _ in range(20):
        page.keyboard.press("Tab")
    check(page.evaluate("!!document.activeElement.closest('.pdlg-export')"), "Export dialog: Tab stays inside")
    for vw, vh in ((411, 880), (820, 900), (1440, 900)):
        page.set_viewport_size({"width": vw, "height": vh})
        page.wait_for_timeout(250)
        over = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
        out = page.evaluate("""(() => { const r = document.querySelector('.pdlg-export').getBoundingClientRect();
            return r.left < 0 || r.right > window.innerWidth + 0.5; })()""")
        small = page.evaluate("""[...document.querySelectorAll('.pdlg-export button')].filter((b) => b.getClientRects().length)
            .map((b) => b.getBoundingClientRect()).filter((r) => r.height < 44 || r.width < 44).length""")
        check(not over and not out and small == 0,
              f"Export dialog at {vw} px: no overflow, inside the screen, 44 px targets ({over}, {out}, {small} small)")
        page.screenshot(path=f"{SHOTS}/export-{vw}.png")
    page.set_viewport_size({"width": 1280, "height": 860})
    page.wait_for_timeout(200)
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator(".pdlg-export").count() == 0 and page.evaluate("document.activeElement.classList.contains('ph-more')"),
          "Export dialog: Esc closes it and the focus goes back to ⋯")
    # the header's Export button (desktop) makes the archive: a job, then Download and its SHA-256
    page.locator(".project-home .ph-export").click()
    page.wait_for_selector('.pdlg-export [data-action="create"]', timeout=8000)
    page.locator('.pdlg-export [data-action="create"]').click()
    export_zip = None
    try:
        page.wait_for_selector('.pdlg-export [data-action="download"]', timeout=20000)
        page.wait_for_timeout(300)  # the live region speaks after a short delay
        sha = page.input_value(".pdlg-export .exp-sha")
        check(len(sha) == 64 and all(c in "0123456789abcdef" for c in sha), "Export: the archive is made, with its SHA-256")
        check(page.evaluate("document.activeElement.dataset.action") == "download", "Export: the focus goes to Download")
        check("archive" in page.inner_text("#liveRegion").lower() or "archivio" in page.inner_text("#liveRegion").lower(),
              "Export: the result is announced in the live region")
        with page.expect_download(timeout=10000) as dl:
            page.locator('.pdlg-export [data-action="download"]').click()
        name = dl.value.suggested_filename
        check(name.startswith("localmesh-smoke-project-") and name.endswith(".zip"), f"Export: Download saves {name}")
        export_zip = dl.value.path()  # restored below, once its project is gone
    except Exception as exc:  # noqa: BLE001
        check(False, f"Export: the archive is made and downloaded ({exc})")
    jobs = page.evaluate(api_json, "/api/jobs").get("jobs", [])
    check(any(j.get("kind") == "export" and j.get("status") == "completed" for j in jobs), "Export: Activity lists the job")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)

    # move a chat in from its ⋯ menu: it leaves "Chats without a project" and is listed in the project
    page.locator(f'#sessionList .session-item[data-sid="{move_sid}"] .session-more').click()
    page.locator('.session-menu-item[data-action="folder"]').click()
    page.wait_for_selector(".pdlg-move", timeout=3000)
    page.locator(".pdlg-move .pdlg-choice", has_text="Smoke project").click()
    page.locator('.pdlg-move [data-action="move"]').click()
    try:
        page.wait_for_selector(f'#sessionList .session-item[data-sid="{move_sid}"]', state="detached", timeout=8000)
        page.wait_for_selector(f'.ph-list .session-item[data-sid="{move_sid}"]', timeout=8000)
        check(True, "moving a chat updates both lists (sidebar and project home)")
    except Exception as exc:  # noqa: BLE001
        check(False, f"moving a chat updates both lists ({exc})")
    in_proj = [x["session_id"] for x in page.evaluate(api_json, f"/api/sessions?project={pid}").get("sessions", [])]
    no_proj = [x["session_id"] for x in page.evaluate(api_json, "/api/sessions?project=none&limit=200").get("sessions", [])]
    check(move_sid in in_proj and move_sid not in no_proj, "the server lists the moved chat in the project only")

    # a message from the project home starts a chat inside the project, with the breadcrumb
    page.fill("#promptInput", "smoke chat born in the project")
    page.keyboard.press("Enter")
    page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
    born_sid = page.evaluate(state_sid)
    page.wait_for_timeout(800)
    born = page.evaluate(api_json, f"/api/sessions/{born_sid}")
    check(born.get("project_id") == pid, "a chat started with the project chip is created in the project")
    check(page.locator("#topbarCrumb").is_visible() and "Smoke project" in page.locator("#topbarCrumb").inner_text(),
          "the top bar shows the project breadcrumb")

    # Citations (#153, step 7): numbers only for given excerpts, source chips (uncited ones too), the excerpt sheet or
    # panel with the keyboard, the faithfulness line after the file changed, after a reload, and at 411 px. The demo
    # backend cites [1] and [2] of the excerpts it is given, plus a stray [7] that must stay text.
    upload_src = """async ([pid, name, text]) => {
        const fd = new FormData(); fd.append('file', new Blob([text]), name);
        const r = await fetch('/api/projects/' + pid + '/sources', {method: 'POST', body: fd,
            headers: {Authorization: 'Bearer ' + (localStorage.getItem('localmesh_token') || '')}});
        return r.ok ? (await r.json()).sources[0] : {status: r.status};
    }"""
    prev_src = page.evaluate(upload_src, [pid, "preventivo.txt", "Piano in quarzo bianco, sviluppo 4,20 m, posa inclusa: 2.340 euro."])
    page.evaluate(upload_src, [pid, "smaltimento.txt", "Lo smaltimento del vecchio piano in quarzo non e compreso: 180 euro."])
    page.fill("#promptInput", "quanto costa il piano in quarzo?")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelectorAll('.msg .ribbon-row.done').length >= 2", timeout=30000)
    page.wait_for_timeout(500)
    last = page.locator("#feedInner .msg").last  # the earlier answer of this chat may cite a source too
    nums = last.locator(".answer .cite-num").all_inner_texts()
    answer_text = last.locator(".answer").inner_text()
    check(nums == ["1", "2"] and "[7]" in answer_text and last.locator('.answer .cite-num[data-n="7"]').count() == 0,
          f"citations: [1] and [2] are buttons, [7] with 3 excerpts stays text ({nums})")
    chip_ns = last.locator(".cite-chips .cite-chip").evaluate_all("(bs) => bs.map((b) => b.dataset.n)")
    check(chip_ns == ["1", "2", "3"] and last.locator('.answer .cite-num[data-n="3"]').count() == 0,
          f"citations: the chips list every excerpt, the uncited one too ({chip_ns})")
    if scanned:
        check(last.locator(".kb-notice-unreadable").count() == 1 and "planimetria.pdf" in last.locator(".kb-notice-unreadable").inner_text(),
              "citations: an unreadable source is a notice of its own, with the real citations")
    cite = last.locator('.answer .cite-num[data-n="1"]')
    box = cite.bounding_box() or {"width": 0, "height": 0}
    check(box["width"] >= 24 and box["height"] >= 24 and (cite.get_attribute("aria-label") or "").startswith("Source 1: "),
          f"citations: a number is a 24x24 button named after its source ({box['width']}x{box['height']})")
    # keyboard: Tab from the last number reaches the first chip, Enter opens the excerpt, Esc gives the focus back
    last.locator('.answer .cite-num[data-n="2"]').focus()
    page.keyboard.press("Tab")
    on_chip = last.locator('.cite-chip[data-n="1"]').evaluate("(e) => e === document.activeElement")
    page.keyboard.press("Enter")
    try:
        page.wait_for_selector("#citePane:not([hidden]) .cite-excerpt mark", timeout=5000)
        opened = True
    except Exception:  # noqa: BLE001
        opened = False
    check(on_chip and opened and page.evaluate("document.activeElement.classList.contains('cite-close')")
          and "Source 1 of 3" in page.inner_text("#citePane"),
          "citations: Tab to a chip, Enter opens the excerpt with the focus on ×")
    check(page.locator(".cite-faith-unchanged").count() == 1, "citations: an unchanged file says so")
    check(page.evaluate("document.querySelector('.app-shell').classList.contains('cite-open')")
          and page.locator("#canvasPane").evaluate("(e) => getComputedStyle(e).display") == "none",
          "citations: on desktop the excerpt is a side panel in the Canvas slot")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator("#citePane").is_hidden() and last.locator('.cite-chip[data-n="1"]').evaluate("(e) => e === document.activeElement"),
          "citations: Esc closes the excerpt and the focus goes back to the chip")
    last.locator(".ctx-btn").click()
    page.wait_for_selector("#citePane:not([hidden]) .ctx-privacy", timeout=5000)
    ctx_text = page.inner_text("#citePane")
    check("Project sources" in ctx_text and "No data left your nodes" in ctx_text
          and page.locator("#citePane .ctx-excerpt").count() == 3,
          "Context used: the project's sources with the same numbers, and the privacy line")
    page.keyboard.press("Escape")
    # the file changes (Replace: a newer version with the same name): after a reload the chips come back from the
    # history, and the excerpt says the file changed while still showing the version the answer read
    page.evaluate(upload_src, [pid, "preventivo.txt", "Piano in quarzo bianco, sviluppo 4,20 m, posa inclusa: 2.900 euro."])
    page.evaluate("""async ([pid, ref]) => fetch('/api/projects/' + pid + '/sources/' + ref, {method: 'DELETE',
        headers: {Authorization: 'Bearer ' + (localStorage.getItem('localmesh_token') || '')}})""", [pid, prev_src.get("source_ref", "")])
    page.reload(wait_until="networkidle")
    page.evaluate("document.getElementById('appShell').classList.remove('sidebar-collapsed')")
    try:
        page.wait_for_function("document.querySelectorAll('#feedInner .cite-chips').length >= 2", timeout=8000)
        last = page.locator("#feedInner .msg").last
        check(last.locator(".answer .cite-num").all_inner_texts() == ["1", "2"]
              and last.locator(".cite-chips .cite-chip").count() == 3, "citations: numbers and chips come back after a reload")
    except Exception as exc:  # noqa: BLE001
        check(False, f"citations: numbers and chips come back after a reload ({exc})")
    last.locator(".cite-chip", has_text="preventivo.txt").click()
    try:
        page.wait_for_selector("#citePane .cite-faith-changed", timeout=5000)
        check("changed after this answer" in page.inner_text("#citePane") and "2.340" in page.inner_text("#citePane .cite-excerpt"),
              "citations: a changed file says so and shows the excerpt the answer read")
    except Exception as exc:  # noqa: BLE001
        check(False, f"citations: a changed file says so ({exc})")
    # 411 px (Galaxy Z Fold cover): the excerpt is a bottom sheet, no horizontal overflow, 44 px chips
    page.set_viewport_size({"width": 411, "height": 880})
    page.wait_for_timeout(400)
    check(page.locator("#citePane").is_hidden(), "citations: crossing 1024 px closes the side panel")
    last.locator(".cite-chip").first.click()
    page.wait_for_selector("#citePane:not([hidden]) .cite-excerpt", timeout=5000)
    page.wait_for_timeout(400)  # the sheet slides up
    sheet = page.evaluate("""(() => { const p = document.getElementById('citePane'); const r = p.getBoundingClientRect();
        return {role: p.getAttribute('role'), modal: p.getAttribute('aria-modal'), bottom: Math.round(r.bottom), top: r.top}; })()""")
    over = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    small = page.evaluate("""[...document.querySelectorAll('.cite-chip, #citePane button')].filter((b) => b.getClientRects().length)
        .map((b) => b.getBoundingClientRect()).filter((r) => r.height < 44).length""")
    check(sheet["role"] == "dialog" and sheet["modal"] == "true" and sheet["bottom"] == 880 and sheet["top"] >= 44
          and not over and small == 0, f"citations at 411 px: a bottom sheet, no overflow, 44 px targets ({sheet}, {over}, {small})")
    page.screenshot(path=f"{SHOTS}/citations-411.png")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator("#citePane").is_hidden() and page.evaluate("document.activeElement.classList.contains('cite-chip')"),
          "citations at 411 px: Esc closes the sheet and the focus goes back")
    page.set_viewport_size({"width": 1280, "height": 860})
    page.wait_for_timeout(300)

    # removing the chip starts a chat with no project
    page.locator(f'#sessionList .proj-row[data-pid="{pid}"] .proj-open').click()
    page.wait_for_selector("#projectChip .proj-chip", timeout=5000)
    page.locator("#projectChip .chip-x").click()
    check(page.locator("#projectChip .proj-chip").count() == 0 and page.evaluate("document.activeElement.id") == "promptInput",
          "the project chip's × removes it (focus back in the message box)")
    page.fill("#promptInput", "smoke chat with the chip removed")
    page.keyboard.press("Enter")
    page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
    free_sid = page.evaluate(state_sid)
    page.wait_for_timeout(800)
    check(page.evaluate(api_json, f"/api/sessions/{free_sid}").get("project_id") is None,
          "removing the chip starts a chat with no project")
    try:
        page.wait_for_selector(f'#sessionList .session-item[data-sid="{free_sid}"]', timeout=8000)
        check(True, "the chat with no project is in Chats without a project")
    except Exception as exc:  # noqa: BLE001
        check(False, f"the chat with no project is in Chats without a project ({exc})")

    # delete the project from its home's ⋯ menu: "keep the chats" is the default and they come back
    page.locator(f'#sessionList .proj-row[data-pid="{pid}"] .proj-open').click()
    page.wait_for_selector(".project-home .ph-more", timeout=5000)
    page.locator(".project-home .ph-more").click()
    page.locator('.session-menu-item[data-action="delete"]').click()
    page.wait_for_selector(".pdlg-delete", timeout=3000)
    check(page.evaluate("document.querySelector('.pdlg-delete input[value=keep]').checked"), "deleting a project keeps its chats by default")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator(".pdlg").count() == 0 and page.evaluate("document.activeElement.classList.contains('ph-more')"),
          "Esc closes the delete dialog and the focus goes back to ⋯")
    page.locator(".project-home .ph-more").click()
    page.locator('.session-menu-item[data-action="delete"]').click()
    page.locator('.pdlg-delete [data-action="delete"]').click()
    try:
        page.wait_for_selector(f'#sessionList .proj-row[data-pid="{pid}"]', state="detached", timeout=8000)
        page.wait_for_selector(f'#sessionList .session-item[data-sid="{move_sid}"]', timeout=8000)
        check(True, "after the delete the project's chats are back in Chats without a project")
    except Exception as exc:  # noqa: BLE001
        check(False, f"after the delete the project's chats are back ({exc})")
    for sid_kept in (move_sid, born_sid):
        kept = page.evaluate(api_json, f"/api/sessions/{sid_kept}")
        check(kept.get("session_id") == sid_kept and kept.get("project_id") is None, f"chat {sid_kept} kept, with no project")
    page.screenshot(path=f"{SHOTS}/projects.png")

    # a project with no chats: its delete dialog hides the choice, so the focus goes to a visible control; archiving
    # it from its home takes the composer chip off it (a next chat is never created in an archived project)
    add_btn.click()
    page.fill("#projNameInput", "Smoke empty")
    page.locator('.pdlg [data-action="save"]').click()
    page.wait_for_selector(".app-shell.view-project .project-home h1", timeout=8000)
    page.wait_for_selector("#projectChip .proj-chip", timeout=5000)
    page.locator(".project-home .ph-more").click()
    page.locator('.session-menu-item[data-action="delete"]').click()
    page.wait_for_selector(".pdlg-delete", timeout=3000)
    page.wait_for_timeout(100)
    check(page.evaluate("(() => { const a = document.activeElement; return !!a && !!a.closest('.pdlg')"
                        " && a.getClientRects().length > 0 && a.name !== 'projDelChats'; })()"),
          "delete dialog of a project with no chats: the focus is on a visible control")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    page.locator(".project-home .ph-more").click()
    page.locator('.session-menu-item[data-action="archive"]').click()
    try:
        page.wait_for_selector(".app-shell.view-projects", timeout=8000)
        check(True, "archiving a project from its home goes to the Projects page")
    except Exception as exc:  # noqa: BLE001
        check(False, f"archiving a project from its home goes to the Projects page ({exc})")
    check(page.locator("#projectChip .proj-chip").count() == 0
          and page.evaluate("(async () => { const m = await import('/assets/state.js');"
                            " return m.state.newChatProject === null; })()"),
          "archiving a project takes the composer chip off it")

    # Restore (#154, step 10): the Projects page's ⋯ → "Restore from archive…" (File → Check → Restore). The archive
    # is the export made above, whose project was deleted since: the check adds it back, and a second check of the
    # same archive finds everything already there ("Nothing to restore").
    def open_restore():
        page.locator("#projectsPage .pp-more").click()
        page.locator('.session-menu-item[data-action="restore"]').click()
        page.wait_for_selector(".pdlg-restore .rst-pick", timeout=5000)
        page.wait_for_timeout(200)

    try:
        open_restore()
        check(True, "Restore dialog: it opens from the Projects page's ⋯ menu")
    except Exception as exc:  # noqa: BLE001
        check(False, f"Restore dialog: it opens from the Projects page's ⋯ menu ({exc})")
    check(page.evaluate("document.activeElement.dataset.action") == "pick", "Restore dialog: the focus goes to Choose an archive")
    check(page.locator(".pdlg-restore .rst-steps [aria-current=step]").count() == 1, "Restore dialog: the steps, the current one marked")
    for _ in range(12):
        page.keyboard.press("Tab")
    check(page.evaluate("!!document.activeElement.closest('.pdlg-restore')"), "Restore dialog: Tab stays inside")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator(".pdlg-restore").count() == 0 and page.evaluate("document.activeElement.classList.contains('pp-more')"),
          "Restore dialog: Esc closes it and the focus goes back to ⋯")
    if export_zip:
        open_restore()
        page.set_input_files("#rstFile", export_zip)
        try:
            page.wait_for_selector(".pdlg-restore .rst-checks", timeout=20000)
            check(True, "Restore: the archive is checked (dry run)")
        except Exception as exc:  # noqa: BLE001
            check(False, f"Restore: the archive is checked ({exc})")
        page.wait_for_timeout(300)
        go = page.locator('.pdlg-restore [data-action="restore"]')
        check(page.locator(".pdlg-restore .rst-checks li").count() == 3 and page.locator(".pdlg-restore .rst-dry").count() == 1,
              "Restore: the three checks and the dry-run note")
        check(go.count() == 1 and go.is_enabled() and any(ch.isdigit() for ch in go.inner_text()),
              f"Restore: 'Restore N items' is ready ({go.inner_text() if go.count() else ''})")
        check(page.evaluate("document.activeElement.dataset.action") == "restore", "Restore: the focus goes to Restore")
        for vw, vh in ((411, 880), (820, 900), (1440, 900)):
            page.set_viewport_size({"width": vw, "height": vh})
            page.wait_for_timeout(250)
            over = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            out = page.evaluate("""(() => { const r = document.querySelector('.pdlg-restore').getBoundingClientRect();
                return r.left < 0 || r.right > window.innerWidth + 0.5; })()""")
            small = page.evaluate("""[...document.querySelectorAll('.pdlg-restore button, .pdlg-restore .pdlg-choice')]
                .filter((b) => b.getClientRects().length).map((b) => b.getBoundingClientRect())
                .filter((r) => r.height < 44 || r.width < 44).length""")
            check(not over and not out and small == 0,
                  f"Restore dialog at {vw} px: no overflow, inside the screen, 44 px targets ({over}, {out}, {small} small)")
            page.screenshot(path=f"{SHOTS}/restore-{vw}.png")
        page.set_viewport_size({"width": 1280, "height": 860})
        page.wait_for_timeout(200)
        go.click()
        try:
            page.wait_for_selector(".pdlg-restore .exp-done", timeout=30000)
            page.wait_for_timeout(300)
            check(page.evaluate("document.activeElement.dataset.action") == "close", "Restore: done, the focus goes to Close")
            live = page.inner_text("#liveRegion").lower()
            check("restored" in live or "ripristinat" in live, "Restore: the result is announced in the live region")
        except Exception as exc:  # noqa: BLE001
            check(False, f"Restore: the archive is restored ({exc})")
        names = [p.get("name") for p in page.evaluate(api_json, "/api/projects").get("projects", [])]
        check("Smoke project" in names, f"Restore: the deleted project is back ({names})")
        jobs = page.evaluate(api_json, "/api/jobs").get("jobs", [])
        check(any(j.get("kind") == "restore" and j.get("status") == "completed" for j in jobs), "Restore: Activity lists the job")
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
        open_restore()
        page.set_input_files("#rstFile", export_zip)
        try:
            page.wait_for_selector(".pdlg-restore .rst-checks", timeout=20000)
            page.wait_for_timeout(200)
            go = page.locator('.pdlg-restore [data-action="restore"]')
            check(go.is_disabled() and page.locator(".pdlg-restore .rst-same").count() >= 1,
                  "Restore again: everything is already here, 'Restore' is disabled")
        except Exception as exc:  # noqa: BLE001
            check(False, f"Restore again: the second check ({exc})")
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
        # leave the node as it was (the token run shares this data folder): the restored project goes again
        restored = [p.get("project_id") for p in page.evaluate(api_json, "/api/projects").get("projects", [])
                    if p.get("name") == "Smoke project"]
        for rpid in restored:
            page.evaluate("""async (url) => { await fetch(url, {method: 'DELETE', headers: {Authorization: 'Bearer '
                + (localStorage.getItem('localmesh_token') || '')}}); }""", f"/api/projects/{rpid}?chats=keep")
        names = [p.get("name") for p in page.evaluate(api_json, "/api/projects").get("projects", [])]
        check("Smoke project" not in names, "Restore: the smoke leaves no restored project behind")

    # Items (#152, step 4): the project home's Media tab, "Add to project" in the Library viewer, unfiling, and a
    # chat's "Make a variant". The library item is seeded on disk (LOCALMESH_SMOKE_LIBRARY: the server's library
    # folder, e.g. ~/.localmesh/library of the CI runner); without it only the tabs are checked.
    api_send = """async ([method, url, body]) => {
        const r = await fetch(url, {method, headers: {'Content-Type': 'application/json',
            Authorization: 'Bearer ' + (localStorage.getItem('localmesh_token') || '')},
            body: body === null ? undefined : JSON.stringify(body)});
        return r.ok ? r.json() : {status: r.status};
    }"""
    seed_dir = os.environ.get("LOCALMESH_SMOKE_LIBRARY", "")
    lib_id = ""
    if seed_dir:
        import json as _json
        import time as _time
        import uuid as _uuid

        lib_id = f"image_smoke{_uuid.uuid4().hex[:10]}"
        d = os.path.join(seed_dir, lib_id)
        os.makedirs(d, exist_ok=True)
        png = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                            "1f15c4890000000d49444154789c6360f8cfc0f01f0005000201e2b2a1a20000000049454e44ae426082")
        with open(os.path.join(d, "image.png"), "wb") as f:
            f.write(png)
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            _json.dump({"id": lib_id, "kind": "image", "prompt": "smoke boat", "created": _time.time(),
                        "session_id": None, "files": ["image.png"], "bytes": len(png), "extra": {}}, f)
    media_pid = page.evaluate(api_send, ["POST", "/api/projects", {"name": "Smoke media"}]).get("project", {}).get("project_id", "")
    page.evaluate("window.dispatchEvent(new Event('lm:projects-changed'))")
    page.wait_for_selector(f'#sessionList .proj-row[data-pid="{media_pid}"] .proj-open', timeout=8000)
    page.locator(f'#sessionList .proj-row[data-pid="{media_pid}"] .proj-open').click()
    page.wait_for_selector(".app-shell.view-project .ph-tabs[role=tablist]", timeout=8000)
    check(page.locator(".ph-tab[role=tab]").count() == 4, "the project home has the Chat, Media, Results and Sources tabs")
    page.locator('.ph-tab[data-tab="chat"]').focus()
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(200)
    check(page.evaluate("document.activeElement.dataset.tab") == "media"
          and page.get_attribute('.ph-tab[data-tab="media"]', "aria-selected") == "true",
          "arrow keys move to the Media tab and select it")
    page.wait_for_selector(".ph-panel-media .ph-empty", timeout=8000)
    check(True, "an empty project's Media tab says how media get there")
    if lib_id:
        page.locator(".hub-nav-btn[data-hub=library]").click()
        page.wait_for_selector(f'.hub-card[data-id="{lib_id}"] .hub-thumb', timeout=8000)
        page.locator(f'.hub-card[data-id="{lib_id}"] .hub-thumb').click()
        page.wait_for_selector(".hub-lightbox .hub-lb-project", timeout=5000)
        page.locator(".hub-lightbox .hub-lb-project").click()
        page.wait_for_selector(f'.hub-lb-proj[data-pid="{media_pid}"]', timeout=5000)
        check(page.get_attribute(".hub-lightbox .hub-lb-project", "aria-expanded") == "true",
              "the viewer's Add to project opens the list of projects")
        page.locator(f'.hub-lb-proj[data-pid="{media_pid}"]').click()
        try:
            page.wait_for_function("(id) => document.querySelector('.hub-lb-project')?.textContent.includes('Smoke media')",
                                   arg=lib_id, timeout=5000)
            check(True, "after Add to project the viewer says where the item is")
        except Exception as exc:  # noqa: BLE001
            check(False, f"after Add to project the viewer says where the item is ({exc})")
        filed = page.evaluate(api_json, f"/api/projects/{media_pid}/items?kind=media").get("items", [])
        check([i.get("ref") for i in filed] == [lib_id], "Add to project files the library item in the project")
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
        check(page.locator(".hub-lightbox").count() == 0, "Esc closes the viewer")
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)
        page.locator(f'#sessionList .proj-row[data-pid="{media_pid}"] .proj-open').click()
        page.wait_for_selector(".app-shell.view-project .ph-tabs", timeout=8000)
        page.locator('.ph-tab[data-tab="media"]').click()
        try:
            page.wait_for_selector(".ph-panel-media .ph-media-tile", timeout=8000)
            check(page.locator('.ph-tab[data-tab="media"] .ph-tab-n').inner_text().strip() == "1",
                  "the Media tab lists the filed item, with its count")
        except Exception as exc:  # noqa: BLE001
            check(False, f"the Media tab lists the filed item ({exc})")
        page.locator(".ph-panel-media .ph-unfile").click()
        try:
            page.wait_for_selector(".ph-panel-media .ph-empty", timeout=8000)
            check(page.evaluate("document.activeElement.dataset.tab") == "media",
                  "Remove from the project empties the tab and the focus stays on the tab")
        except Exception as exc:  # noqa: BLE001
            check(False, f"Remove from the project ({exc})")
    else:
        print("SKIP Add to project (set LOCALMESH_SMOKE_LIBRARY to the server's library folder)")
    page.locator('.ph-tab[data-tab="results"]').click()
    page.wait_for_selector(".ph-panel-results .ph-newrun", timeout=5000)
    check(True, "the Results tab offers a new code agent run")
    # a chat's "Make a variant": a copy linked to the original, opened
    page.locator(f'#sessionList .session-item[data-sid="{move_sid}"] .session-more').click()
    page.locator('.session-menu-item[data-action="copy"]').click()
    vsid = ""
    for _ in range(40):
        vsid = page.evaluate(state_sid) or ""
        if vsid.startswith("v_"):
            break
        page.wait_for_timeout(200)
    try:
        page.wait_for_selector(".app-shell.has-messages", timeout=5000)
        check(page.evaluate(api_json, f"/api/sessions/{vsid}").get("variant_of") == move_sid,
              "Make a variant opens a copy linked to the original")
    except Exception as exc:  # noqa: BLE001
        check(False, f"Make a variant opens a copy linked to the original ({exc})")
    page.evaluate(api_send, ["DELETE", f"/api/projects/{media_pid}", None])

    # Pro: "Compact context" in the + menu's Tools, reachable by keyboard; no Node.js: the 3D tile stays, disabled
    pro_ctx = browser.new_context(viewport={"width": 1280, "height": 860})
    pro_ctx.add_init_script("localStorage.setItem('lm_ux', 'pro')")
    pro = pro_ctx.new_page()
    pro.on("pageerror", lambda e: errors.append(f"pro pageerror: {e}"))
    pro.route("**/api/cad/status", lambda route: route.fulfill(status=200, content_type="application/json",
              body='{"available": false, "node": false, "engine": false, "hint": "Install Node.js (nodejs.org) to render parts."}'))
    pro.goto(BASE + "/", wait_until="networkidle")
    pro.wait_for_timeout(800)
    pro.locator("#toolsMenuBtn").focus()
    pro.keyboard.press("Enter")
    pro.keyboard.press("End")
    check(pro.evaluate("document.activeElement.id") == "compactMenuBtn", "Pro: Compact context is the last + menu item (keyboard)")
    with pro.expect_request("**/api/session/compact", timeout=5000):
        pro.keyboard.press("Enter")
    check(True, "Compact context runs the compact action")
    pro.locator("#toolsMenuBtn").click()
    tile = pro.locator("#cadModeLabel")
    check(tile.is_visible() and tile.get_attribute("aria-disabled") == "true" and pro.locator("#cadModeHint").is_visible(),
          "without Node.js the 3D tile stays visible, disabled, with a hint")
    pro_ctx.close()

    # Switching chats while idle works; modal + KB tab + Esc
    page.locator("#statusPillBtn").click()
    page.wait_for_timeout(300)
    check(page.locator("#systemModal.open").count() == 1, "control center opens")
    check(page.locator("#customModelCard summary").count() == 1 and page.locator("#benchRunBtn").count() == 1,
          "add-a-model card and Measure models button present")
    check(page.locator('.modal-tab-btn[data-tab="agent"]').count() == 1 and page.locator("#agentForm").count() == 1,
          "project agent tab present")
    check(page.locator("#deviceCard summary").count() == 1, "devices card present")
    page.locator("#metricsCard summary").click()
    page.wait_for_timeout(600)
    check(page.locator("#metricsBody").inner_text().strip() != "", "speed and health dashboard loads")
    page.locator('.modal-tab-btn[data-tab="kb"]').click()
    page.wait_for_timeout(600)
    kb_status = page.locator("#kbStatus").inner_text()
    check("Loading" not in kb_status, f"KB panel loads ({kb_status!r})")
    page.locator('.modal-tab-btn[data-tab="mesh"]').click()
    page.select_option("#peerEngineSelect", "openai")
    check(page.locator("#peerModelInput").is_visible(), "OpenAI peer model field appears")
    page.select_option("#peerEngineSelect", "localmesh")
    check(page.locator("#peerPinInput").is_visible(), "PIN field visible for LocalMesh peers")
    page.screenshot(path=f"{SHOTS}/modal.png")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator("#systemModal.open").count() == 0, "Esc closes control center")
    check(page.evaluate("document.activeElement.id") == "statusPillBtn", "the control center gives the focus back")
    page.locator("#statusPillBtn").click()
    page.wait_for_timeout(300)
    for _ in range(40):
        page.keyboard.press("Tab")
    check(page.evaluate("!!document.activeElement.closest('#systemModal .modal')"), "Tab stays inside the control center")
    check(page.locator("#uxSelect").count() == 1 and page.locator("#workModeSelect").count() == 0,
          "Settings hold the Casual/Pro switch; the work mode is only in the composer")
    # Settings → Data: Export everything opens the same dialog over Settings, and Esc returns to its button
    page.locator('.modal-tab-btn[data-tab="settings"]').click()
    page.locator("#exportAllBtn").click()
    try:
        page.wait_for_selector(".pdlg-export .exp-row", timeout=8000)
        check("everything" in page.locator(".pdlg-export .pdlg-title").inner_text().lower()
              or "tutto" in page.locator(".pdlg-export .pdlg-title").inner_text().lower(),
              "Settings → Data: Export everything opens the export dialog")
    except Exception as exc:  # noqa: BLE001
        check(False, f"Settings → Data: Export everything opens the export dialog ({exc})")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator(".pdlg-export").count() == 0 and page.locator("#systemModal.open").count() == 1
          and page.evaluate("document.activeElement.id") == "exportAllBtn",
          "Export everything: Esc closes only the dialog and the focus goes back to its button")
    page.locator("#restoreBtn").click()
    try:
        page.wait_for_selector(".pdlg-restore .rst-pick", timeout=5000)
        check(True, "Settings → Data: Restore… opens the restore dialog")
    except Exception as exc:  # noqa: BLE001
        check(False, f"Settings → Data: Restore… opens the restore dialog ({exc})")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check(page.locator(".pdlg-restore").count() == 0 and page.evaluate("document.activeElement.id") == "restoreBtn",
          "Restore…: Esc closes only the dialog and the focus goes back to its button")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)

    # Settings → Memory (#152, step 8): off by default, a role="switch", 44 px Edit/Delete, no overflow at 411,
    # 750-884 and 1440, and the delete-all dialog gives the focus back (to its button on Esc, to Add once deleted)
    mem_api = """async ([method, url, body]) => { const { apiFetch } = await import('/assets/api.js');
        const r = await apiFetch(url, { method, headers: { 'Content-Type': 'application/json' },
                                        body: body ? JSON.stringify(body) : undefined });
        return [r.status, await r.json().catch(() => null)]; }"""

    def open_memory_settings():
        page.wait_for_timeout(500)  # the layout settles after a resize (the drawer and the bars move)
        opener = page.locator("#statusPillBtn")
        if not opener.is_visible():
            opener = page.locator("#mNavSystem")  # phones: the bottom bar's System
        opener.click()
        page.wait_for_timeout(300)
        page.locator('.modal-tab-btn[data-tab="memory"]').click()
        page.wait_for_timeout(700)
    mem_before = page.evaluate(mem_api, ["GET", "/api/memory", None])[1] or {}
    for text in ("Sono vegetariano.", "Preferisco risposte brevi, in italiano, anche quando la domanda e' lunga e "
                 "piena di dettagli tecnici che non servono."):
        page.evaluate(mem_api, ["POST", "/api/memory", {"text": text}])
    for width, height in ((411, 880), (820, 900), (1440, 900)):
        page.set_viewport_size({"width": width, "height": height})
        open_memory_settings()
        toggle = page.locator("#memoryToggle")
        check(toggle.get_attribute("role") == "switch", f"{width}px: the memory switch has role=switch")
        rows = page.locator("#memoryPanel .mem-item")
        check(rows.count() >= 2, f"{width}px: the memory items are listed ({rows.count()})")
        sizes = page.eval_on_selector_all("#memoryPanel .mem-icon-btn, #memoryAddBtn, #memoryDeleteAllBtn",
                                          "els => els.map(e => Math.round(e.getBoundingClientRect().height))")
        check(sizes and min(sizes) >= 44, f"{width}px: memory buttons are 44 px tall ({sizes[:4]})")
        over = page.evaluate("""() => { const p = document.getElementById('memoryPanel');
            const m = document.querySelector('#systemModal .modal-body');
            return [document.documentElement.scrollWidth - window.innerWidth, p.scrollWidth - p.clientWidth,
                    m.scrollWidth - m.clientWidth]; }""")
        check(max(over) <= 1, f"{width}px: Settings → Memory has no horizontal overflow ({over})")
        page.screenshot(path=f"{SHOTS}/memory-{width}.png")
        if width == 411:
            if mem_before.get("enabled") is False:
                check(toggle.get_attribute("aria-checked") == "false", "memory is off by default")
            page.locator("#memoryPanel .mem-switch").click()
            page.wait_for_timeout(500)
            flipped = page.locator("#memoryToggle").get_attribute("aria-checked")
            check(flipped == ("false" if mem_before.get("enabled") else "true"), "the memory switch toggles")
            page.locator("#memoryPanel .mem-switch").click()
            page.wait_for_timeout(500)
            page.locator("#memoryDeleteAllBtn").click()
            page.wait_for_timeout(300)
            dlg = page.locator(".pdlg.mem-dialog")
            check(dlg.count() == 1, "Delete all memory asks for a confirmation")
            page.keyboard.press("Escape")
            page.wait_for_timeout(300)
            check(page.evaluate("document.activeElement.id") == "memoryDeleteAllBtn",
                  "Esc on the delete-all dialog gives the focus back to its button")
            check(page.locator("#memoryPanel .mem-item").count() >= 2, "cancelling deletes nothing")
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
    page.set_viewport_size({"width": 411, "height": 880})
    open_memory_settings()
    page.locator("#memoryDeleteAllBtn").click()
    page.wait_for_timeout(300)
    page.locator('.pdlg.mem-dialog [data-action="confirm"]').click()
    page.wait_for_timeout(700)
    check(page.locator("#memoryPanel .mem-item").count() == 0 and page.locator("#memoryPanel .mem-empty").count() == 1,
          "Delete all empties the memory and shows the empty state")
    check(page.evaluate("document.activeElement.id") == "memoryAddBtn",
          "after Delete all the focus lands on Add an item")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    page.set_viewport_size({"width": 1280, "height": 860})

    # Mobile layout
    mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    mobile.on("pageerror", lambda e: errors.append(f"mobile pageerror: {e}"))
    mobile.on("dialog", on_dialog)
    mobile.goto(BASE + "/", wait_until="networkidle")
    mobile.wait_for_timeout(1200)
    fs = mobile.eval_on_selector("#promptInput", "el => getComputedStyle(el).fontSize")
    check(fs == "16px", f"mobile input font-size 16px (no iOS zoom): {fs}")
    mobile.locator("#toolsMenuBtn").click()
    for tid in ("webSearchToggle", "useKbToggle", "deepThinkToggle"):
        mobile.locator(f'[data-toggle="{tid}"]').click()
    tile_h = mobile.eval_on_selector('[data-toggle="deepThinkToggle"]', "el => el.getBoundingClientRect().height")
    check(tile_h >= 44, f"+ menu items are 44px on touch ({tile_h})")
    mobile.locator("#toolsMenuBtn").click()
    tops = mobile.eval_on_selector_all("#composerChips .mode-chip", "els => [...new Set(els.map((e) => Math.round(e.getBoundingClientRect().top)))]")
    ox = mobile.eval_on_selector("#composerChips", "el => getComputedStyle(el).overflowX")
    check(len(tops) == 1 and ox == "auto", f"phone: mode chips on one line that scrolls sideways ({tops}, {ox})")
    for tid in ("webSearchToggle", "useKbToggle", "deepThinkToggle"):
        mobile.locator(f'#activeModeChips [data-mode="{tid}"] .chip-x').click()
    overflow = mobile.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    check(not overflow, "no horizontal overflow on phone width")
    mobile.screenshot(path=f"{SHOTS}/mobile.png")
    check(mobile.locator(".mobile-nav").is_visible() and mobile.locator(".sidebar-rail").is_hidden(), "cover: bottom navigation")
    check(mobile.locator("#homeRecent .home-recent-row").count() >= 1, "cover: Home lists the recent chats")
    check(mobile.locator("#homeActions [data-action=resume]").count() == 1, "cover: Home offers Resume")
    mobile.locator("#paletteBtn").click()
    mobile.wait_for_timeout(400)
    check(mobile.evaluate("document.activeElement.id") == "sessionSearch", "cover: the top-bar search opens the chat list search")
    mobile.keyboard.press("Escape")
    mobile.wait_for_timeout(400)
    mobile.close()

    # ?debug=voice (#157): the voice measurements sit in the flow of the voice controls, on the Fold cover (411 px)
    # and opened, never over the talk button, the hands-free switch or Close, and with no sideways scroll
    for vw, vh in ((411, 900), (820, 900)):
        vpage = browser.new_page(viewport={"width": vw, "height": vh}, is_mobile=True, has_touch=True)
        vpage.on("pageerror", lambda e: errors.append(f"voice debug pageerror: {e}"))
        vpage.on("dialog", on_dialog)
        vpage.goto(BASE + "/?debug=voice", wait_until="networkidle")
        vpage.wait_for_timeout(800)
        vpage.evaluate("document.getElementById('voiceModeBtn').click()")
        vpage.wait_for_timeout(500)
        opened_voice = vpage.locator("#voicePanel.open").count() == 1
        check(opened_voice, f"{vw}px: the voice panel opens with ?debug=voice")
        if opened_voice:
            check(vpage.locator("#voiceDebug").is_visible(), f"{vw}px: ?debug=voice shows the voice measurements")
            overlaps = vpage.evaluate("""() => {
                const d = document.getElementById('voiceDebug').getBoundingClientRect();
                const hit = (r) => !(r.right <= d.left || r.left >= d.right || r.bottom <= d.top || r.top >= d.bottom);
                return ['voiceTalkBtn', 'voiceCloseBtn', 'voiceStatus'].concat(['.voice-handsfree'])
                  .map((s) => [s, document.getElementById(s) || document.querySelector(s)])
                  .filter(([, el]) => el && hit(el.getBoundingClientRect())).map(([s]) => s); }""")
            check(overlaps == [], f"{vw}px: the measurements cover no voice control ({overlaps})")
            talk = vpage.eval_on_selector("#voiceTalkBtn", "el => { const r = el.getBoundingClientRect(); return r.bottom <= innerHeight && r.top >= 0; }")
            check(talk, f"{vw}px: the talk button stays on screen with the measurements shown")
            wide = vpage.evaluate("document.getElementById('voicePanel').scrollWidth > innerWidth")
            check(not wide, f"{vw}px: no sideways scroll in the voice panel")
            vpage.screenshot(path=f"{SHOTS}/voice-debug-{vw}.png")
            vpage.keyboard.press("Escape")
        vpage.close()
    plain = browser.new_page(viewport={"width": 411, "height": 900}, is_mobile=True, has_touch=True)
    plain.on("dialog", on_dialog)
    plain.goto(BASE + "/", wait_until="networkidle")
    plain.wait_for_timeout(600)
    plain.evaluate("document.getElementById('voiceModeBtn').click()")
    plain.wait_for_timeout(400)
    check(plain.locator("#voiceDebug").is_hidden(), "without ?debug=voice the measurements stay hidden")
    plain.keyboard.press("Escape")
    plain.close()

    # Fold opened (820 px): bottom navigation centred, the drawer and the Canvas sheet trap the focus
    opened = browser.new_page(viewport={"width": 820, "height": 900}, is_mobile=True, has_touch=True)
    opened.on("pageerror", lambda e: errors.append(f"opened pageerror: {e}"))
    opened.on("dialog", on_dialog)  # with a token the new page is asked for it, like the others
    opened.goto(BASE + "/", wait_until="networkidle")
    opened.wait_for_timeout(1000)
    nav_w = opened.evaluate("(() => { const b = document.querySelectorAll('.mobile-nav-btn');"
                            " return Math.round(b[b.length - 1].getBoundingClientRect().right - b[0].getBoundingClientRect().left); })()")
    check(nav_w <= 580, f"opened: bottom navigation at most 580 px wide ({nav_w})")
    opened.locator("#sidebarToggleBtn").click()
    opened.wait_for_timeout(400)
    check(opened.evaluate("document.activeElement.id") == "drawerCloseBtn", "opened: the drawer takes the focus")
    for _ in range(30):
        opened.keyboard.press("Tab")
    check(opened.evaluate("!!document.activeElement.closest('.sidebar')"), "opened: Tab stays inside the drawer")
    opened.keyboard.press("Escape")
    opened.wait_for_timeout(400)
    check(opened.evaluate("document.activeElement.id") == "sidebarToggleBtn", "opened: closing the drawer gives the focus back")
    opened.fill("#promptInput", "Crea un gioco snake in HTML")
    opened.keyboard.press("Enter")
    opened.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
    opened.wait_for_timeout(500)
    if not opened.locator(".app-shell.canvas-open").count():
        opened.locator("#toggleCanvasBtn").click()
        opened.wait_for_timeout(400)
    sheet = opened.evaluate("getComputedStyle(document.getElementById('canvasPane')).position")
    check(sheet == "fixed" and opened.get_attribute("#canvasPane", "aria-modal") == "true", f"opened: the Canvas is a sheet ({sheet})")
    check(opened.evaluate("!!document.activeElement.closest('#canvasPane')"), "opened: the sheet takes the focus")
    check(opened.locator("#canvasCloseBtn").is_visible(), "opened: the sheet has a visible close")
    opened.focus("#canvasCloseBtn")  # a mini-app in the iframe may take the focus (and its own Esc)
    opened.keyboard.press("Escape")
    opened.wait_for_timeout(300)
    check(opened.locator(".app-shell.canvas-open").count() == 0, "opened: Esc closes the sheet")
    opened.locator("#toggleCanvasBtn").click()
    opened.wait_for_timeout(400)
    # Tab out of the mini-app's iframe reaches the sentinel after it, which sends the focus to the first control
    opened.evaluate("document.getElementById('canvasSentinel').focus()")
    opened.wait_for_timeout(100)
    check(opened.get_attribute("#canvasSentinel", "tabindex") == "0"
          and opened.evaluate("document.activeElement.id !== 'canvasSentinel' && !!document.activeElement.closest('#canvasPane')"),
          "opened: Tab past the iframe comes back to the sheet's first control")
    # Library over the sheet: the sheet closes (no trap left behind it), one Esc closes the Library only
    # (the sheet covers the navigation: the hub is opened the way the palette or a link does it)
    opened.locator(".mobile-nav-btn[data-hub=library]").evaluate("b => b.click()")
    opened.wait_for_timeout(500)
    check(opened.locator(".app-shell.canvas-open").count() == 0 and opened.locator("#hubPanel.open").count() == 1
          and opened.evaluate("!document.activeElement.closest('#canvasPane')"), "opened: the Library closes the Canvas sheet")
    opened.focus("#hubCloseBtn")
    opened.keyboard.press("Escape")
    opened.wait_for_timeout(300)
    check(opened.locator("#hubPanel.open").count() == 0, "opened: Esc closes the Library")
    opened.screenshot(path=f"{SHOTS}/opened.png")
    opened.close()

    # Italian locale: UI translated, model output untouched
    it_ctx = browser.new_context(locale="it-IT", viewport={"width": 1280, "height": 860})
    it_page = it_ctx.new_page()
    it_page.on("pageerror", lambda e: errors.append(f"it pageerror: {e}"))
    it_page.on("dialog", on_dialog)
    it_page.goto(BASE + "/", wait_until="networkidle")
    it_page.wait_for_timeout(1000)
    check(it_page.evaluate("document.documentElement.lang") == "it", "Italian locale detected")
    check(it_page.get_attribute("#promptInput", "placeholder") == "Chiedi qualsiasi cosa...", "composer placeholder translated")
    check(it_page.locator("#newChatBtn").inner_text().strip() == "Nuova chat", "sidebar translated")
    it_ctx.close()

    # 401s before the token is entered are expected network logs, not script errors
    # the 409 / 422 / aborted stream are the Resend checks' own simulated failures; the 404 is a brand-new chat
    # (only a draft, not on the server yet) being looked up after a reload: only that chat's URL may 404,
    expected = ("favicon", "cdn.jsdelivr", "401 (Unauthorized)", "409 (Conflict)", "422 (Unprocessable Entity)",
                "net::ERR_FAILED")
    # the same for the brand-new chat whose first send was dropped (looked up to see if the server saved it)
    ok_404 = tuple(f"/api/sessions/{sid} " for sid in (new_sid, offline_sid))
    real_errors = [e for e in errors if not any(x in e for x in expected)
                   and not ("404 (Not Found)" in e and (e + " ").endswith(ok_404))]
    check(not real_errors, "no JS errors" + ("" if not real_errors else ": " + " | ".join(real_errors[:6])))
    browser.close()

print("RESULT:", "OK" if not problems else f"{len(problems)} problem(s)")
sys.exit(1 if problems else 0)
