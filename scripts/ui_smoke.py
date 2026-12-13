"""Headless UI smoke test for LocalMesh.

Run against a live demo server:
    localmesh serve --port 8765 &                       # (add --host 0.0.0.0 --token T to test the login flow)
    pip install playwright && playwright install chromium-headless-shell
    python scripts/ui_smoke.py http://127.0.0.1:8765 [TOKEN] [SCREENSHOT_DIR]

Checks: no JS errors, token prompt, streaming answer + canvas, copy feedback, Control Center tabs,
Esc, OpenAI/PIN peer fields, mobile input size and horizontal overflow, the composer (grouped + menu, mode and
attachment chips, work-mode chip, per-chat drafts, Resend). Exit code 1 on any failure.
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
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    dialogs: list[str] = []

    def on_dialog(d):
        dialogs.append(d.message)
        if d.type == "prompt":
            d.accept(TOKEN)
        else:
            d.accept()

    page.on("dialog", on_dialog)

    page.goto(BASE + "/", wait_until="networkidle")
    page.wait_for_timeout(1500)
    if TOKEN:
        check(any("access token" in m for m in dialogs), "token prompt shown on 401")
    title = page.locator("#statusPillTitle").inner_text()
    check("Detecting" not in title and title.strip() != "", f"system info loaded (status pill: {title!r})")
    check(page.locator("#onboardingBanner.show").count() == 1, "demo-mode banner visible")

    # Send a prompt that produces an HTML mini-app
    page.fill("#promptInput", "Crea un gioco snake in HTML")
    page.keyboard.press("Enter")
    page.wait_for_selector(".msg .ribbon-row.done", timeout=30000)
    answer = page.locator(".msg:not(.user) .answer").last
    check(answer.inner_text().strip() != "", "answer rendered")
    check(page.locator(".msg:not(.user) .answer .cursor").count() == 0, "no leftover streaming cursor after done")
    check(page.locator("#appShell.canvas-open, .canvas-open").count() >= 1 or page.locator(".artifact-card").count() >= 1, "canvas/artifact produced")
    page.screenshot(path=f"{SHOTS}/chat.png")

    # A crashing mini-app reports its error in the canvas with a "Fix it" button (the demo coder writes HTML)
    if page.locator(".app-shell.canvas-open").count() == 0:
        page.click("#toggleCanvasBtn")
        page.wait_for_timeout(800)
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
    check(page.locator(".session-menu[role=menu] [role=menuitem]").count() == 4, "chat ⋯ menu opens with 4 actions")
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

    page.locator("#workModeBtn").click()
    page.wait_for_selector("#workModeMenu.open", timeout=2000)
    check(page.locator("#workModeMenu [data-profile]").count() == 4 and page.locator("#workModeMenu [data-variant]").count() >= 1,
          "work-mode chip menu: Mode (4) and Model sections")
    page.locator('#workModeMenu [data-profile="developer"]').click()
    check(page.evaluate("document.getElementById('profileSelect').value") == "developer"
          and page.locator("#workModeLabel").inner_text().strip() == "Developer", "work-mode chip sets #profileSelect")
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
    # (the 409 is the Resend check's own simulated failure)
    real_errors = [e for e in errors if "favicon" not in e and "cdn.jsdelivr" not in e and "401 (Unauthorized)" not in e
                   and "409 (Conflict)" not in e]
    check(not real_errors, "no JS errors" + ("" if not real_errors else ": " + " | ".join(real_errors[:6])))
    browser.close()

print("RESULT:", "OK" if not problems else f"{len(problems)} problem(s)")
sys.exit(1 if problems else 0)
