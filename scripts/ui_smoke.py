"""Headless UI smoke test for LocalMesh.

Run against a live demo server:
    localmesh serve --port 8765 &                       # (add --host 0.0.0.0 --token T to test the login flow)
    pip install playwright && playwright install chromium-headless-shell
    python scripts/ui_smoke.py http://127.0.0.1:8765 [TOKEN] [SCREENSHOT_DIR]

Checks: no JS errors, token prompt, streaming answer + canvas, copy feedback, Control Center tabs,
Esc, OpenAI/PIN peer fields, mobile input size and horizontal overflow. Exit code 1 on any failure.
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
    real_errors = [e for e in errors if "favicon" not in e and "cdn.jsdelivr" not in e and "401 (Unauthorized)" not in e]
    check(not real_errors, "no JS errors" + ("" if not real_errors else ": " + " | ".join(real_errors[:6])))
    browser.close()

print("RESULT:", "OK" if not problems else f"{len(problems)} problem(s)")
sys.exit(1 if problems else 0)
