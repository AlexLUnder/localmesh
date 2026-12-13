"""UI check of "Free the GPU for other apps" (#197) on the Galaxy Z Fold 8 cover, opened, and a desktop.

    python scripts/ui_gpu_lend.py [--check] [OUT_DIR]

It starts its own LocalMesh (mock mode, loopback, no token) with a fake GPU governor, since the demo server has
none, and drives the web app in headless Chromium:
  - Settings › This computer shows the action next to Free VRAM, at least 44 px tall;
  - the confirmation names what stops (the chat model), takes a program name and a duration;
  - while lent: "GPU lent to <program>", a countdown read through the app's one polite live region and not
    rewritten when nothing changed, Extend and Take it back now (44 px), and no horizontal scroll;
  - the Activity panel shows the same state, and Take it back now gives the card back;
  - the chat's wait line reads "GPU lent to <program>, back at HH:MM";
  - Italian strings on the cover screen;
  - after a restart that cut a lend, the note "The GPU lend ended when LocalMesh restarted"; while lent without the
    shared lock file (another program holds it), the warning that the node's guard may restart the chat model.
Exit code 1 on any failure with --check.
"""

from __future__ import annotations

import glob
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright

from localmesh.api import create_app
from localmesh.runtime.gpu_governor import ExternalProgramTenant, GpuGovernor

CHECK = "--check" in sys.argv
_args = [a for a in sys.argv[1:] if a != "--check"]
OUT = _args[0] if _args else "ui-gpu-lend"
os.makedirs(OUT, exist_ok=True)

VIEWPORTS = {"fold-cover": (411, 900), "fold-open": (750, 832), "fold-open-wide": (884, 1000), "desktop": (1280, 860)}
_CACHED = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
EXE = _CACHED[-1] if _CACHED else None

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


class FakeChat:
    """The chat model as a governed tenant: loaded, idle, stopped and started at once."""

    name = "qwen-test"

    def __init__(self) -> None:
        self.loaded = True

    def is_loaded(self) -> bool:
        return self.loaded

    def busy(self) -> bool:
        return False

    def release(self) -> None:
        self.loaded = False

    def prepare(self) -> None:
        self.loaded = True


def start_server(tmp: Path, lock_owner: str = "") -> str:
    if lock_owner:
        (tmp / "gpu.lock").write_text(lock_owner)
    gov = GpuGovernor({"llm": FakeChat(), "external": ExternalProgramTenant()}, "llm", min_default_s=0, quiet_s=0,
                      lock_path=str(tmp / "gpu.lock"), log=lambda m: None)
    app = create_app(mock=True, db_path=tmp / "db.sqlite", models_dir=tmp / "models", bin_dir=tmp / "bin", governor=gov)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    return f"http://127.0.0.1:{port}"


OVERFLOW_JS = """() => {
  const m = document.querySelector('#systemModal .modal-body') || document.body;
  return document.documentElement.scrollWidth - innerWidth <= 1 && m.scrollWidth - m.clientWidth <= 1;
}"""


def height(page, sel: str) -> float:
    box = page.locator(sel).first.bounding_box()
    return box["height"] if box else 0


def open_diag(page) -> None:
    page.evaluate("document.getElementById('statusPillBtn').click()")
    page.wait_for_selector("#systemModal.open")
    page.evaluate("document.querySelector('.modal-tab-btn[data-tab=\"diag\"]').click()")
    page.wait_for_timeout(400)


def run(browser, base: str, name: str, size: tuple[int, int], lang: str = "en") -> None:
    w, h = size
    ctx = browser.new_context(viewport={"width": w, "height": h}, has_touch=w < 1024)
    ctx.add_init_script(f"localStorage.setItem('localmesh_lang', '{lang}'); localStorage.setItem('lm_lang', '{lang}');")
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + "/", wait_until="networkidle")
    tag = f"[{name}{' ' + lang if lang != 'en' else ''}]"
    open_diag(page)
    btn = page.locator("#gpuLendDiag").locator("xpath=..").locator(".gl-btn")
    check(btn.is_visible(), f"{tag} 'Free the GPU for other apps' is shown in Settings")
    check(page.evaluate("document.getElementById('unloadVramBtn').nextElementSibling?.classList.contains('gl-btn')"),
          f"{tag} it sits next to Free VRAM")
    check(height(page, "#systemModal .gl-btn") >= 44, f"{tag} the action is at least 44 px tall")
    if lang == "it":
        check("Libera la GPU per altre app" in btn.inner_text(), f"{tag} Italian label")
    check(page.locator("#gpuLendDiag .gl-idle-select").is_visible(), f"{tag} the idle release setting is shown (off)")
    check(page.locator("#gpuLendDiag .gl-idle-select").input_value() == "0", f"{tag} idle release is off by default")
    check(height(page, "#gpuLendDiag .gl-idle-select") >= 44, f"{tag} the idle release choice is 44 px tall")
    btn.click()
    page.wait_for_selector(".pdlg-gpulend")
    page.wait_for_timeout(150)  # the dialog moves the focus on the next task
    stops = page.locator(".pdlg-gpulend .gl-stops").inner_text()
    check(("chat model" in stops or "modello di chat" in stops) and "qwen-test" in stops,
          f"{tag} the confirmation names what stops ({stops[:60]}…)")
    check(page.evaluate("document.activeElement.id") == "glProgram", f"{tag} the focus starts on the program name")
    page.fill("#glProgram", "Blender")
    page.locator('.pdlg-gpulend input[value="30m"]').check()
    choice_h = min(page.locator(".pdlg-gpulend .pdlg-choice").evaluate_all("els => els.map(e => e.getBoundingClientRect().height)"))
    check(choice_h >= 44, f"{tag} duration choices are at least 44 px tall")
    check(page.evaluate(OVERFLOW_JS), f"{tag} no horizontal scroll with the dialog open")
    page.screenshot(path=f"{OUT}/{name}-{lang}-confirm.png")
    page.locator('.pdlg-gpulend [data-action="lend"]').click()
    page.wait_for_selector('#gpuLendDiag .gl-box[data-state="lent"]', timeout=10000)
    title = page.locator("#gpuLendDiag .gl-title").inner_text()
    check("Blender" in title, f"{tag} lent state names the program ({title})")
    count = page.locator("#gpuLendDiag .gl-count")
    check(count.get_attribute("aria-live") is None, f"{tag} the countdown is not a second live region")
    page.wait_for_timeout(200)
    check("Blender" in title and (page.locator("#liveRegion").inner_text().startswith(("Back at", "Torna alle"))),
          f"{tag} the countdown is read through the one polite live region")
    text = count.inner_text()
    check(("Back at" in text or "Torna alle" in text) and any(f"{m} min" in text for m in (29, 30, 31)),
          f"{tag} countdown says when it comes back ({text})")
    check(not btn.is_visible(), f"{tag} the action is hidden while lent")
    for sel in ("#gpuLendDiag .gl-act", "#gpuLendDiag .gl-act.primary"):
        check(height(page, sel) >= 44, f"{tag} {sel.split(' ')[-1]} is at least 44 px tall")
    check(page.evaluate(OVERFLOW_JS), f"{tag} no horizontal scroll while lent")
    # nothing changed: reopening the tab (which refreshes) does not rewrite the live region
    page.evaluate("""() => { window.__glMut = 0; const obs = () => new MutationObserver(() => window.__glMut++);
        obs().observe(document.querySelector('#gpuLendDiag .gl-count'), {childList: true, characterData: true, subtree: true});
        window.__glLive = document.getElementById('liveRegion').textContent; }""")
    for _ in range(3):
        page.evaluate("document.querySelector('.modal-tab-btn[data-tab=\"mesh\"]').click()")
        page.evaluate("document.querySelector('.modal-tab-btn[data-tab=\"diag\"]').click()")
        page.wait_for_timeout(300)
    check(page.evaluate("window.__glMut") == 0, f"{tag} the countdown is not rewritten when nothing changed")
    check(page.evaluate("document.getElementById('liveRegion').textContent === window.__glLive"),
          f"{tag} nothing new is announced when nothing changed")
    page.screenshot(path=f"{OUT}/{name}-{lang}-lent.png")
    page.locator("#gpuLendDiag .gl-act").first.click()  # Extend 30 min
    page.wait_for_function("() => /1 h|60 min|59 min/.test(document.querySelector('#gpuLendDiag .gl-count').textContent)",
                           timeout=5000)
    check(True, f"{tag} Extend adds 30 minutes")
    lent_line = page.evaluate("""() => import('/assets/gpu-lend.js').then(m =>
        m.lentWaitText('waiting for the GPU (GPU lent to Blender, back at 14:30)'))""")
    check(lent_line in ("GPU lent to Blender, back at 14:30", "GPU prestata a Blender, torna alle 14:30"),
          f"{tag} the chat's wait line ({lent_line})")
    # Activity shows the same, and Take it back now gives the card back
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    page.evaluate("document.querySelector('[data-hub=\"activity\"]').click()")
    page.wait_for_selector('#hubLend .gl-box[data-state="lent"]', timeout=5000)
    check(page.locator("#hubLend .gl-title").is_visible(), f"{tag} Activity shows the lent GPU")
    check(page.evaluate("document.documentElement.scrollWidth - innerWidth <= 1"), f"{tag} Activity: no horizontal scroll")
    page.screenshot(path=f"{OUT}/{name}-{lang}-activity.png")
    page.locator("#hubLend .gl-act.primary").click()
    page.wait_for_selector("#hubLend .gl-btn:not([hidden])", timeout=5000)
    check(page.locator("#hubLend .gl-btn").is_visible(), f"{tag} Take it back now: the action is offered again")
    check(height(page, "#hubLend .gl-btn") >= 44, f"{tag} Activity action is at least 44 px tall")
    check(not errors, f"{tag} no page errors {errors[:2]}")
    ctx.close()


def run_notes(browser, tmp: Path, name: str, size: tuple[int, int]) -> None:
    """A LocalMesh restarted while it lent the card (a stale lease lock), then a lend while a governed worker
    holds the lock file: the restart note, then the lock warning."""
    base = start_server(tmp, lock_owner="localmesh-lease-deadbeef")
    w, h = size
    ctx = browser.new_context(viewport={"width": w, "height": h}, has_touch=w < 1024)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + "/", wait_until="networkidle")
    tag = f"[{name} notes]"
    open_diag(page)
    note = page.locator("#gpuLendDiag .gl-restart")
    page.wait_for_selector("#gpuLendDiag .gl-restart:not([hidden])", timeout=5000)
    check("LocalMesh restarted" in note.inner_text(), f"{tag} the restart that ended a lend is told ({note.inner_text()})")
    check(page.evaluate(OVERFLOW_JS), f"{tag} no horizontal scroll with the restart note")
    page.screenshot(path=f"{OUT}/{name}-restart-note.png")
    (tmp / "gpu.lock").write_text("localmesh-video-7")  # a governed worker holds the lock: the lend cannot write it
    page.locator("#gpuLendDiag").locator("xpath=..").locator(".gl-btn").click()
    page.wait_for_selector(".pdlg-gpulend")
    page.fill("#glProgram", "Blender")
    page.locator('.pdlg-gpulend [data-action="lend"]').click()
    page.wait_for_selector('#gpuLendDiag .gl-box[data-state="lent"]', timeout=10000)
    warn = page.locator("#gpuLendDiag .gl-warn")
    check(warn.is_visible() and "guard may restart the chat model" in warn.inner_text(),
          f"{tag} without the lock file the lend warns that the chat model may be restarted")
    check(not note.is_visible(), f"{tag} the restart note goes once the card is lent again")
    check(page.evaluate(OVERFLOW_JS), f"{tag} no horizontal scroll with the lock warning")
    page.screenshot(path=f"{OUT}/{name}-lock-warning.png")
    page.locator("#gpuLendDiag .gl-act.primary").click()
    page.wait_for_selector("#gpuLendDiag .gl-warn[hidden]", state="attached", timeout=5000)
    check((tmp / "gpu.lock").read_text() == "localmesh-video-7", f"{tag} the worker's lock is never touched")
    check(not errors, f"{tag} no page errors {errors[:2]}")
    ctx.close()


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        base = start_server(Path(d))
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=EXE) if EXE else p.chromium.launch()
            for name, size in VIEWPORTS.items():
                run(browser, base, name, size)
            run(browser, base, "fold-cover", VIEWPORTS["fold-cover"], lang="it")
            for name in ("fold-cover", "desktop"):
                with tempfile.TemporaryDirectory() as d2:
                    run_notes(browser, Path(d2), name, VIEWPORTS[name])
            browser.close()
    print(f"\n{len(failures)} failure(s)")
    return 1 if (CHECK and failures) else 0


if __name__ == "__main__":
    sys.exit(main())
