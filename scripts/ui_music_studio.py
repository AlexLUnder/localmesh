"""UI check of the music studio (#156) on the Galaxy Z Fold 8 cover, opened, and a desktop.

    python scripts/ui_music_studio.py [--check] [OUT_DIR]

It starts its own LocalMesh (mock mode, loopback, no token) with a fake music worker and a fake lyrics writer, since
the demo server has neither, and drives the web app in headless Chromium:
  - music mode shows the written lyrics in an editor before anything is composed: every field labelled, section
    tag buttons, a character and line counter with the worker's limits, 44 px targets, no horizontal scroll;
  - a broken section tag is a warning on its line (sung as written, never refused); Compose refuses only lyrics the
    worker cannot use (none at all for a song with words); with the on-screen keyboard open (a shorter viewport) the
    lyrics, the counter and Compose stay in view;
  - two takes (A/B): side by side when the screen is wide enough, stacked on the cover screen, each playable, with
    different seeds in Details; "Keep this take" asks first and deletes only the other take;
  - "Same lyrics, another style" from a take keeps the lyrics byte for byte;
  - the Library viewer shows the song's parameters and its actions;
  - Italian strings on the cover screen.
Exit code 1 on any failure with --check.
"""

from __future__ import annotations

import glob
import json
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
from localmesh.runtime.gpu_governor import GpuGovernor

CHECK = "--check" in sys.argv
_args = [a for a in sys.argv[1:] if a != "--check"]
OUT = _args[0] if _args else "ui-music-studio"
os.makedirs(OUT, exist_ok=True)

VIEWPORTS = {"fold-cover": (411, 900), "fold-open": (750, 832), "fold-open-wide": (884, 1000), "desktop": (1280, 860)}
_CACHED = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
EXE = _CACHED[-1] if _CACHED else None

LYRICS = "[Verse]\nSabbia calda sotto i piedi\nIl mare canta piano\n\n[Chorus]\nL'estate è qui, è qui"

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


class FakeTenant:
    def __init__(self, name: str, loaded: bool = False) -> None:
        self.name, self.loaded = name, loaded

    def is_loaded(self) -> bool:
        return self.loaded

    def busy(self) -> bool:
        return False

    def release(self) -> None:
        self.loaded = False

    def prepare(self) -> None:
        self.loaded = True


class FakeMusic(FakeTenant):
    model = "acestep-v15-xl-turbo"
    lm = "acestep-5Hz-lm-1.7B"

    def __init__(self) -> None:
        super().__init__("music")
        self.bodies: list[dict] = []

    def generate_song(self, body):
        self.bodies.append(dict(body))
        time.sleep(0.3)
        return b"ID3\x04" + json.dumps(body).encode(), "audio/mpeg", {"seed": body["seed"], "steps": 8,
                                                                         "model": self.model, "model_version": "1.5.0"}

    def cancel(self):
        pass


def start_server(tmp: Path) -> tuple[str, FakeMusic]:
    music = FakeMusic()
    gov = GpuGovernor({"llm": FakeTenant("llm", loaded=True), "music": music}, "llm", min_default_s=0, quiet_s=0,
                      log=lambda m: None)
    app = create_app(mock=True, db_path=tmp / "db.sqlite", models_dir=tmp / "models", bin_dir=tmp / "bin", governor=gov)
    app.state.ctx.music_writer = lambda p: {"title": "Estate", "caption": "italian pop, female vocals", "language": "it",
                                            "duration": 60, "bpm": 118, "lyrics": LYRICS}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    return f"http://127.0.0.1:{port}", music


NO_HSCROLL = "() => document.documentElement.scrollWidth - innerWidth <= 1"
SMALL_TARGETS = """(sel) => [...document.querySelectorAll(sel)].filter(e => e.offsetParent !== null)
  .map(e => { const r = e.getBoundingClientRect(); return {h: r.height, w: r.width, t: (e.textContent || e.getAttribute('aria-label') || '').trim().slice(0, 30)}; })
  .filter(r => r.h < 43.5 || r.w < 43.5)"""
UNLABELLED = """() => [...document.querySelectorAll('.ms-editor input, .ms-editor textarea, .ms-restyle textarea')]
  .filter(e => e.type !== 'checkbox' && !(e.id && document.querySelector(`label[for="${e.id}"]`))).length"""


def api(page, path: str, method: str = "GET"):
    return page.evaluate("""async ([p, m]) => { const r = await fetch(p, {method: m}); return r.json(); }""", [path, method])


def run(browser, base: str, music: FakeMusic, name: str, size: tuple[int, int], lang: str = "en") -> None:
    w, h = size
    ctx = browser.new_context(viewport={"width": w, "height": h}, has_touch=w < 1024)
    ctx.add_init_script(f"localStorage.setItem('localmesh_lang', '{lang}'); localStorage.setItem('lm_lang', '{lang}');")
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    dialogs: list[str] = []

    def on_dialog(d):
        dialogs.append(d.message)
        d.accept()
    page.on("dialog", on_dialog)
    page.goto(base + "/", wait_until="networkidle")
    tag = f"[{name}{' ' + lang if lang != 'en' else ''}]"

    # 1. music mode: the lyrics come first, in an editor
    page.wait_for_function("() => document.getElementById('musicModeLabel')?.style.display !== 'none'", timeout=10000)
    page.evaluate("""() => { const t = document.getElementById('musicModeToggle'); t.checked = true;
        t.dispatchEvent(new Event('change', {bubbles: true})); }""")
    jobs_before = len(music.bodies)
    page.fill("#promptInput", "una canzone pop sull'estate")
    page.keyboard.press("Enter")
    page.wait_for_selector(".ms-editor", timeout=15000)
    editor = page.locator(".ms-editor").last
    lyrics = editor.locator("textarea.ms-lyrics")
    check(lyrics.input_value() == LYRICS, f"{tag} the written lyrics are in the editor")
    check(len(music.bodies) == jobs_before, f"{tag} nothing is composed before the person says so")
    head = editor.locator(".ms-head strong").inner_text()
    if lang == "it":
        check(head == "Controlla il testo, poi componi", f"{tag} Italian editor ({head})")
        check("caratteri" in editor.locator(".ms-meter").inner_text(), f"{tag} Italian counter")
    check(page.evaluate(UNLABELLED) == 0, f"{tag} every field has a label")
    meter = editor.locator(".ms-meter").inner_text()
    check("4096" in meter and ("3 sung lines" in meter or "3 righe cantate" in meter) and "Verse, Chorus" in meter,
          f"{tag} counter: characters, lines, sections ({meter})")
    check("240" in editor.locator(".ms-field .ms-hint").last.inner_text(), f"{tag} the worker's limits are shown")
    small = page.evaluate(SMALL_TARGETS, ".ms-editor .ms-btn, .ms-editor .ms-tag, .ms-editor .ms-more summary, .ms-editor .ms-check")
    check(not small, f"{tag} editor targets are at least 44 px {small[:3]}")
    check(page.evaluate(NO_HSCROLL), f"{tag} no horizontal scroll with the editor")
    page.screenshot(path=f"{OUT}/{name}-{lang}-editor.png")

    # a broken tag is a warning, not an error (the model sings it as written); no lyrics at all are refused
    lyrics.fill(LYRICS + "\n[Bridge")
    check(editor.locator(".ms-issues .ms-warn").count() >= 1 and editor.locator(".ms-issues .ms-error").count() == 0
          and lyrics.get_attribute("aria-invalid") == "false", f"{tag} a broken section tag is a warning on its line")
    lyrics.fill("")
    editor.locator(".ms-actions .ms-btn.primary").click()
    page.wait_for_timeout(300)
    check(len(music.bodies) == jobs_before and editor.locator(".ms-actions .ms-btn").count() == 3,
          f"{tag} Compose refuses a song with words and no lyrics")
    lyrics.fill(LYRICS + "\n")
    editor.locator(".ms-tag", has_text="[Bridge]").click()
    page.keyboard.type("Un ponte sul mare")
    check(lyrics.input_value().endswith("[Bridge]\nUn ponte sul mare") and editor.locator(".ms-error").count() == 0,
          f"{tag} the tag button inserts [Bridge] on its own line")

    # the on-screen keyboard (a shorter viewport): the lyrics, the counter and Compose stay in view
    if w < 1024:
        lyrics.focus()
        page.set_viewport_size({"width": w, "height": max(360, h // 2)})
        page.wait_for_timeout(500)
        lyrics.focus()
        page.wait_for_timeout(400)
        vis = page.evaluate("""() => {
            const ed = [...document.querySelectorAll('.ms-editor')].pop();
            const feed = document.getElementById('feed') || document.scrollingElement;
            const f = feed.getBoundingClientRect(), ta = ed.querySelector('textarea.ms-lyrics').getBoundingClientRect();
            const bar = ed.querySelector('.ms-actions'), b = bar.getBoundingClientRect();
            const sticky = getComputedStyle(bar).position === 'sticky';
            return {taTop: Math.round(ta.top), taH: Math.round(ta.height), feedTop: Math.round(Math.max(0, f.top)),
                    feedBottom: Math.round(Math.min(innerHeight, f.bottom)), barTop: Math.round(b.top), sticky, vh: innerHeight}; }""")
        bottom = min(vis["feedBottom"], vis["barTop"]) if vis["sticky"] else vis["feedBottom"]
        check(vis["taH"] <= vis["vh"] * 0.4, f"{tag} keyboard open: the lyrics box is short enough for the visible part ({vis})")
        check(vis["taTop"] >= vis["feedTop"] - 1 and vis["taTop"] + 40 <= bottom,
              f"{tag} keyboard open: the line being typed is in view and not covered ({vis})")
        check(not vis["sticky"], f"{tag} keyboard open: Compose does not float over the lyrics")
        page.screenshot(path=f"{OUT}/{name}-{lang}-keyboard.png")
        page.set_viewport_size({"width": w, "height": h})
        page.wait_for_timeout(300)

    # 2. two takes
    edited = lyrics.input_value().strip()
    editor.locator(".ms-actions .ms-btn", has_text="A/B").click()
    page.wait_for_selector(".ms-ab .ms-take audio", timeout=20000)
    page.wait_for_function("() => [...document.querySelectorAll('.ms-ab')].pop().querySelectorAll('.ms-take audio').length === 2",
                           timeout=20000)
    grid = page.locator(".ms-ab").last
    takes = grid.locator(".ms-take")
    a, b = takes.nth(0).bounding_box(), takes.nth(1).bounding_box()
    if w >= 700:
        check(abs(a["y"] - b["y"]) < 2 and b["x"] > a["x"], f"{tag} the takes are side by side")
    else:
        check(b["y"] >= a["y"] + a["height"] - 1, f"{tag} the takes are stacked on the cover screen")
    pair = music.bodies[-2:]
    check(pair[0]["seed"] != pair[1]["seed"] and pair[0]["lyrics"] == pair[1]["lyrics"] == edited,
          f"{tag} two takes: the edited lyrics, different seeds")
    takes.nth(0).locator(".ms-btn", has_text="Details" if lang == "en" else "Dettagli").click()
    params = takes.nth(0).locator(".ms-params").inner_text()
    check(str(pair[0]["seed"]) in params and "acestep-v15-xl-turbo" in params and "1.5.0" in params,
          f"{tag} Details shows seed, model and version")
    small = page.evaluate(SMALL_TARGETS, ".ms-ab .ms-btn")
    check(not small, f"{tag} take actions are at least 44 px {small[:3]}")
    check(page.evaluate(NO_HSCROLL), f"{tag} no horizontal scroll with two takes")
    page.screenshot(path=f"{OUT}/{name}-{lang}-takes.png")
    ids = takes.evaluate_all("els => els.map(e => e.dataset.id)")
    group = api(page, f"/api/music/{ids[0]}")["group_id"]
    n_dialogs = len(dialogs)
    takes.nth(0).locator(".ms-btn.primary").click()
    page.wait_for_selector(".ms-ab .ms-take.gone", timeout=5000)
    check(len(dialogs) == n_dialogs + 1, f"{tag} Keep asks before deleting ({dialogs[-1:]})")
    items = api(page, "/api/library?kind=music&limit=200")["items"]
    left = [i["id"] for i in items if (i.get("extra") or {}).get("group_id") == group]
    check(left == [ids[0]], f"{tag} only the other take is deleted")

    # 3. same lyrics, another style, from the kept take
    takes.nth(0).locator(".ms-btn", has_text="another style" if lang == "en" else "altro stile").click()
    form = takes.nth(0).locator(".ms-restyle")
    check(page.evaluate(UNLABELLED) == 0, f"{tag} the new style field has a label")
    form.locator("textarea").fill("dark synthwave, male vocals")
    before = len(music.bodies)
    songs = page.locator(".msg .answer > audio.gen-audio").count()
    form.locator(".ms-btn.primary").click()
    page.wait_for_function(f"() => document.querySelectorAll('.msg .answer > audio.gen-audio').length > {songs}",
                           timeout=20000)
    for _ in range(50):
        if len(music.bodies) > before:
            break
        time.sleep(0.1)
    new = music.bodies[-1] if len(music.bodies) > before else {}
    check(new.get("caption") == "dark synthwave, male vocals" and new.get("lyrics") == edited,
          f"{tag} another style keeps the lyrics byte for byte")

    # 4. the Library viewer shows the parameters and the actions
    page.evaluate("document.querySelector('[data-hub=\"library\"]').click()")
    page.wait_for_selector(".hub-card.kind-music .hub-thumb", timeout=10000)
    page.locator(".hub-card.kind-music .hub-thumb").first.click()
    page.wait_for_selector(".hub-lightbox .ms-song-actions", timeout=5000)
    lb = page.locator(".hub-lightbox")
    lb.locator(".ms-btn", has_text="Details" if lang == "en" else "Dettagli").click()
    check("acestep-v15-xl-turbo" in lb.locator(".ms-params").inner_text(), f"{tag} the Library viewer shows the parameters")
    small = page.evaluate(SMALL_TARGETS, ".hub-lightbox .ms-btn")
    check(not small, f"{tag} Library song actions are at least 44 px {small[:3]}")
    check(page.evaluate(NO_HSCROLL), f"{tag} no horizontal scroll in the Library viewer")
    page.screenshot(path=f"{OUT}/{name}-{lang}-library.png")
    check(not errors, f"{tag} no page errors {errors[:2]}")
    ctx.close()


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        base, music = start_server(Path(d))
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=EXE) if EXE else p.chromium.launch()
            for name, size in VIEWPORTS.items():
                run(browser, base, music, name, size)
            run(browser, base, music, "fold-cover", VIEWPORTS["fold-cover"], lang="it")
            browser.close()
    print(f"\n{len(failures)} failure(s)")
    return 1 if (CHECK and failures) else 0


if __name__ == "__main__":
    sys.exit(main())
