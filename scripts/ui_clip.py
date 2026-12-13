"""UI check of photo to clip (#155) on the Galaxy Z Fold 8 cover, opened, and a desktop.

    python scripts/ui_clip.py [--check] [OUT_DIR]

It starts its own LocalMesh (mock mode, loopback, no token) with a fake GPU governor and a fake video worker (the
demo server has no video), seeds a 16:9 Library photo whose left half is red and right half blue, and drives the
web app in headless Chromium:
  - the Library viewer offers "Make a clip" (44 px); the sheet opens with the focus on the prompt, no horizontal
    scroll, every control at least 44 px, labels on the prompt, duration and seed;
  - the crop preview has the chosen format's shape; the arrow keys, Home/End, the arrow buttons and a drag move it;
    the formats are a radio group the arrow keys move through; the position is announced;
  - "Make the clip" sends the crop, format, duration, quality and seed: the first frame the worker gets is the
    part of the photo the preview showed (the blue half), the job is in Activity, the clip in the Library;
  - the clip's "Same settings again" makes a second clip with the very same first frame, seed and size;
  - Esc closes the sheet and gives the focus back; a photo attached in a chat has a "Make a clip" button too, and
    its clip is a turn of that chat; Italian strings on the cover screen.
Exit code 1 on any failure with --check.
"""

from __future__ import annotations

import base64
import glob
import io
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from PIL import Image
from playwright.sync_api import sync_playwright

from localmesh.api import create_app
from localmesh.runtime.gpu_governor import GpuGovernor

CHECK = "--check" in sys.argv
_args = [a for a in sys.argv[1:] if a != "--check"]
OUT = _args[0] if _args else "ui-clip"
os.makedirs(OUT, exist_ok=True)

VIEWPORTS = {"fold-cover": (411, 900), "fold-open": (750, 832), "fold-open-wide": (884, 1000), "desktop": (1280, 860)}
_CACHED = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
EXE = _CACHED[-1] if _CACHED else None
PHOTO_ID = "image_cliptest0001"

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


def photo(w: int = 1600, h: int = 900) -> bytes:
    img = Image.new("RGB", (w, h), (0, 0, 255))
    img.paste((255, 0, 0), (0, 0, w // 2, h))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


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


class FakeVideo(FakeTenant):
    """The video worker: records what it was asked and answers at once."""

    def __init__(self) -> None:
        super().__init__("video")
        self.bodies: list[dict] = []

    def generate(self, body):
        self.bodies.append(body)
        return b"\x00\x00\x00\x18ftypmp42fake"

    def progress(self):
        return 0.5

    def cancel(self):
        return None


def start_server(tmp: Path, video: FakeVideo) -> str:
    gov = GpuGovernor({"llm": FakeTenant("llm", loaded=True), "video": video}, "llm", min_default_s=0, quiet_s=0,
                      log=lambda m: None)
    app = create_app(mock=True, db_path=tmp / "db.sqlite", models_dir=tmp / "models", bin_dir=tmp / "bin", governor=gov)
    app.state.ctx.library.add("image", "a red and blue boat", {"image.png": photo()}, item_id=PHOTO_ID)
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


NO_HSCROLL = "() => document.documentElement.scrollWidth - innerWidth <= 1"
SMALL_TARGETS = """() => [...document.querySelectorAll('.pdlg-clip button, .pdlg-clip .pdlg-choice, .pdlg-clip input, .pdlg-clip textarea')]
  .filter((e) => e.offsetParent !== null && e.type !== 'radio')
  .map((e) => [e.className || e.tagName, Math.round(e.getBoundingClientRect().height), Math.round(e.getBoundingClientRect().width)])
  .filter(([, h, w]) => h < 44 || w < 44)"""
CROP = """() => { const f = document.querySelector('.pdlg-clip .clip-frame'); const s = document.querySelector('.pdlg-clip .clip-stage');
  const a = f.getBoundingClientRect(), b = s.getBoundingClientRect();
  return {x: (a.left - b.left) / b.width, y: (a.top - b.top) / b.height, w: a.width / b.width, h: a.height / b.height,
          ratio: a.width / a.height}; }"""


def open_library_photo(page) -> None:
    page.evaluate("document.querySelector('[data-hub=\"library\"]').click()")
    page.wait_for_selector(f'.hub-card[data-id="{PHOTO_ID}"] .hub-thumb', timeout=8000)
    page.locator(f'.hub-card[data-id="{PHOTO_ID}"] .hub-thumb').click()
    page.wait_for_selector(".hub-lightbox .hub-lb-clip", timeout=5000)


def wait_jobs(video: FakeVideo, n: int, timeout: float = 15.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if len(video.bodies) >= n:
            return True
        time.sleep(0.1)
    return False


def frame_of(body: dict) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(body["image_base64"])))


def run(browser, base: str, video: FakeVideo, name: str, size: tuple[int, int], lang: str = "en") -> None:
    w, h = size
    touch = w < 1024
    ctx = browser.new_context(viewport={"width": w, "height": h}, has_touch=touch, is_mobile=touch)
    ctx.add_init_script(f"localStorage.setItem('lm_lang', '{lang}');")
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + "/", wait_until="networkidle")
    tag = f"[{name}{' ' + lang if lang != 'en' else ''}]"

    open_library_photo(page)
    clip_btn = page.locator(".hub-lightbox .hub-lb-clip")
    check(clip_btn.bounding_box()["height"] >= 44, f"{tag} the viewer's Make a clip is at least 44 px tall")
    label = clip_btn.inner_text()
    check(label == ("Crea un clip" if lang == "it" else "Make a clip"), f"{tag} the action's label ({label})")
    clip_btn.click()
    page.wait_for_selector(".pdlg-clip .clip-photo", timeout=8000)
    page.wait_for_timeout(150)
    check(page.evaluate("document.activeElement.classList.contains('clip-prompt')"), f"{tag} the focus starts on the prompt")
    check(page.evaluate("document.querySelector('.hub-lightbox') === null"), f"{tag} the viewer closed: one dialog at a time")
    for sel in (".clip-prompt", ".clip-range", ".clip-seed"):
        lid = page.locator(f".pdlg-clip {sel}").get_attribute("id")
        check(page.locator(f'.pdlg-clip label[for="{lid}"]').count() == 1, f"{tag} {sel} has a label")
    check(page.evaluate(NO_HSCROLL), f"{tag} no horizontal scroll with the sheet open")
    small = page.evaluate(SMALL_TARGETS)
    check(not small, f"{tag} every control in the sheet is at least 44 px ({small[:3]})")
    if lang == "it":
        check("Formato" in page.locator(".pdlg-clip").inner_text() and "Bozza" in page.locator(".pdlg-clip").inner_text(),
              f"{tag} Italian strings in the sheet")
    c = page.evaluate(CROP)
    check(abs(c["ratio"] - 9 / 16) < 0.03 and abs(c["x"] - (1 - c["w"]) / 2) < 0.01 and c["h"] > 0.98,
          f"{tag} the crop starts 9:16, centred, full height ({c})")
    page.screenshot(path=f"{OUT}/{name}-{lang}-sheet.png")

    # formats: a radio group, the arrow keys move the choice
    page.locator('.pdlg-clip .clip-seg-btn[aria-checked="true"]').focus()
    page.keyboard.press("ArrowRight")
    check(page.evaluate("document.activeElement.dataset.format") == "1:1"
          and page.get_attribute('.pdlg-clip .clip-seg-btn[data-format="1:1"]', "aria-checked") == "true",
          f"{tag} the arrow keys choose the next format (1:1)")
    c = page.evaluate(CROP)
    check(abs(c["ratio"] - 1) < 0.03, f"{tag} the crop follows the format ({c['ratio']:.2f})")
    page.locator('.pdlg-clip .clip-seg-btn[data-format="9:16"]').click()

    # keyboard on the crop frame
    page.locator(".pdlg-clip .clip-frame").focus()
    before = page.evaluate(CROP)["x"]
    for _ in range(3):
        page.keyboard.press("ArrowRight")
    after = page.evaluate(CROP)["x"]
    check(after - before > 0.05, f"{tag} the arrow keys move the crop ({before:.3f} -> {after:.3f})")
    check("%" in page.locator(".pdlg-clip .clip-pos").inner_text() and
          page.get_attribute(".pdlg-clip .clip-pos", "aria-live") == "polite", f"{tag} the position is announced")
    focus_ring = page.evaluate("getComputedStyle(document.querySelector('.pdlg-clip .clip-frame')).borderTopColor")
    check(page.evaluate("document.querySelector('.pdlg-clip .clip-frame').matches(':focus-visible')"),
          f"{tag} the crop frame shows its focus ({focus_ring})")
    page.keyboard.press("Home")
    check(page.evaluate(CROP)["x"] < 0.005, f"{tag} Home moves the crop to the left edge")
    check(page.locator('.pdlg-clip .clip-nudge-btn[data-dy="-1"]').is_disabled(), f"{tag} up/down are off for a full-height crop")
    page.locator('.pdlg-clip .clip-nudge-btn[data-dx="1"]').click()
    check(page.evaluate(CROP)["x"] > 0.01, f"{tag} the arrow button moves the crop")
    # a drag to the right edge (mouse on desktop, a finger on the Fold)
    box = page.locator(".pdlg-clip .clip-stage").bounding_box()
    x0, y0 = box["x"] + box["width"] * 0.3, box["y"] + box["height"] / 2
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move(x0 + box["width"] * 0.4, y0, steps=6)
    page.mouse.move(x0 + box["width"], y0, steps=4)
    page.mouse.up()
    c = page.evaluate(CROP)
    check(abs(c["x"] + c["w"] - 1) < 0.01, f"{tag} dragging moves the crop, kept inside the photo ({c['x']:.3f})")
    check(page.evaluate(NO_HSCROLL), f"{tag} no horizontal scroll after the drag")

    # Esc closes, the focus goes back to the Library tile
    page.keyboard.press("Escape")
    page.wait_for_timeout(150)
    check(page.locator(".pdlg-clip").count() == 0, f"{tag} Esc closes the sheet")
    check(page.evaluate(f"document.activeElement?.closest('.hub-card')?.dataset.id === '{PHOTO_ID}'"),
          f"{tag} the focus goes back to the photo's tile")

    if name == "fold-cover" and lang == "en":
        make_clip_from_library(page, video, tag)
        make_clip_from_chat(page, video, tag)
    check(not errors, f"{tag} no page errors {errors[:2]}")
    ctx.close()


def make_clip_from_library(page, video: FakeVideo, tag: str) -> None:
    n0 = len(video.bodies)
    page.locator(f'.hub-card[data-id="{PHOTO_ID}"] .hub-thumb').click()
    page.wait_for_selector(".hub-lightbox .hub-lb-clip", timeout=5000)
    page.locator(".hub-lightbox .hub-lb-clip").click()
    page.wait_for_selector(".pdlg-clip .clip-photo", timeout=8000)
    page.fill(".pdlg-clip .clip-prompt", "the boat sails to the right")
    page.locator(".pdlg-clip .clip-frame").focus()
    page.keyboard.press("End")  # the blue half
    page.evaluate("""() => { const r = document.querySelector('.pdlg-clip .clip-range'); r.value = '3';
        r.dispatchEvent(new Event('input', {bubbles: true})); }""")
    check(page.locator(".pdlg-clip .clip-secs-out").inner_text() == "3 s", f"{tag} the duration shows its value")
    page.locator('.pdlg-clip input[value="final"]').check()
    page.fill(".pdlg-clip .clip-seed", "3000000000")
    page.locator('.pdlg-clip [data-action="make"]').click()
    page.wait_for_timeout(200)
    check(page.locator(".pdlg-clip .clip-error").is_visible() and page.locator(".pdlg-clip").count() == 1,
          f"{tag} a bad seed keeps the sheet open with the reason")
    page.fill(".pdlg-clip .clip-seed", "42")
    page.locator('.pdlg-clip [data-action="make"]').click()
    page.wait_for_selector(".pdlg-clip", state="detached", timeout=8000)
    check(wait_jobs(video, n0 + 1), f"{tag} the clip reached the video worker")
    body = video.bodies[n0]
    frame = frame_of(body)
    check((body["width"], body["height"], body["steps"], body["seed"], body["num_frames"]) == (704, 1280, 40, 42, 73),
          f"{tag} format, quality, seed and duration are sent ({body['width']}x{body['height']}, {body['steps']} steps)")
    check(frame.size == (506, 900) and frame.getpixel((250, 450)) == (0, 0, 255),
          f"{tag} the first frame is the part of the photo the preview kept ({frame.size})")
    page.wait_for_selector(".hub-panel.open .hub-job", timeout=8000)
    check(True, f"{tag} Activity opens with the job")
    # the clip in the Library, and "Same settings again"
    page.evaluate("document.querySelector('[data-hub=\"library\"]').click()")
    page.wait_for_selector(".hub-card.kind-video .hub-thumb", timeout=10000)
    page.locator(".hub-card.kind-video .hub-thumb").first.click()
    page.wait_for_selector(".hub-lightbox .hub-lb-clip", timeout=5000)
    again = page.locator(".hub-lightbox .hub-lb-clip")
    check(again.inner_text() == "Same settings again", f"{tag} a clip offers Same settings again")
    page.keyboard.press("Escape")  # the video autoplays: no pause needed for the check
    page.locator(".hub-card.kind-video .hub-thumb").first.click()
    page.wait_for_selector(".hub-lightbox .hub-lb-clip", timeout=5000)
    page.locator(".hub-lightbox .hub-lb-clip").click()
    check(wait_jobs(video, n0 + 2), f"{tag} Same settings again starts a clip")
    b2 = video.bodies[n0 + 1]
    same = all(b2[k] == body[k] for k in ("width", "height", "steps", "seed", "num_frames", "image_base64"))
    check(same, f"{tag} Same settings again sends the very same frame, seed, size, steps and duration")
    page.screenshot(path=f"{OUT}/fold-cover-activity.png")
    page.evaluate("document.getElementById('hubCloseBtn').click()")


def make_clip_from_chat(page, video: FakeVideo, tag: str) -> None:
    n0 = len(video.bodies)
    tmp = Path(tempfile.mkdtemp()) / "portrait.png"
    tmp.write_bytes(photo(900, 1600))
    page.set_input_files("#photoInput", str(tmp))
    page.wait_for_selector(".att-chip .chip-clip", timeout=8000)
    page.wait_for_timeout(300)
    if page.evaluate("document.querySelector('.app-shell').classList.contains('canvas-open')"):
        page.locator("#canvasCloseBtn").click()  # the photo opened in the Canvas sheet (the cover screen): back to the chat
        page.wait_for_timeout(300)
    chip = page.locator(".att-chip .chip-clip")
    hit = page.evaluate("""() => { const b = document.querySelector('.att-chip .chip-clip'); const r = b.getBoundingClientRect();
        const s = getComputedStyle(b, '::after'); return r.height + 2 * -parseFloat(s.top || 0); }""")
    check(hit >= 44, f"{tag} the attached photo's Make a clip button has a 44 px target ({hit})")
    check(bool(chip.get_attribute("aria-label")), f"{tag} the attachment's clip button has a label")
    chip.click()
    page.wait_for_selector(".pdlg-clip .clip-photo", timeout=8000)
    page.fill(".pdlg-clip .clip-prompt", "a slow zoom")
    page.locator('.pdlg-clip .clip-seg-btn[data-format="16:9"]').click()
    c = page.evaluate(CROP)
    check(abs(c["ratio"] - 16 / 9) < 0.03 and c["w"] > 0.98, f"{tag} a portrait photo to 16:9 keeps a full-width band")
    page.locator('.pdlg-clip [data-action="make"]').click()
    page.wait_for_selector(".pdlg-clip", state="detached", timeout=8000)
    check(wait_jobs(video, n0 + 1), f"{tag} the attached photo's clip reached the video worker")
    body = video.bodies[n0]
    check(frame_of(body).size[0] > frame_of(body).size[1] and (body["width"], body["height"]) == (960, 544),
          f"{tag} the attached photo is cropped to 16:9 and drafted at 960x544")
    page.wait_for_selector(".msg .user-text", timeout=5000)
    check("a slow zoom" in page.locator(".msg .user-text").last.inner_text(), f"{tag} the clip is a turn of the chat")
    page.wait_for_selector(".msg video.gen-image", timeout=15000)
    check(True, f"{tag} the clip shows in the chat")
    check(page.evaluate(NO_HSCROLL), f"{tag} no horizontal scroll in the chat")
    page.screenshot(path=f"{OUT}/fold-cover-chat.png")


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        video = FakeVideo()
        base = start_server(Path(d), video)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=EXE) if EXE else p.chromium.launch()
            for name, size in VIEWPORTS.items():
                run(browser, base, video, name, size)
            run(browser, base, video, "fold-cover", VIEWPORTS["fold-cover"], lang="it")
            browser.close()
    print(f"\n{len(failures)} failure(s)")
    return 1 if (CHECK and failures) else 0


if __name__ == "__main__":
    sys.exit(main())
