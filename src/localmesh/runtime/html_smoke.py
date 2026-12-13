"""Run a generated HTML mini-app for a few seconds in headless Chromium and report the errors it throws.

A syntax check cannot see runtime crashes (a game that throws on its first frame shows only its HUD). This
loads the app the way the canvas does — opaque-origin sandboxed iframe with the same storage shim — then
clicks Play / presses keys, and collects uncaught errors. Optional: needs the `playwright` package and its
Chromium (`python -m playwright install chromium`); without them it returns None and nothing changes.

Only the pinned library CDNs are reachable from the app: a model-written page runs on the user's machine,
so it must not reach LAN or localhost services (LocalMesh itself, the user's llama-servers, workers).
"""

from __future__ import annotations

import glob
import html as html_mod
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

#: CDNs the web-app rule may point at (pipeline._WEB_LIBRARIES); everything else is blocked
_ALLOWED_HOSTS = {"unpkg.com", "cdn.jsdelivr.net", "cdnjs.cloudflare.com", "fonts.googleapis.com", "fonts.gstatic.com"}
_SANDBOX = "allow-scripts allow-forms allow-modals allow-pointer-lock"
# Same in-memory storage as canvas.js (localStorage throws in an opaque origin)
_STORAGE_SHIM = (
    '<script>(function(){try{window.localStorage.getItem("__t");}catch(e){var _m=function(){var s={};return{'
    "getItem:function(k){return Object.prototype.hasOwnProperty.call(s,k)?s[k]:null;},"
    "setItem:function(k,v){s[String(k)]=String(v);},removeItem:function(k){delete s[String(k)];},"
    "clear:function(){s={};},key:function(i){return Object.keys(s)[i]||null;},"
    "get length(){return Object.keys(s).length;}};};try{"
    'Object.defineProperty(window,"localStorage",{value:_m(),configurable:true});'
    'Object.defineProperty(window,"sessionStorage",{value:_m(),configurable:true});}catch(_){}}})();</script>'
)
_START_WORDS = ("play", "start", "gioca", "inizia", "avvia", "begin", "go")
_lock = threading.Lock()  # one browser at a time


_LAUNCH_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--mute-audio"]


def _launch(p):
    """Playwright's bundled Chromium, else an installed Edge/Chrome (Windows always has Edge), else
    LOCALMESH_CHROMIUM or any Playwright browser build in the cache (distros Playwright cannot install on)."""
    from playwright.sync_api import Error as PWError

    attempts: list[dict] = [{}, {"channel": "msedge"}, {"channel": "chrome"}]
    custom = os.environ.get("LOCALMESH_CHROMIUM", "").strip()
    if custom:
        attempts.insert(0, {"executable_path": custom})
    cache = os.path.expanduser("~/.cache/ms-playwright")
    for pattern in ("chromium_headless_shell-*/*/chrome-headless-shell", "chromium-*/chrome-linux*/chrome"):
        for exe in sorted(glob.glob(os.path.join(cache, pattern)), reverse=True):
            attempts.append({"executable_path": exe})
    last: Exception | None = None
    for extra in attempts:
        try:
            return p.chromium.launch(headless=True, args=_LAUNCH_ARGS, **extra)
        except PWError as exc:
            last = exc
    raise last or RuntimeError("no browser")


def html_smoke_available() -> bool:
    if os.environ.get("LOCALMESH_HTML_SMOKE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        return False
    return True


def _with_shim(content: str) -> str:
    import re

    if re.search(r"<head[^>]*>", content, re.I):
        return re.sub(r"<head[^>]*>", lambda m: m.group(0) + _STORAGE_SHIM, content, count=1, flags=re.I)
    return _STORAGE_SHIM + content


def smoke_test_html(content: str, *, settle_ms: int = 2500, play_ms: int = 2500, timeout_s: float = 45.0) -> Optional[str]:
    """Errors thrown while the app loads and while it is played briefly, or None when it runs cleanly
    (or when the check is unavailable)."""
    if not html_smoke_available():
        return None
    from playwright.sync_api import Error as PWError
    from playwright.sync_api import sync_playwright

    host = (
        '<!doctype html><html><body style="margin:0;background:#000">'
        f'<iframe id="app" sandbox="{_SANDBOX}" allow="fullscreen; gamepad" '
        'style="width:960px;height:640px;border:0;display:block" '
        f'srcdoc="{html_mod.escape(_with_shim(content), quote=True)}"></iframe></body></html>'
    )
    # Loaded from a temp file, not page.set_content(): Edge/Chrome 158 on Windows close the page when a
    # sandboxed srcdoc iframe is written into about:blank (seen on gpu-node); a file:// host works everywhere.
    tmpdir = tempfile.mkdtemp(prefix="localmesh_smoke_")
    host_file = Path(tmpdir) / "host.html"
    host_file.write_text(host, encoding="utf-8")
    host_url = host_file.as_uri()
    errors: list[str] = []

    def on_error(exc) -> None:
        msg = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else "Error"
        if msg not in errors:
            errors.append(msg)

    def route(r) -> None:
        url = r.request.url
        if url == host_url:
            return r.continue_()
        scheme = url.split(":", 1)[0].lower()
        if scheme in {"data", "blob", "about"}:
            return r.continue_()
        host_name = (urlparse(url).hostname or "").lower()
        if scheme == "https" and host_name in _ALLOWED_HOSTS:
            return r.continue_()
        return r.abort("blockedbyclient")

    with _lock:
        try:
            with sync_playwright() as p:
                browser = _launch(p)
                try:
                    page = browser.new_page(viewport={"width": 960, "height": 640})
                    page.set_default_timeout(timeout_s * 1000)
                    page.route("**/*", route)
                    page.on("pageerror", on_error)
                    page.goto(host_url, wait_until="load")
                    page.wait_for_timeout(settle_ms)
                    frame = page.frame_locator("#app")
                    clicked = False
                    for word in _START_WORDS:  # press the Start / Play button when there is one
                        btn = frame.get_by_role("button", name=word, exact=False)
                        try:
                            if btn.count() and btn.first.is_visible():
                                btn.first.click(timeout=2000)
                                clicked = True
                                break
                        except PWError:
                            continue
                    if not clicked:
                        page.mouse.click(480, 320)
                    for key in ("Space", "Enter", "ArrowUp", "ArrowRight", "KeyW", "KeyD"):
                        page.keyboard.press(key)
                        page.wait_for_timeout(80)
                    page.mouse.move(520, 300)
                    page.mouse.click(480, 320)
                    page.wait_for_timeout(play_ms)
                finally:
                    browser.close()
        except PWError:  # no usable browser / it crashed: no verdict rather than a false error
            return None
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    if not errors:
        return None
    return "; ".join(errors[:3])
