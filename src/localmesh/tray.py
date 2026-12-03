"""Cross-platform System Tray launcher for LocalMesh (Windows, macOS, Linux)."""

from __future__ import annotations

import threading
import time
import webbrowser
from typing import Optional

import httpx
import uvicorn


def _create_tray_icon_image():
    """Draw the LocalMesh geometric mesh icon in memory (64x64 RGBA) using Pillow."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (6, 9, 14, 255))
    draw = ImageDraw.Draw(img)
    # Rounded border
    draw.rounded_rectangle([2, 2, 61, 61], radius=14, fill=(11, 16, 23, 255), outline=(16, 185, 129, 255), width=3)
    # Mesh links
    draw.line([(32, 16), (17, 46)], fill=(16, 185, 129, 255), width=3)
    draw.line([(32, 16), (47, 46)], fill=(34, 211, 238, 255), width=3)
    draw.line([(17, 46), (47, 46)], fill=(16, 185, 129, 220), width=3)
    # 3 Mesh nodes
    draw.ellipse([26, 10, 38, 22], fill=(16, 185, 129, 255))
    draw.ellipse([11, 40, 23, 52], fill=(34, 211, 238, 255))
    draw.ellipse([41, 40, 53, 52], fill=(16, 185, 129, 255))
    return img


def run_tray_app(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    real: bool = True,
    speculative: bool = True,
    override_tier: Optional[int] = None,
    open_on_start: bool = True,
    auth_token: Optional[str] = None,
) -> None:
    """Start LocalMesh server in a background thread and show a native System Tray icon."""
    try:
        import pystray
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "System tray mode requires optional packages `pystray` and `pillow`. "
            "Install them with: pip install pystray pillow"
        ) from exc

    from localmesh.api import create_app
    from localmesh.hardware.profiler import HardwareTier

    tier_enum = HardwareTier(override_tier) if override_tier is not None else None
    app = create_app(
        mock=not real,
        override_tier=tier_enum,
        speculative=speculative,
        auth_token=auth_token,
        enable_lan_discovery=(host == "0.0.0.0"),
        advertise_port=port,
    )

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    browse_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{browse_host}:{port}"
    open_url = f"{url}/?token={auth_token}" if auth_token else url
    auth_headers = {"X-LocalMesh-Token": auth_token} if auth_token else {}

    if open_on_start:
        def _open_when_ready() -> None:
            for _ in range(40):
                try:
                    if httpx.get(f"{url}/health", timeout=0.5).status_code == 200:
                        webbrowser.open(open_url)
                        return
                except Exception:
                    time.sleep(0.25)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    def on_open(icon_obj, item) -> None:
        webbrowser.open(open_url)

    def on_unload(icon_obj, item) -> None:
        try:
            httpx.post(f"{url}/api/pool/unload", headers=auth_headers, timeout=2.0)
        except Exception:
            pass

    def on_quit(icon_obj, item) -> None:
        server.should_exit = True
        icon_obj.stop()
        # Wait for uvicorn's lifespan shutdown so llama-server children are terminated, not orphaned.
        server_thread.join(timeout=15.0)

    menu = pystray.Menu(
        pystray.MenuItem("Open LocalMesh", on_open, default=True),
        pystray.MenuItem("Free VRAM / RAM", on_unload),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit LocalMesh", on_quit),
    )

    tray = pystray.Icon("LocalMesh", _create_tray_icon_image(), f"LocalMesh ({url})", menu)
    tray.run()
