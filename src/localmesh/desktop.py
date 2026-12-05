"""Zero-friction desktop app launcher that starts LocalMesh and opens the Consumer Web UI."""

from __future__ import annotations

import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

import uvicorn

from localmesh.api import create_app
from localmesh.hardware.profiler import HardwareTier
from localmesh.mesh.coordinator import MeshCoordinator


def find_open_port(preferred: int = 8000, host: str = "127.0.0.1") -> int:
    """Return `preferred` if free, otherwise ask the OS for an available ephemeral port."""
    for port in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((host, port))
                return int(s.getsockname()[1])
        except OSError:
            continue
    return preferred


def launch_desktop_app(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    mock: bool = False,
    override_tier: Optional[HardwareTier] = None,
    models_dir: Optional[Path] = None,
    speculative: bool = True,
    mesh: Optional[MeshCoordinator] = None,
    auth_token: Optional[str] = None,
    open_browser: bool = True,
) -> None:
    """Start the local server and open the Web UI automatically in the default browser."""
    from localmesh.logs import setup_logging

    setup_logging()
    actual_port = find_open_port(preferred=port, host=host)
    browse_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{browse_host}:{actual_port}"
    if auth_token:
        url += f"/?token={auth_token}"

    if open_browser:
        def _open_when_ready() -> None:
            time.sleep(1.1)
            webbrowser.open(url)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    fastapi_app = create_app(
        mock=mock,
        override_tier=override_tier,
        models_dir=models_dir,
        speculative=speculative,
        mesh=mesh,
        auth_token=auth_token,
        enable_lan_discovery=(host == "0.0.0.0"),
        advertise_port=actual_port,
    )
    uvicorn.run(fastapi_app, host=host, port=actual_port)


if __name__ == "__main__":
    import os

    # LOCALMESH_NO_BROWSER / LOCALMESH_PORT: the release job starts the bundle headless to smoke-test it
    launch_desktop_app(open_browser=os.environ.get("LOCALMESH_NO_BROWSER") != "1",
                       port=int(os.environ.get("LOCALMESH_PORT") or 8000))
