"""Check a clean LocalMesh install made by the one-line installer (CI: .github/workflows/clean-install.yml).

    python scripts/install_check.py installed [--app-dir DIR] [--port 8790]
        the venv and CLI exist; the server starts in mock mode (no model downloads); /health answers; /api/system
        reports the version in the checkout's pyproject.toml; the web UI and every script/style it links load;
        `localmesh update --check` knows it is a git checkout. The server is stopped at the end.

    python scripts/install_check.py uninstalled [--app-dir DIR]
        the app folder is gone and the data folder (~/.localmesh) is still there.

Standard library only: it runs with any Python 3.11+, outside the installed venv.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

DATA_DIR = Path.home() / ".localmesh"
DEFAULT_APP = DATA_DIR / "app"


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def get(url: str, timeout: float = 10.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (loopback only)
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        return err.code, ""


def cli_path(app: Path) -> Path:
    return app / ".venv" / ("Scripts/localmesh.exe" if os.name == "nt" else "bin/localmesh")


def check_installed(app: Path, port: int) -> None:
    cli = cli_path(app)
    if not cli.exists():
        fail(f"{cli} is missing")
    version = tomllib.loads((app / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    print(f"installed checkout {app}, pyproject version {version}")

    out = subprocess.run([str(cli), "update", "--check"], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "COLUMNS": "200"})
    print(out.stdout.strip() or out.stderr.strip())
    if out.returncode != 0 or "git checkout" not in out.stdout:
        fail(f"`localmesh update --check` did not recognise the git checkout (exit {out.returncode})")

    log = open(app.parent / "install-check-serve.log", "w", encoding="utf-8")  # noqa: SIM115 (closed below)
    env = {**os.environ, "LOCALMESH_NO_BROWSER": "1"}
    env.pop("LOCALMESH_TOKEN", None)
    server = subprocess.Popen([str(cli), "serve", "--mock", "--host", "127.0.0.1", "--port", str(port)],
                              stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            if server.poll() is not None:
                break
            try:
                if get(f"{base}/health", timeout=2)[0] == 200:
                    break
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1)
        else:
            fail("/health did not answer within 120 s")
        if server.poll() is not None:
            log.flush()
            print((app.parent / "install-check-serve.log").read_text(encoding="utf-8")[-3000:])
            fail(f"the server exited with {server.returncode}")
        print("/health ok")

        import json

        status, body = get(f"{base}/api/system")
        if status != 200:
            fail(f"/api/system answered {status}")
        build = json.loads(body).get("build") or {}
        if build.get("version") != version:
            fail(f"/api/system reports version {build.get('version')!r}, the checkout is {version!r}")
        print(f"/api/system ok (version {build.get('version')}, build {build.get('label')})")

        status, html = get(f"{base}/")
        if status != 200 or "<html" not in html.lower():
            fail(f"the web UI did not load ({status})")
        assets = sorted(set(re.findall(r'<(?:script[^>]+src|link[^>]+href)="(/[^"#?]+)', html)))
        if not any(a.endswith(".js") for a in assets):
            fail("the web UI links no script")
        for path in assets:
            code, _ = get(base + path)
            if code != 200:
                fail(f"{path} answered {code}")
        print(f"web UI ok ({len(assets)} linked files load)")
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()


def check_uninstalled(app: Path) -> None:
    if app.exists():
        fail(f"{app} still exists after uninstall")
    if not (DATA_DIR / "sessions.db").is_file():  # written by the server started in the "installed" stage
        fail(f"{DATA_DIR / 'sessions.db'} is gone: uninstall must keep user data")
    print(f"uninstall ok: {app} removed, {DATA_DIR} kept ({sorted(p.name for p in DATA_DIR.iterdir())})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("installed", "uninstalled"))
    ap.add_argument("--app-dir", type=Path, default=Path(os.environ.get("LOCALMESH_HOME") or DEFAULT_APP))
    ap.add_argument("--port", type=int, default=8790)
    args = ap.parse_args()
    if args.stage == "installed":
        check_installed(args.app_dir, args.port)
    else:
        check_uninstalled(args.app_dir)
    print("OK")


if __name__ == "__main__":
    main()
