"""Safe, opt-in headless Blender script runner exporting interactive GLB 3D models for LocalMesh Canvas."""

from __future__ import annotations

import ast
import base64
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
from typing import Optional

from pydantic import BaseModel


_BLENDER_BLOCKED_MODULES = {
    "subprocess",
    "socket",
    "http",
    "urllib",
    "urllib3",
    "requests",
    "httpx",
    "aiohttp",
    "shutil",
    "ctypes",
    "winreg",
    "importlib",
    "webbrowser",
    "ftplib",
    "smtplib",
    "ssl",
    "pickle",
    "marshal",
}
_BLENDER_BLOCKED_BARE_CALLS = {
    "exec",
    "eval",
    "compile",
    "__import__",
}
_BLENDER_BLOCKED_OS_CALLS = {
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
}


class BlenderRunResult(BaseModel):
    """Outcome of running a Blender Python (bpy) script in headless background mode."""

    executed: bool
    returncode: int = 0
    elapsed_ms: float = 0.0
    blender_path: Optional[str] = None
    glb_base64: Optional[str] = None
    glb_size_bytes: int = 0
    preview_png: Optional[str] = None
    stdout: str = ""
    stderr: str = ""
    blocked_reason: Optional[str] = None
    #: "bwrap" = ran in the bubblewrap sandbox; "none" = only the static guard applied
    isolation: str = "none"


def find_blender_binary() -> Optional[Path]:
    """Locate an installed Blender executable across Windows, macOS, and Linux."""
    direct = shutil.which("blender")
    if direct:
        return Path(direct)

    system = platform.system().lower()
    if system == "windows":
        base = Path(r"C:\Program Files\Blender Foundation")
        if base.is_dir():
            candidates = sorted(base.glob("Blender*/blender.exe"), reverse=True)
            if candidates:
                return candidates[0]
    elif system == "darwin":
        mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if mac_app.is_file():
            return mac_app
    else:
        for cand in ("/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"):
            if Path(cand).is_file():
                return Path(cand)
    return None


# Third-party packages that are NOT bundled with Blender's Python: a script importing them is not a
# Blender script (usually the model mixed up a matplotlib chart with a 3D scene).
_NOT_IN_BLENDER = {"matplotlib", "pandas", "seaborn", "plotly", "scipy", "sklearn", "torch", "cv2", "PIL"}


def check_blender_script_safety(code: str) -> Optional[str]:
    """Static AST guard rejecting network/process/destructive calls in bpy scripts."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        msg = str(exc)
        if any(k in msg for k in ("was never closed", "unexpected EOF", "EOF while scanning", "expected an indented block")):
            last = len(code.rstrip().splitlines())
            if exc.lineno and exc.lineno >= last - 40:
                return (
                    "The script is incomplete: the answer was cut off before the end "
                    f"(SyntaxError: {msg}). Press Regenerate."
                )
        return f"SyntaxError: {msg}"

    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    if "bpy" not in imported:
        return "This is not a Blender script (it never imports bpy). Press Regenerate to get a Blender 3D script."
    foreign = sorted(imported & _NOT_IN_BLENDER)
    if foreign:
        return (
            f"The script imports {', '.join(foreign)}, which is not available inside Blender. "
            "Press Regenerate to get a pure Blender (bpy) script."
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _BLENDER_BLOCKED_MODULES:
                    return f"Blocked import in Blender sandbox: '{root}'"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _BLENDER_BLOCKED_MODULES:
                return f"Blocked import in Blender sandbox: '{root}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLENDER_BLOCKED_BARE_CALLS:
                return f"Blocked call in Blender sandbox: '{node.func.id}'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _BLENDER_BLOCKED_OS_CALLS:
                # Allow benign list.remove() / bpy.data.*.remove(); block os/shutil/pathlib filesystem/process calls
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                if node.func.attr in {"system", "popen", "rmtree", "unlink", "rmdir"} or owner in {"os", "shutil", "pathlib"}:
                    return f"Blocked call in Blender sandbox: '{owner}.{node.func.attr}'".lstrip(".")
    return None


_BLENDER_EXPORT_POSTHOOK = """
# --- LocalMesh automatic GLB export post-hook ---
try:
    import bpy as _lm_bpy
    _lm_out_glb = {glb_path!r}
    _lm_bpy.ops.export_scene.gltf(
        filepath=_lm_out_glb,
        export_format='GLB',
        export_apply=True,
    )
except Exception as _lm_exc:
    print("LOCALMESH_GLB_EXPORT_ERROR:", _lm_exc)
"""


def run_blender_script(
    code: str,
    *,
    blender_binary: Optional[Path] = None,
    timeout_s: float = 45.0,
) -> BlenderRunResult:
    """Execute a user-approved bpy script in headless Blender and export scene.glb for 3D Canvas."""
    blocked = check_blender_script_safety(code)
    if blocked:
        return BlenderRunResult(executed=False, blocked_reason=blocked)

    blender = blender_binary or find_blender_binary()
    if blender is None or not blender.exists():
        return BlenderRunResult(
            executed=False,
            blocked_reason="Blender executable not found on this machine. Install Blender or add it to PATH.",
        )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="localmesh_blender_") as tmp:
        tmp_path = Path(tmp)
        glb_path = tmp_path / "scene.glb"
        script_path = tmp_path / "task.py"

        full_code = code.rstrip() + "\n" + _BLENDER_EXPORT_POSTHOOK.format(glb_path=str(glb_path))
        script_path.write_text(full_code, encoding="utf-8")

        env: dict[str, str] = {
            "TEMP": str(tmp_path),
            "TMP": str(tmp_path),
        }
        for safe_key in ("PATH", "SYSTEMROOT", "COMSPEC", "WINDIR", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA"):
            if safe_key in os.environ:
                env[safe_key] = os.environ[safe_key]

        argv = [str(blender), "--background", "--factory-startup", "--python", str(script_path)]
        # Same bubblewrap sandbox as the Python runner (no network, read-only FS, hidden $HOME, only the
        # work dir writable); the Blender install dir is re-mounted read-only when it lives in $HOME.
        from localmesh.runtime.code_exec import _bwrap_command

        blender_root = str(Path(os.path.realpath(blender)).parent)
        sandboxed = _bwrap_command(
            tmp_path,
            argv,
            extra_ro=[blender_root],
            probe_argv=[str(blender), "--background", "--factory-startup", "--version"],
        )
        if sandboxed:
            env["HOME"] = str(tmp_path)
        isolation = "bwrap" if sandboxed else "none"
        try:
            proc = subprocess.run(
                sandboxed or argv,
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return BlenderRunResult(
                executed=False,
                blender_path=str(blender),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                blocked_reason=f"Blender execution timed out after {int(timeout_s)}s.",
            )
        except OSError as exc:
            return BlenderRunResult(
                executed=False,
                blender_path=str(blender),
                blocked_reason=f"Failed to launch Blender: {exc}",
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        glb_b64: Optional[str] = None
        glb_size = 0
        if glb_path.exists() and glb_path.stat().st_size > 0:
            raw_glb = glb_path.read_bytes()
            glb_size = len(raw_glb)
            if glb_size <= 24 * 1024 * 1024:
                glb_b64 = "data:model/gltf-binary;base64," + base64.b64encode(raw_glb).decode("ascii")

        preview_png: Optional[str] = None
        for p in sorted(tmp_path.glob("*.png")):
            if p.stat().st_size <= 6 * 1024 * 1024:
                preview_png = "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
                break

        return BlenderRunResult(
            isolation=isolation,
            executed=True,
            returncode=proc.returncode,
            elapsed_ms=elapsed_ms,
            blender_path=str(blender),
            glb_base64=glb_b64,
            glb_size_bytes=glb_size,
            preview_png=preview_png,
            stdout=(proc.stdout or "")[-2000:],
            stderr=(proc.stderr or "")[-2000:],
        )
