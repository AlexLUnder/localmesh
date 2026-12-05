"""Safe, short-timeout local Python execution for the coder specialist on attached session files."""

from __future__ import annotations

import ast
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tempfile
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field


_SCRIPT_TAG_RE = re.compile(r"<script(?![^>]*\bsrc=)([^>]*)>(.*?)</script>", re.DOTALL | re.IGNORECASE)
_SCRIPT_TYPE_RE = re.compile(r"""\btype\s*=\s*["']?([^"'\s>]+)""", re.IGNORECASE)
_CLASSIC_JS_TYPES = {"", "text/javascript", "application/javascript", "text/ecmascript", "application/ecmascript"}
_JSON_SCRIPT_TYPES = {"importmap", "application/json", "application/ld+json", "speculationrules"}


_NODE_LOC_RE = re.compile(r":(\d+)\s*$")
_NODE_ERR_RE = re.compile(r"^\s*(\w*Error\b.*)$", re.MULTILINE)


def _node_check(node_bin: str, code: str, suffix: str, timeout_s: float, *, line_offset: int = 0,
                kind: str = "script") -> Optional[str]:
    """`node --check` one script. The error names the line in the HTML file and shows the code, e.g.
    "SyntaxError: Unexpected token ';' (line 214 of the HTML, module script)" + the code line and caret."""
    with tempfile.TemporaryDirectory(prefix="localmesh_js_") as tmpdir:
        js_path = Path(tmpdir) / f"app{suffix}"
        js_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [node_bin, "--check", str(js_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.SubprocessError, OSError):
            return None
        if proc.returncode == 0:
            return None
        raw = (proc.stderr or proc.stdout or "").replace(str(js_path), kind)
    lines = raw.strip().splitlines()
    err_m = _NODE_ERR_RE.search(raw)
    headline = err_m.group(1).strip() if err_m else "SyntaxError"
    loc_m = _NODE_LOC_RE.search(lines[0]) if lines else None
    if loc_m:
        headline += f" (line {int(loc_m.group(1)) + line_offset} of the HTML, {kind})"
        # node prints: location, code line, caret line
        snippet = "\n".join(lines[1:3]).rstrip()
        return f"{headline}\n{snippet}" if snippet.strip() else headline
    return headline


def validate_html_js(html_code: str, *, timeout_s: float = 5.0) -> Optional[str]:
    """Validate HTML5 structure and inline script syntax (`node --check` when available).

    Each inline script is checked by its type, as the browser runs it: classic scripts as .js, ES modules
    (`type="module"`, e.g. Three.js with an import map) as .mjs, import maps / JSON blocks as JSON; other types
    (shaders, templates) are data and are skipped. Checking an import map as JavaScript failed every Three.js
    game and triggered a pointless full rewrite. The first line of an error is a short summary."""
    stripped = html_code.strip()
    lower = stripped.lower()
    if "<html" not in lower and "<!doctype html" not in lower:
        return "HTML output is missing <!DOCTYPE html> / <html> root."
    if "</html>" not in lower:
        return "HTML output appears truncated (missing closing </html> tag)."

    scripts: list[tuple[str, str, int]] = []  # (suffix, code, line offset in the HTML)
    for m in _SCRIPT_TAG_RE.finditer(stripped):
        attrs, body = m.group(1), m.group(2)
        if not body.strip():
            continue
        tm = _SCRIPT_TYPE_RE.search(attrs)
        stype = (tm.group(1) if tm else "").strip().lower()
        offset = stripped.count("\n", 0, m.start(2))
        if stype in _JSON_SCRIPT_TYPES:
            try:
                json.loads(body)
            except ValueError as exc:
                return f'<script type="{stype}"> is not valid JSON: {exc}'
        elif stype == "module":
            scripts.append((".mjs", body, offset))
        elif stype in _CLASSIC_JS_TYPES:
            scripts.append((".js", body, offset))
    if not scripts:
        return None

    node_bin = shutil.which("node")
    if not node_bin:
        return None
    for suffix, body, offset in scripts:
        err = _node_check(node_bin, body, suffix, timeout_s, line_offset=offset,
                          kind="module script" if suffix == ".mjs" else "script")
        if err:
            return err
    return None


_BLOCKED_MODULES = {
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
    "os",
    "sys",
    "pathlib",
    "importlib",
    "builtins",
    "glob",
    "tempfile",
    "signal",
    "multiprocessing",
    "threading",
    "pickle",
    "marshal",
    "shelve",
    "webbrowser",
    "ftplib",
    "smtplib",
    "ssl",
}
_BLOCKED_CALLS = {
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
    "exec",
    "eval",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "input",
}
_BLOCKED_DUNDER_ATTRS = {
    "__builtins__",
    "__globals__",
    "__subclasses__",
    "__class__",
    "__bases__",
    "__mro__",
    "__import__",
    "__code__",
    "__closure__",
    "__dict__",
}


class GeneratedChart(BaseModel):
    """PNG or SVG chart emitted by a coder Python script."""

    filename: str
    kind: Literal["image", "svg"]
    content: str


class CodeExecutionResult(BaseModel):
    """Outcome of running a coder-generated Python snippet in an isolated temp folder."""

    executed: bool
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    blocked_reason: Optional[str] = None
    charts: list[GeneratedChart] = Field(default_factory=list)
    #: "bwrap" when the script ran in a bubblewrap sandbox (no network, read-only FS, hidden $HOME),
    #: "none" when only the static check + resource limits applied.
    isolation: str = "none"


def check_code_safety(code: str) -> Optional[str]:
    """Static AST check rejecting network/process/destructive filesystem operations."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _BLOCKED_MODULES:
                    return f"Import bloccato in sandbox: '{root}'"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _BLOCKED_MODULES:
                return f"Import bloccato in sandbox: '{root}'"
        elif isinstance(node, ast.Attribute) and node.attr in _BLOCKED_DUNDER_ATTRS:
            return f"Blocked unsafe attribute in sandbox: '{node.attr}'"
        elif isinstance(node, ast.Name) and node.id in _BLOCKED_DUNDER_ATTRS:
            return f"Blocked unsafe identifier in sandbox: '{node.id}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALLS:
                return f"Blocked call in sandbox: '{node.func.id}'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _BLOCKED_CALLS:
                return f"Blocked call in sandbox: '{node.func.attr}'"
            if isinstance(node.func, ast.Name) and node.func.id == "open" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    p = arg0.value.strip()
                    if ".." in p or p.startswith(("/", "\\", "~")) or (len(p) >= 2 and p[1] == ":"):
                        return f"Blocked path traversal in open(): '{p}'"
    return None


_MATPLOTLIB_WRAPPER = """
import matplotlib as _lm_mpl
_lm_mpl.use("Agg")
import matplotlib.pyplot as _lm_plt
_lm_chart_counter = [0]
def _lm_save_all(*_args, **_kwargs):
    for _fnum in list(_lm_plt.get_fignums()):
        _lm_chart_counter[0] += 1
        _lm_plt.figure(_fnum).savefig(f"chart_{_lm_chart_counter[0]}.png", dpi=140, bbox_inches="tight")
    _lm_plt.close("all")
_lm_plt.show = _lm_save_all
""".lstrip()

_MATPLOTLIB_POSTHOOK = """
try:
    import os as _lm_os
    import matplotlib.pyplot as _lm_plt_end
    if _lm_plt_end.get_fignums() and _lm_chart_counter[0] == 0 and not any(
        _f.lower().endswith((".png", ".svg")) for _f in _lm_os.listdir(".")
    ):
        _lm_save_all()
except Exception:
    pass
"""


_CODE_SUFFIXES = {".py", ".pyc", ".pyw", ".pth", ".so", ".pyd", ".dll", ".dylib"}


try:  # imported in the parent: preexec_fn must not import inside a forked multi-threaded child
    import resource as _resource
except ImportError:  # Windows
    _resource = None  # type: ignore[assignment]


def _limit_child_resources() -> None:  # pragma: no cover - runs in the forked child (POSIX only)
    """Best-effort OS limits for generated scripts: memory, CPU time, file size, no core dumps."""
    resource = _resource
    if resource is None:
        return
    try:
        mem = 2 * 1024 * 1024 * 1024  # 2 GB address space (matplotlib/pandas need headroom)
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


def _python_install_roots() -> list[str]:
    """Directories the interpreter needs (venv + base install), following the symlink chain of sys.executable."""
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, getattr(sys, "base_exec_prefix", sys.base_prefix)}
    cur = os.path.abspath(sys.executable)
    for _ in range(12):
        roots.add(os.path.dirname(os.path.dirname(cur)))  # <root>/bin/python -> <root>
        if not os.path.islink(cur):
            break
        target = os.readlink(cur)
        cur = target if os.path.isabs(target) else os.path.normpath(os.path.join(os.path.dirname(cur), target))
    return sorted(r for r in roots if r and os.path.isdir(r))


# probe result per sandboxed executable (python, blender, ...)
_BWRAP_OK: dict[str, bool] = {}


def _bwrap_command(
    tmp_path: Path,
    argv: list[str],
    *,
    extra_ro: Optional[list[str]] = None,
    probe_argv: Optional[list[str]] = None,
) -> Optional[list[str]]:
    """Wrap `argv` in bubblewrap: no network, read-only filesystem, $HOME and /tmp hidden, only the work dir writable.

    Returns None when bubblewrap is unavailable/unusable (non-Linux, not installed, user namespaces
    disabled) or when LOCALMESH_SANDBOX=off.
    """
    if not sys.platform.startswith("linux") or os.environ.get("LOCALMESH_SANDBOX", "auto").lower() == "off":
        return None
    bwrap = shutil.which("bwrap")
    probe = probe_argv or [sys.executable, "-I", "-c", "pass"]
    probe_key = probe[0]
    if not bwrap or _BWRAP_OK.get(probe_key) is False:
        return None
    home = os.path.expanduser("~")
    cmd = [
        bwrap,
        "--die-with-parent",
        "--unshare-all",  # network, IPC, PID, UTS, cgroup, user namespaces
        "--new-session",
        # the server's environment holds its access token and API keys: start from nothing
        "--clearenv",
        "--setenv", "PATH", os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin",
        "--setenv", "LANG", os.environ.get("LANG") or "C.UTF-8",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        # /run holds the session D-Bus and systemd sockets: through them a command could start a process
        # outside the sandbox (systemd-run --user), with network and the real $HOME
        "--tmpfs", "/run",
    ]
    for hidden in ("/home", "/root"):  # other users' homes too, not only ours
        if os.path.isdir(hidden):
            cmd += ["--tmpfs", hidden]
    if home and home != "/" and not home.startswith(("/home/", "/root")):
        cmd += ["--tmpfs", home]  # hides ~/.ssh, browser profiles, tokens...
    for root in [*_python_install_roots(), *(extra_ro or [])]:
        # interpreters that live under a hidden directory are shown again, read-only
        if root and os.path.isdir(root) and root.startswith(("/tmp", "/home/", "/root/", home)) and root != home:
            cmd += ["--ro-bind", root, root]
    work = str(tmp_path)
    cmd += ["--bind", work, work, "--chdir", work, "--setenv", "HOME", work, "--setenv", "TMPDIR", work]
    if probe_key not in _BWRAP_OK:
        try:
            res = subprocess.run(cmd + probe, capture_output=True, timeout=30, check=False)
            _BWRAP_OK[probe_key] = res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            _BWRAP_OK[probe_key] = False
        if not _BWRAP_OK[probe_key]:
            return None
    return cmd + argv


def sandbox_status() -> str:
    """"bwrap" if generated scripts will run in a bubblewrap sandbox on this host, else "none"."""
    import tempfile as _tf

    with _tf.TemporaryDirectory(prefix="localmesh_probe_") as d:
        return "bwrap" if _bwrap_command(Path(d), [sys.executable, "-I", "-c", "pass"]) else "none"


_MPL_LOCK = threading.Lock()
_MPL_READY: dict[str, bool] = {}


def _matplotlib_cache_dir() -> Optional[Path]:
    """A persistent matplotlib config/cache dir, warmed once outside the sandbox (no user code runs there).

    Each run used a fresh temp MPLCONFIGDIR, so matplotlib rebuilt its font cache every time: seconds on Linux,
    over 12 s (the run's whole time limit) on a cold macOS."""
    from localmesh.runtime.downloader import default_localmesh_dir

    d = default_localmesh_dir() / "cache" / "matplotlib"
    key = str(d)
    with _MPL_LOCK:
        if key in _MPL_READY:
            return d if _MPL_READY[key] else None
        try:
            d.mkdir(parents=True, exist_ok=True)
            if not any(d.glob("fontlist-*.json")):
                subprocess.run([sys.executable, "-I", "-c", "import matplotlib; matplotlib.use('Agg'); import matplotlib.font_manager"],
                               env={**{k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "LANG")},
                                    "MPLCONFIGDIR": key, "MPLBACKEND": "Agg"},
                               capture_output=True, timeout=180, check=False)
            _MPL_READY[key] = any(d.glob("fontlist-*.json"))
        except (OSError, subprocess.SubprocessError):
            _MPL_READY[key] = False
        return d if _MPL_READY[key] else None


def execute_python_in_tempdir(
    code: str,
    *,
    files: Optional[dict[str, str]] = None,
    timeout_s: float = 12.0,
    max_output_chars: int = 1600,
) -> CodeExecutionResult:
    """Materialize attached session files into a temp dir and run the Python snippet safely."""
    blocked = check_code_safety(code)
    if blocked:
        return CodeExecutionResult(executed=False, blocked_reason=blocked)

    with tempfile.TemporaryDirectory(prefix="localmesh_exec_") as tmp:
        tmp_path = Path(tmp)
        for fname, content in (files or {}).items():
            safe_name = Path(fname).name
            # Attached data files must never become importable code that bypasses the static check.
            if not safe_name or safe_name.startswith(".") or Path(safe_name).suffix.lower() in _CODE_SUFFIXES:
                continue
            (tmp_path / safe_name).write_text(content, encoding="utf-8")

        uses_mpl = "matplotlib" in code or "pyplot" in code or "plt." in code
        wrapped_code = f"{_MATPLOTLIB_WRAPPER}\n{code}\n{_MATPLOTLIB_POSTHOOK}" if uses_mpl else code

        script_path = tmp_path / "_localmesh_task.py"
        script_path.write_text(wrapped_code, encoding="utf-8")

        # Scrubbed environment: never leak host API keys, tokens, or user credentials into subprocess
        env: dict[str, str] = {
            "MPLBACKEND": "Agg",
            "PYTHONNOUSERSITE": "1",
            "TEMP": str(tmp_path),
            "TMP": str(tmp_path),
        }
        for safe_key in ("PATH", "SYSTEMROOT", "COMSPEC", "WINDIR", "LANG", "LC_ALL"):
            if safe_key in os.environ:
                env[safe_key] = os.environ[safe_key]

        try:
            # -I: isolated mode (ignore PYTHON* env vars and user site-packages)
            argv = [sys.executable, "-I", str(script_path)]
            mpl_cache = _matplotlib_cache_dir() if uses_mpl else None
            for f in (mpl_cache.glob("fontlist-*.json") if mpl_cache else []):
                shutil.copy2(f, tmp_path / f.name)  # matplotlib finds its font cache: no rebuild in each run
            sandboxed = _bwrap_command(tmp_path, argv)
            env["MPLCONFIGDIR"] = str(tmp_path)
            proc = subprocess.run(
                sandboxed or argv,
                cwd=str(tmp_path),
                env=env,
                preexec_fn=_limit_child_resources if _resource is not None else None,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )

            charts: list[GeneratedChart] = []
            for p in sorted(tmp_path.iterdir()):
                if not p.is_file():
                    continue
                ext = p.suffix.lower()
                if ext == ".png" and p.stat().st_size <= 4 * 1024 * 1024:
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    charts.append(
                        GeneratedChart(
                            filename=p.name,
                            kind="image",
                            content=f"data:image/png;base64,{b64}",
                        )
                    )
                elif ext == ".svg" and p.stat().st_size <= 2 * 1024 * 1024:
                    charts.append(
                        GeneratedChart(
                            filename=p.name,
                            kind="svg",
                            content=p.read_text(encoding="utf-8", errors="replace"),
                        )
                    )

            return CodeExecutionResult(
                isolation="bwrap" if sandboxed else "none",
                executed=True,
                returncode=proc.returncode,
                stdout=proc.stdout.strip()[:max_output_chars],
                stderr=proc.stderr.strip()[:600],
                charts=charts,
            )
        except subprocess.TimeoutExpired:
            return CodeExecutionResult(
                executed=False,
                returncode=-1,
                blocked_reason=f"Timeout dopo {timeout_s:.0f}s.",
            )
