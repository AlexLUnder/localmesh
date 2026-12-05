"""A working copy of a project for the agent, and the tools it acts through.

The agent never touches the user's folder directly. It works on a copy in ~/.localmesh/workspaces/<id>/repo;
when it finishes, LocalMesh shows the diff against the original and the owner applies it (copies the changed
files back) or throws it away.

Commands run in the bubblewrap sandbox (runtime/code_exec._bwrap_command): no network, read-only system,
$HOME hidden, only the copy writable. Heavy dependency folders (.venv, node_modules) are not copied: the
original ones are mounted read-only at the same place inside the copy, and PYTHONPATH puts the copy's own
code first, so tests import the edited code rather than an editable install of the original.
"""

from __future__ import annotations

import difflib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from localmesh.runtime.downloader import default_localmesh_dir

#: not copied (rebuilt or mounted read-only); never shown in listings
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
             "dist", "build", ".next", ".cache", ".tox", "target"}
#: dependency folders mounted read-only from the original project
DEP_DIRS = (".venv", "venv", "node_modules")
MAX_COPY_BYTES = 200 * 1024 * 1024
MAX_FILE_READ = 200_000
OUTPUT_LIMIT = 6000


class WorkspaceError(ValueError):
    pass


def default_workspaces_dir() -> Path:
    return default_localmesh_dir() / "workspaces"


def check_project_folder(folder: Path) -> Path:
    root = folder.expanduser().resolve()
    if not root.is_dir():
        raise WorkspaceError(f"Folder not found: {folder}")
    if root == Path(root.anchor) or root == Path.home().resolve():
        raise WorkspaceError("Pick a project folder, not the whole disk or home folder.")
    if default_localmesh_dir().resolve() in (root, *root.parents):
        raise WorkspaceError("LocalMesh's own data folder cannot be a project.")
    return root


def _ignore(_dir: str, names: list[str]) -> list[str]:
    return [n for n in names if n in SKIP_DIRS]


class Workspace:
    def __init__(self, source: Path, root: Path) -> None:
        self.source = source
        self.root = root
        self.repo = root / "repo"

    @classmethod
    def create(cls, source: Path, run_id: str, base: Optional[Path] = None) -> "Workspace":
        source = check_project_folder(source)
        total = 0
        for dirpath, dirnames, filenames in os.walk(source):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for f in filenames:
                try:
                    total += (Path(dirpath) / f).stat().st_size
                except OSError:
                    pass
            if total > MAX_COPY_BYTES:
                raise WorkspaceError("The project is larger than 200 MB without its dependency folders.")
        root = (base or default_workspaces_dir()) / run_id
        root.mkdir(parents=True, exist_ok=False)
        shutil.copytree(source, root / "repo", ignore=_ignore, symlinks=True)
        return cls(source, root)

    # -- paths ---------------------------------------------------------------------------------
    def resolve(self, rel: str) -> Path:
        """A path inside the copy; anything that escapes it is refused."""
        rel = (rel or ".").strip().lstrip("/") or "."
        p = (self.repo / rel).resolve()
        if p != self.repo.resolve() and self.repo.resolve() not in p.parents:
            raise WorkspaceError(f"'{rel}' is outside the project.")
        return p

    # -- tools ---------------------------------------------------------------------------------
    def list_files(self, path: str = ".", depth: int = 2) -> str:
        base = self.resolve(path)
        if not base.is_dir():
            raise WorkspaceError(f"'{path}' is not a folder.")
        lines: list[str] = []
        start = len(base.parts)
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            level = len(Path(dirpath).parts) - start
            if level >= depth:
                dirnames[:] = []
            rel = Path(dirpath).relative_to(self.repo)
            for f in sorted(filenames):
                lines.append(str(rel / f) if str(rel) != "." else f)
            if len(lines) > 400:
                lines.append("... (more files; list a subfolder)")
                break
        return "\n".join(lines) or "(empty)"

    def read_file(self, path: str, start_line: int = 1, end_line: Optional[int] = None) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise WorkspaceError(f"No file '{path}'.")
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        s = max(1, int(start_line or 1))
        e = min(len(lines), int(end_line)) if end_line else len(lines)
        chunk = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
        if len(chunk) > MAX_FILE_READ:
            chunk = chunk[:MAX_FILE_READ] + "\n... (cut: read a smaller line range)"
        return chunk or "(empty file)"

    def write_file(self, path: str, content: str) -> str:
        p = self.resolve(path)
        if any(part in SKIP_DIRS for part in p.relative_to(self.repo.resolve()).parts):
            raise WorkspaceError(f"'{path}' is inside a folder the agent may not write to.")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {path} ({len(content.splitlines())} lines)."

    def replace_in_file(self, path: str, old: str, new: str) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise WorkspaceError(f"No file '{path}'.")
        text = p.read_text(encoding="utf-8", errors="replace")
        count = text.count(old)
        if count != 1:
            raise WorkspaceError(f"The text to replace occurs {count} times in {path}; it must occur exactly once "
                                 "(include more surrounding lines).")
        p.write_text(text.replace(old, new, 1), encoding="utf-8")
        return f"Replaced 1 occurrence in {path}."

    def run(self, command: str, timeout_s: float = 120.0) -> str:
        """Run a shell command in the sandbox, in the copy. Returns exit code and (cut) output."""
        from localmesh.runtime.code_exec import _bwrap_command

        extra_ro = [str(self.source / d) for d in DEP_DIRS if (self.source / d).is_dir()]
        argv = ["bash", "-c", command]
        cmd = _bwrap_command(self.repo, argv, extra_ro=extra_ro, probe_argv=["bash", "-c", "true"])
        if cmd is None:
            raise WorkspaceError("Commands need the Linux sandbox (bubblewrap), which is not available here.")
        # the original dependency folders, read-only, where the project expects them
        binds: list[str] = []
        for d in DEP_DIRS:
            src = self.source / d
            if src.is_dir():
                binds += ["--ro-bind", str(src), str(self.repo / d)]
        i = cmd.index("--chdir")
        cmd = cmd[:i] + binds + cmd[i:]
        env_py = f"{self.repo}:{self.repo / 'src'}"
        cmd = cmd[: cmd.index("bash")] + ["--setenv", "PYTHONPATH", env_py, "--setenv", "PYTHONDONTWRITEBYTECODE", "1"] + cmd[cmd.index("bash"):]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return f"exit code: timeout after {timeout_s:.0f} s"
        out = (res.stdout + res.stderr).decode("utf-8", errors="replace")
        if len(out) > OUTPUT_LIMIT:
            out = out[: OUTPUT_LIMIT // 3] + "\n... (output cut) ...\n" + out[-2 * OUTPUT_LIMIT // 3:]
        return f"exit code: {res.returncode}\n{out}"

    # -- result --------------------------------------------------------------------------------
    def changed_files(self) -> list[tuple[str, str]]:
        """(relative path, 'modified' | 'added') for text files that differ from the original."""
        out: list[tuple[str, str]] = []
        for dirpath, dirnames, filenames in os.walk(self.repo):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for f in sorted(filenames):
                p = Path(dirpath) / f
                if p.is_symlink():
                    continue
                rel = p.relative_to(self.repo).as_posix()
                orig = self.source / rel
                if not orig.exists():
                    out.append((rel, "added"))
                elif orig.is_file() and orig.read_bytes() != p.read_bytes():
                    out.append((rel, "modified"))
        return out

    def diff(self, max_chars: int = 200_000) -> str:
        parts: list[str] = []
        for rel, kind in self.changed_files():
            new = (self.repo / rel).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            old = [] if kind == "added" else (self.source / rel).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            parts.append("".join(difflib.unified_diff(old, new, f"a/{rel}" if old else "/dev/null", f"b/{rel}")))
        text = "".join(parts)
        return text if len(text) <= max_chars else text[:max_chars] + "\n... (diff cut)"

    def apply(self) -> list[str]:
        """Copy the changed and added files back into the original project."""
        applied = []
        for rel, _kind in self.changed_files():
            dst = self.source / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.repo / rel, dst)
            applied.append(rel)
        return applied

    def discard(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
