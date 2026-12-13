"""A working copy of a project for the agent, and the tools it acts through.

The agent never touches the user's folder directly. It works on a copy in ~/.localmesh/workspaces/<id>/repo;
when it finishes, LocalMesh shows the diff against the original and the owner applies it (copies the changed
files back) or throws it away. The diff and Apply are both measured against a snapshot of the original taken
when the copy was made, so Apply writes exactly what the reviewed diff shows: files the agent did not touch are
never written, and a file the user changed meanwhile stops the apply as a conflict instead of being overwritten.

Commands run in the bubblewrap sandbox (runtime/code_exec._bwrap_command): no network, read-only system,
$HOME hidden, only the copy writable. Heavy dependency folders (.venv, node_modules) are not copied: the
original ones are mounted read-only at the same place inside the copy, and PYTHONPATH puts the copy's own
code first, so tests import the edited code rather than an editable install of the original.
"""

from __future__ import annotations

import difflib
import hashlib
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


class ApplyConflict(WorkspaceError):
    """Files the agent changed were also changed in the original folder after the copy was made."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        super().__init__("These files changed in your folder after the agent's copy was made: " + ", ".join(paths)
                         + ". Nothing was applied.")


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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _files(root: Path) -> list[Path]:
    """Regular files under root, outside SKIP_DIRS (symlinks are copied as links and never applied)."""
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for f in sorted(filenames):
            p = Path(dirpath) / f
            if not p.is_symlink() and p.is_file():
                out.append(p)
    return out


def _snapshot(root: Path) -> dict[str, str]:
    """relative path -> sha256 of every file the copy starts from."""
    return {p.relative_to(root).as_posix(): _sha256(p) for p in _files(root)}


def _write_back(src: Path, dst: Path) -> None:
    """Replace dst with src in one step (temp file + rename), so a failure never leaves half a file."""
    tmp = dst.with_name(f".{dst.name}.localmesh-apply")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


class Workspace:
    def __init__(self, source: Path, root: Path, snapshot: Optional[dict[str, str]] = None) -> None:
        self.source = source
        self.root = root
        self.repo = root / "repo"
        # the copy as it was made (hashed from the copy, so it matches what the agent started from)
        self.snapshot = snapshot if snapshot is not None else _snapshot(self.repo)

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
        return cls(source, root, _snapshot(root / "repo"))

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
        """(relative path, 'modified' | 'added' | 'deleted') for files the agent changed since the copy was made.

        Measured against the snapshot, not the original as it is now: edits the user makes in the original
        meanwhile are not the agent's and never show up here (nor get applied)."""
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for p in _files(self.repo):
            rel = p.relative_to(self.repo).as_posix()
            seen.add(rel)
            if rel not in self.snapshot:
                out.append((rel, "added"))
            elif _sha256(p) != self.snapshot[rel]:
                out.append((rel, "modified"))
        out += [(rel, "deleted") for rel in sorted(self.snapshot) if rel not in seen]
        return sorted(out)

    def _conflict(self, rel: str, kind: str) -> bool:
        """True if the original's current state of rel would be lost by applying the agent's change."""
        orig = self.source / rel
        if orig.is_symlink() or (orig.exists() and not orig.is_file()):
            return True
        current = _sha256(orig) if orig.exists() else None
        if kind == "added":
            # someone created the same file meanwhile: fine only if it is already what the agent wrote
            return current is not None and current != _sha256(self.repo / rel)
        if kind == "deleted":
            return current is not None and current != self.snapshot[rel]
        if current is not None and current == _sha256(self.repo / rel):
            return False  # the user already made the very same change
        return current != self.snapshot[rel]

    def conflicts(self) -> list[str]:
        return [rel for rel, kind in self.changed_files() if self._conflict(rel, kind)]

    def diff(self, max_chars: int = 200_000) -> str:
        parts: list[str] = []
        for rel, kind in self.changed_files():
            new = [] if kind == "deleted" else (self.repo / rel).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            orig = self.source / rel
            old = (orig.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                   if kind != "added" and orig.is_file() else [])
            if self._conflict(rel, kind):
                parts.append(f"# {rel} changed in your folder after the agent's copy was made: Apply will refuse it.\n")
            parts.append("".join(difflib.unified_diff(old, new, f"a/{rel}" if old else "/dev/null",
                                                      f"b/{rel}" if new else "/dev/null")))
        text = "".join(parts)
        return text if len(text) <= max_chars else text[:max_chars] + "\n... (diff cut)"

    def apply(self) -> list[str]:
        """Write the agent's changes (the reviewed diff, nothing else) into the original project.

        Refuses with ApplyConflict, writing nothing, if any of those files changed in the original since the
        copy. If a write fails, the files already written are put back as they were and the error is raised."""
        changes = self.changed_files()
        bad = [rel for rel, kind in changes if self._conflict(rel, kind)]
        if bad:
            raise ApplyConflict(bad)
        backups: list[tuple[Path, Optional[bytes]]] = []  # (original path, its bytes before, None if absent)
        made_dirs: list[Path] = []
        applied: list[str] = []
        rel = ""
        try:
            for rel, kind in changes:
                dst = self.source / rel
                # re-check right before writing: the user may have saved the file since the check above
                if self._conflict(rel, kind):
                    raise ApplyConflict([rel])
                before = dst.read_bytes() if dst.exists() else None
                backups.append((dst, before))
                if kind == "deleted":
                    if before is not None:
                        dst.unlink()
                else:
                    missing = [d for d in (dst.parent, *dst.parent.parents) if not d.exists()]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    made_dirs += missing
                    _write_back(self.repo / rel, dst)
                applied.append(rel)
        except Exception as exc:
            restore_errors = self._restore(backups, made_dirs)
            if isinstance(exc, ApplyConflict) and not restore_errors:
                raise
            note = ("the files already written were restored." if not restore_errors
                    else "could not restore: " + ", ".join(restore_errors))
            raise WorkspaceError(f"Applying stopped at {rel} ({exc}); {note}") from exc
        return applied

    @staticmethod
    def _restore(backups: list[tuple[Path, Optional[bytes]]], made_dirs: list[Path]) -> list[str]:
        failed: list[str] = []
        for dst, before in reversed(backups):
            try:
                if before is None:
                    dst.unlink(missing_ok=True)
                else:
                    dst.write_bytes(before)
            except OSError:
                failed.append(str(dst))
        for d in sorted(made_dirs, key=lambda p: len(p.parts), reverse=True):
            try:
                d.rmdir()
            except OSError:
                pass
        return failed

    def discard(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
