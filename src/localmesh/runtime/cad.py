"""Printable 3D parts: OpenSCAD code written by the model, rendered and checked here.

The engine is OpenSCAD's WebAssembly build for Node (one 15 MB JavaScript file, the same on Linux and Windows,
no OpenGL needed), pinned to a dated snapshot and checked against its SHA-256. It renders with the Manifold
backend in a fraction of a second and exports STL and 3MF.

OpenSCAD has no network access and no shell, but `import()`, `include`, `use` and `surface()` read files from
the disk. Model-written code is refused if it uses any of them, and it runs in an empty temporary folder with
a time limit.

`mesh_report` reads the STL itself (no extra dependency): size, volume, whether every edge is shared by exactly
two triangles (a closed, printable solid) and whether the part fits the print bed.
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx

from localmesh.runtime.downloader import default_bin_dir

OPENSCAD_VERSION = "2026.11.16"
OPENSCAD_URL = f"https://files.openscad.org/snapshots/OpenSCAD-{OPENSCAD_VERSION}-WebAssembly-node.zip"
OPENSCAD_SHA256 = "1b42591b1b989f34dc7f06d8023266f940a0c3865e1ff4320e9bc096963db7be"
#: a common bed (Prusa MK4 / Bambu A1 class), mm; parts larger than this are reported, not refused
DEFAULT_BED_MM = (220.0, 220.0, 250.0)
MAX_SOURCE_CHARS = 60_000

_FORBIDDEN = re.compile(r"\b(import|surface)\s*\(|\b(include|use)\s*<", re.IGNORECASE)


class CadError(RuntimeError):
    pass


def openscad_dir(bin_dir: Optional[Path] = None) -> Path:
    return (bin_dir or default_bin_dir()) / f"openscad-{OPENSCAD_VERSION}"


def find_node() -> Optional[str]:
    """Node.js: LOCALMESH_NODE, the PATH, or the newest nvm install (a systemd service does not load nvm)."""
    import os

    explicit = os.environ.get("LOCALMESH_NODE")
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("node")
    if found:
        return found
    nvm = sorted((Path.home() / ".nvm" / "versions" / "node").glob("v*/bin/node"),
                 key=lambda p: tuple(int(x) for x in re.findall(r"\d+", p.parent.parent.name)[:3]))
    return str(nvm[-1]) if nvm else None


def find_openscad(bin_dir: Optional[Path] = None) -> Optional[tuple[str, Path]]:
    """(node executable, openscad.js) when both are present."""
    node = find_node()
    js = openscad_dir(bin_dir) / "openscad.js"
    if node and js.is_file():
        return node, js
    return None


def cad_status(bin_dir: Optional[Path] = None) -> dict:
    node = find_node()
    js = openscad_dir(bin_dir) / "openscad.js"
    return {"available": bool(node and js.is_file()), "node": bool(node), "engine": js.is_file(),
            "version": OPENSCAD_VERSION, "hint": None if node else "Install Node.js (nodejs.org) to render parts."}


def install_openscad(bin_dir: Optional[Path] = None) -> Path:
    """Download the pinned OpenSCAD WebAssembly build, check its SHA-256 and unpack it."""
    target = openscad_dir(bin_dir)
    if (target / "openscad.js").is_file():
        return target / "openscad.js"
    resp = httpx.get(OPENSCAD_URL, timeout=300.0, follow_redirects=True)
    resp.raise_for_status()
    import hashlib

    digest = hashlib.sha256(resp.content).hexdigest()
    if digest != OPENSCAD_SHA256:
        raise CadError(f"OpenSCAD download has SHA-256 {digest}, expected {OPENSCAD_SHA256}: not installed.")
    tmp = target.with_name(target.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if info.is_dir() or not name or name.startswith("."):
                continue
            (tmp / name).write_bytes(zf.read(info))
    if not (tmp / "openscad.js").is_file():
        raise CadError("The OpenSCAD archive did not contain openscad.js.")
    shutil.rmtree(target, ignore_errors=True)
    tmp.replace(target)
    return target / "openscad.js"


def check_source(code: str) -> None:
    """Refuse code that reads files (import, include, use, surface) or is unreasonably large."""
    if not code.strip():
        raise CadError("The OpenSCAD code is empty.")
    if len(code) > MAX_SOURCE_CHARS:
        raise CadError(f"The OpenSCAD code is longer than {MAX_SOURCE_CHARS} characters.")
    stripped = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    stripped = re.sub(r"//[^\n]*", "", stripped)
    stripped = re.sub(r'"(?:\\.|[^"\\])*"', '""', stripped)
    m = _FORBIDDEN.search(stripped)
    if m:
        raise CadError(f"'{m.group(0).strip()}' reads files from the disk and is not allowed: build the shape from "
                       "primitives (cube, sphere, cylinder, polyhedron, linear_extrude of polygon/text, ...).")


@dataclass
class RenderResult:
    ok: bool
    files: dict[str, bytes] = field(default_factory=dict)
    log: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    report: Optional[dict] = None


def _parse_log(log: str) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    for line in log.splitlines():
        s = line.strip()
        if s.startswith("ERROR:") or "Parser error" in s:
            errors.append(s[:300])
        elif s.startswith("WARNING:") and ("Ignoring unknown" in s or "undefined operation" in s):
            errors.append(s[:300])  # a misspelt module or variable: the shape is not what was meant
        elif s.startswith("WARNING:"):
            warnings.append(s[:300])
    return errors, warnings


#: Windows: the OpenSCAD WASM build's raw filesystem (NODERAWFS) expects POSIX paths and crashed at start-up
#: ("UnhandledPromiseRejection", even for --version). Presenting the working directory without its drive letter
#: ("C:\\a\\b" -> "/a/b") works: Node resolves such paths on the current drive.
_WINDOWS_SHIM = """const real = process.cwd();
const posix = real.replace(/^[A-Za-z]:/, "").replace(/\\\\/g, "/") || "/";
process.cwd = () => posix;
const js = process.argv[2];
process.argv.splice(1, 1);
require(js);
"""


def _engine_argv(node: str, js: Path, work: Path) -> list[str]:
    if os.name != "nt":
        return [node, str(js)]
    shim = work / "_win_shim.js"
    shim.write_text(_WINDOWS_SHIM, encoding="utf-8")
    return [node, str(shim), str(js)]


def render(code: str, *, formats: tuple[str, ...] = ("stl", "3mf"), timeout_s: float = 90.0,
           bin_dir: Optional[Path] = None, bed_mm: tuple[float, float, float] = DEFAULT_BED_MM) -> RenderResult:
    """Render OpenSCAD code to the given formats (the first must be stl) and check the mesh."""
    check_source(code)
    found = find_openscad(bin_dir)
    if found is None:
        raise CadError("OpenSCAD is not installed on this node (System → Tools, or POST /api/cad/install).")
    node, js = found
    work = Path(tempfile.mkdtemp(prefix="localmesh_cad_"))
    try:
        (work / "part.scad").write_text(code, encoding="utf-8")
        files: dict[str, bytes] = {}
        log = ""
        for fmt in formats:
            out = f"part.{fmt}"
            try:
                res = subprocess.run([*_engine_argv(node, js, work), "--backend=manifold", "-o", out, "part.scad"], cwd=work,
                                     capture_output=True, text=True, timeout=timeout_s, check=False)
            except subprocess.TimeoutExpired:
                return RenderResult(False, log=log, errors=[f"Rendering took longer than {timeout_s:.0f} s: lower $fn "
                                                              "or simplify the shape (fewer minkowski/hull calls)."])
            log += (res.stdout or "") + (res.stderr or "")
            path = work / out
            if res.returncode != 0 or not path.is_file() or path.stat().st_size == 0:
                break
            files[fmt] = path.read_bytes()
        errors, warnings = _parse_log(log)
        if "stl" not in files:
            if not errors:
                if "top level object is empty" in log.lower():
                    errors.append("The design produced no 3D object (empty top level).")
                elif "2d object" in log.lower():
                    errors.append("The design is 2D: extrude it (linear_extrude) to make a solid.")
                else:
                    errors.append("OpenSCAD produced no STL.")
            return RenderResult(False, log=log[-4000:], errors=errors, warnings=warnings)
        report = mesh_report(files["stl"], bed_mm=bed_mm)
        if not report["watertight"]:
            errors.append(f"The mesh has holes: {report['open_edges']} edges belong to a single triangle, so slicers "
                          "may fail. Avoid zero-thickness walls and faces that only touch.")
        if abs(report["min_z"]) > 0.01:
            errors.append(f"The lowest point is at z = {report['min_z']} mm, so the part does not rest on the bed: "
                          f"translate it by {-report['min_z']} mm in Z so its base is at z = 0.")
        if report["shared_edges"] and report["watertight"]:
            warnings.append(f"{report['shared_edges']} edges are shared by bodies that touch only along an edge: "
                            "printable, but merging them with a small overlap is sturdier.")
        return RenderResult(not errors, files=files, log=log[-4000:], errors=errors, warnings=warnings, report=report)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------------------------
# STL analysis
# --------------------------------------------------------------------------------------------


def read_stl(data: bytes) -> list[tuple[tuple[float, float, float], ...]]:
    """Triangles of a binary or ASCII STL."""
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + n * 50 == len(data):
            tris = []
            for i in range(n):
                v = struct.unpack_from("<12f", data, 84 + i * 50)
                tris.append(((v[3], v[4], v[5]), (v[6], v[7], v[8]), (v[9], v[10], v[11])))
            return tris
    text = data.decode("ascii", errors="replace")
    verts = [tuple(float(x) for x in m.groups()) for m in
             re.finditer(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)]
    return [tuple(verts[i:i + 3]) for i in range(0, len(verts) - 2, 3)]  # type: ignore[misc]


def mesh_report(data: bytes, *, bed_mm: tuple[float, float, float] = DEFAULT_BED_MM) -> dict:
    tris = read_stl(data)
    if not tris:
        return {"triangles": 0, "watertight": False, "open_edges": 0, "size_mm": [0, 0, 0], "volume_cm3": 0.0,
                "area_cm2": 0.0, "fits_bed": True, "min_z": 0.0}
    xs = [p[0] for t in tris for p in t]
    ys = [p[1] for t in tris for p in t]
    zs = [p[2] for t in tris for p in t]
    size = [round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2), round(max(zs) - min(zs), 2)]
    volume = 0.0
    area = 0.0
    edges: dict[tuple, int] = {}

    def key(p):
        return (round(p[0], 4), round(p[1], 4), round(p[2], 4))

    for a, b, c in tris:
        volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                   + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        area += 0.5 * math.sqrt((uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2)
        ka, kb, kc = key(a), key(b), key(c)
        for e in ((ka, kb), (kb, kc), (kc, ka)):
            k = e if e[0] <= e[1] else (e[1], e[0])
            edges[k] = edges.get(k, 0) + 1
    # an edge used by an odd number of triangles is a hole; 4, 6, ... means bodies touching along an edge
    # (valid for slicers, and what Manifold can output for parts that meet at an edge)
    open_edges = sum(1 for n in edges.values() if n % 2)
    shared_edges = sum(1 for n in edges.values() if n > 2 and n % 2 == 0)
    dims = sorted(size[:2])
    bed = sorted(bed_mm[:2])
    return {
        "triangles": len(tris),
        "watertight": open_edges == 0,
        "open_edges": open_edges,
        "shared_edges": shared_edges,
        "size_mm": size,
        "volume_cm3": round(abs(volume) / 1000.0, 2),
        "area_cm2": round(area / 100.0, 2),
        "min_z": round(min(zs), 2),
        "fits_bed": dims[0] <= bed[0] and dims[1] <= bed[1] and size[2] <= bed_mm[2],
        # PLA at 1.24 g/cm3, solid: an upper bound (slicers use infill)
        "solid_pla_g": round(abs(volume) / 1000.0 * 1.24, 1),
    }


# --------------------------------------------------------------------------------------------
# Prompts for the model
# --------------------------------------------------------------------------------------------

SYSTEM_PROMPT = """You design 3D-printable parts in OpenSCAD.
Rules:
- Units are millimetres. The part rests on the print bed: its flat base at z = 0, nothing below it.
- Printable on an FDM printer without supports when possible: walls at least 1.6 mm, overhangs no steeper
  than 45 degrees, holes for screws sized with clearance (M3 = 3.4 mm, M4 = 4.5 mm), fillets/chamfers on the
  bottom edges only as chamfers.
- One solid, closed body (or several separate bodies side by side on the bed). Use $fn = 64 for round parts.
- Use only primitives and operations (cube, sphere, cylinder, polyhedron, polygon, circle, square, text,
  linear_extrude, rotate_extrude, union, difference, intersection, hull, minkowski, offset, translate, rotate,
  scale, mirror, modules, loops). Never import(), include, use or surface(): no files exist.
- Put the main dimensions as named variables at the top so the user can change them.
Answer with one ```openscad code block containing the complete file, then one short sentence describing the
part and its overall size."""


def extract_code(text: str) -> Optional[str]:
    m = re.findall(r"```(?:openscad|scad)?\s*\n(.*?)```", text or "", flags=re.S)
    if m:
        return max(m, key=len).strip()
    return None


def fix_prompt(result: RenderResult) -> str:
    problems = "\n".join(f"- {e}" for e in result.errors[:8]) or "- (no details)"
    tail = "\n".join(result.log.strip().splitlines()[-15:])
    return (f"The file did not produce a printable part:\n{problems}\n\nOpenSCAD output (end):\n{tail}\n\n"
            "Fix it and answer with the complete corrected file in one ```openscad block.")


def check_prompt(request: str, report: dict) -> str:
    x, y, z = report["size_mm"]
    return (f"It renders. Measured: {x} x {y} x {z} mm (X x Y x Z), volume {report['volume_cm3']} cm3, "
            f"lowest point z = {report['min_z']} mm, {'fits' if report['fits_bed'] else 'does NOT fit'} a "
            f"220 x 220 x 250 mm bed.\nCompare with the request: \"{request}\". If the size, proportions, base at "
            "z = 0 and printability are right, answer exactly OK. Otherwise answer with the complete corrected "
            "file in one ```openscad block.")


# --------------------------------------------------------------------------------------------
# A design job: write -> render -> fix -> check dimensions
# --------------------------------------------------------------------------------------------


class CadJob:
    """One part request. Duck-types the agent run (`cancel_event`, `_event`) so the agent's chat functions
    (local model or a mesh peer's) can serve it."""

    def __init__(self, job_id: str, request: str, out_dir: Path, *, max_rounds: int = 5, check_size: bool = True,
                 bin_dir: Optional[Path] = None, code: Optional[str] = None) -> None:
        import threading
        import time

        self.id = job_id
        self.request = request
        self.out_dir = out_dir
        self.max_rounds = max_rounds
        self.check_size = check_size
        self.bin_dir = bin_dir
        self.initial_code = code
        self.status = "pending"  # pending | running | done | failed | cancelled
        self.events: list[dict] = []
        self.code = ""
        self.summary = ""
        self.error = ""
        self.report: Optional[dict] = None
        self.files: list[str] = []
        self.started = time.time()
        self.finished = 0.0
        self.cancel_event = threading.Event()

    def _event(self, kind: str, **data) -> None:
        import time

        self.events.append({"t": round(time.time() - self.started, 1), "kind": kind, **data})

    def _save(self, result: RenderResult, code: str) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "part.scad").write_text(code, encoding="utf-8")
        names = ["part.scad"]
        for fmt, data in result.files.items():
            (self.out_dir / f"part.{fmt}").write_bytes(data)
            names.append(f"part.{fmt}")
        self.files = names
        self.code = code
        self.report = result.report

    def run(self, chat) -> None:
        import time

        self.status = "running"
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": self.request}]
        last_good: Optional[tuple[RenderResult, str]] = None
        try:
            if self.initial_code is not None and not self.request.strip():  # render the user's own code as is
                try:
                    result = render(self.initial_code, bin_dir=self.bin_dir)
                except CadError as exc:
                    result = RenderResult(False, errors=[str(exc)])
                if result.files.get("stl"):
                    self._save(result, self.initial_code)
                self._event("render" if result.ok else "problem", round=1, report=result.report, errors=result.errors[:5])
                self.status = "done" if result.ok else "failed"
                self.error = "; ".join(result.errors[:3])
                return
            code = self.initial_code
            checked = False
            for round_no in range(1, self.max_rounds + 1):
                if self.cancel_event.is_set():
                    self.status = "cancelled"
                    return
                text = ""
                if code is None:
                    self._event("think", round=round_no, text="Writing the OpenSCAD file" if round_no == 1 else "Fixing it")
                    resp = chat(messages, [])
                    text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                    if checked and text.strip().upper().startswith("OK"):
                        break  # the model confirmed the measured size
                    code = extract_code(text)
                    if code is None:
                        messages += [{"role": "assistant", "content": text},
                                     {"role": "user", "content": "Answer with the complete file in one ```openscad block."}]
                        self._event("problem", round=round_no, errors=["no code block in the answer"])
                        continue
                    messages.append({"role": "assistant", "content": text})
                    tail = text.split("```")[-1].strip()
                    if tail and not self.summary:  # the first description is about the part, later ones about fixes
                        self.summary = tail[:500]
                try:
                    result = render(code, bin_dir=self.bin_dir)
                except CadError as exc:
                    result = RenderResult(False, errors=[str(exc)])
                if result.ok:
                    last_good = (result, code)
                    self._save(result, code)
                    self._event("render", round=round_no, report=result.report, warnings=result.warnings[:5])
                    if not self.check_size or checked:
                        break
                    checked = True
                    messages.append({"role": "user", "content": check_prompt(self.request, result.report)})
                else:
                    self._event("problem", round=round_no, errors=result.errors[:5])
                    messages.append({"role": "user", "content": fix_prompt(result)})
                code = None
            if last_good is None:
                self.status = "failed"
                self.error = "No printable part after {} rounds.".format(self.max_rounds)
                return
            self.status = "done"
        except Exception as exc:  # model unreachable, cancelled while waiting, ...
            self.status = "cancelled" if self.cancel_event.is_set() else "failed"
            self.error = str(exc)[:500]
            if last_good is not None and self.status == "failed":
                self.status = "done"  # keep the last good part; note the error
        finally:
            self.finished = time.time()

    def snapshot(self, *, with_code: bool = False) -> dict:
        import time

        out = {"id": self.id, "request": self.request, "status": self.status, "summary": self.summary,
               "error": self.error, "report": self.report, "files": self.files, "events": self.events,
               "elapsed_s": round((self.finished or time.time()) - self.started, 1)}
        if with_code:
            out["code"] = self.code
        return out
