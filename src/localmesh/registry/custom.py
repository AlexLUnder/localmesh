"""Models the user adds from Hugging Face, kept in ~/.localmesh/custom_models.yaml next to the bundled catalog.

The bundled catalog lists tested models. Anything else is added here from a repository name or a file
link: LocalMesh lists the repository's GGUF files, estimates memory from the file size, and creates one
catalog entry per chosen role. Custom entries are opt-in (never suggested for download, used once
downloaded) and take part in model selection and in the model benchmark like any other.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlparse

import httpx
import yaml

from localmesh.registry.catalog import ModelRegistry, ModelSpec, SpecialistRole
from localmesh.runtime.downloader import default_localmesh_dir

CUSTOM_FAMILY = "custom"
CUSTOM_ROLES = ("coder", "reasoner", "writer")
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
# every path segment starts with a letter or digit: no "..", no hidden or absolute paths
_PATH_RE = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*/){0,3}[A-Za-z0-9][A-Za-z0-9._-]*\.gguf$")
_PART_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(r"((?:UD-)?(?:I?Q\d[A-Za-z0-9_]*|BF16|F16|F32))(?=[.-]|$)", re.IGNORECASE)
_PARAMS_RE = re.compile(r"(?<![A-Za-z0-9.])(\d{1,3}(?:\.\d+)?)\s?B(?![A-Za-z0-9])", re.IGNORECASE)
_HF_API = "https://huggingface.co/api/models"


def custom_models_path() -> Path:
    return default_localmesh_dir() / "custom_models.yaml"


def parse_hf_source(text: str) -> tuple[str, Optional[str]]:
    """'owner/repo', a repository URL or a file URL on huggingface.co -> (repo, path of the .gguf or None)."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Enter a Hugging Face repository (owner/name) or a link to a .gguf file.")
    path: Optional[str] = None
    if "://" in raw:
        parsed = urlparse(raw)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in {"huggingface.co", "www.huggingface.co", "hf.co"}:
            raise ValueError("Only https://huggingface.co links are supported.")
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError("The link does not name a repository.")
        repo = f"{parts[0]}/{parts[1]}"
        if len(parts) > 4 and parts[2] in {"blob", "resolve"}:
            path = "/".join(parts[4:])
    else:
        repo = raw.strip("/")
    if not _REPO_RE.match(repo):
        raise ValueError(f"'{repo}' is not a Hugging Face repository name (owner/name).")
    if path is not None and not _PATH_RE.match(path):
        raise ValueError("The link must point to a .gguf file.")
    return repo, path


def _first_part(path: str) -> str:
    return _PART_RE.sub(lambda m: f"-00001-of-{m.group(2)}.gguf", path)


def list_repo_ggufs(repo: str, *, timeout_s: float = 20.0) -> list[dict]:
    """GGUF models in a repository: [{"path", "size_bytes", "parts"}], split files grouped under their first part.
    Vision projectors (mmproj) are left out: custom models are text models."""
    if not _REPO_RE.match(repo):
        raise ValueError(f"'{repo}' is not a Hugging Face repository name.")
    resp = httpx.get(f"{_HF_API}/{quote(repo, safe='/')}/tree/main", params={"recursive": "true"},
                     timeout=timeout_s, follow_redirects=True)
    if resp.status_code in {401, 403}:
        raise ValueError(f"The repository '{repo}' is private or gated: LocalMesh downloads public files only.")
    if resp.status_code == 404:
        raise ValueError(f"No repository '{repo}' on Hugging Face.")
    resp.raise_for_status()
    groups: dict[str, dict] = {}
    for entry in resp.json():
        path = str(entry.get("path") or "")
        if entry.get("type") != "file" or not _PATH_RE.match(path) or "mmproj" in path.lower():
            continue
        size = int((entry.get("lfs") or {}).get("size") or entry.get("size") or 0)
        key = _first_part(path)
        g = groups.setdefault(key, {"path": key, "size_bytes": 0, "parts": 0})
        g["size_bytes"] += size
        g["parts"] += 1
    return sorted(groups.values(), key=lambda g: g["size_bytes"])


def _slug(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9.]+", "-", text.lower())).strip("-")


def guess_params_b(filename: str, size_bytes: int) -> float:
    """Parameter count in billions: from the name ("...-9B-..."), else from the file size (Q4 is ~0.6 GB per B)."""
    for m in _PARAMS_RE.finditer(filename):
        value = float(m.group(1))
        if 0.05 <= value <= 400:
            return value
    return max(0.1, round(size_bytes / (1024**3) / 0.62, 1))


def build_custom_specs(repo: str, path: str, size_bytes: int, roles: list[str], registry: ModelRegistry) -> list[ModelSpec]:
    """One opt-in catalog entry per role for a GGUF file of a repository."""
    if not _REPO_RE.match(repo) or not _PATH_RE.match(path):
        raise ValueError("Not a valid Hugging Face GGUF file.")
    wanted = [r for r in dict.fromkeys(r.strip().lower() for r in roles) if r]
    if not wanted or any(r not in CUSTOM_ROLES for r in wanted):
        raise ValueError(f"Choose one or more roles among: {', '.join(CUSTOM_ROLES)}.")
    if size_bytes <= 0:
        raise ValueError("The file size is unknown.")
    subdir, _, filename = path.rpartition("/")
    stem = _PART_RE.sub("", filename)
    stem = stem[:-5] if stem.lower().endswith(".gguf") else stem
    size_gb = size_bytes / (1024**3)
    est_vram = round(size_gb * 1.05 + 1.5, 1)
    quant = _QUANT_RE.search(stem)
    specs: list[ModelSpec] = []
    for role_name in wanted:
        role = SpecialistRole(role_name)
        donors = [m for m in registry.by_role(role) if m.family != CUSTOM_FAMILY]
        donor = max(donors, key=lambda m: m.params_b) if donors else None
        specs.append(
            ModelSpec(
                id=f"custom-{_slug(repo.split('/')[0])}-{_slug(stem)}-{role_name}"[:120],
                name=f"{stem} (custom)",
                role=role,
                family=CUSTOM_FAMILY,
                hf_repo=repo,
                hf_subdir=subdir,
                filename=filename,
                quantization=(quant.group(1).upper() if quant else "GGUF"),
                params_b=guess_params_b(stem, size_bytes),
                est_ram_gb=round(size_gb * 1.1 + 2.0, 1),
                est_vram_gb=est_vram,
                min_tier=0 if est_vram <= 4 else 1 if est_vram <= 9 else 2 if est_vram <= 22 else 3,
                ctx_size=8192,
                system_prompt=donor.system_prompt if donor else "",
                opt_in=True,
            )
        )
    return specs


def load_custom_specs(path: Optional[Path] = None) -> list[ModelSpec]:
    """Entries of the custom file; unreadable files and invalid entries are skipped, never fatal."""
    path = path or custom_models_path()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []
    out: list[ModelSpec] = []
    for item in raw.get("models") or []:
        try:
            spec = ModelSpec.model_validate(item)
        except ValueError:
            continue
        rel = f"{spec.hf_subdir.strip('/')}/{spec.filename}" if spec.hf_subdir else spec.filename
        if spec.family == CUSTOM_FAMILY and _REPO_RE.match(spec.hf_repo) and _PATH_RE.match(rel) and not spec.extra_args:
            out.append(spec)  # a hand-edited file gets the same checks as the API: HF repo, plain .gguf path, no flags
    return out


def save_custom_specs(specs: list[ModelSpec], path: Optional[Path] = None) -> None:
    path = path or custom_models_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": "1.0", "models": [s.model_dump(mode="json", exclude_defaults=True) | {"opt_in": True} for s in specs]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    tmp.replace(path)


def merge_custom_into(registry: ModelRegistry, path: Optional[Path] = None) -> int:
    """Add the saved custom models to a registry (ids already in the catalog are left alone)."""
    added = 0
    for spec in load_custom_specs(path):
        if registry.add_model(spec):
            added += 1
    return added
