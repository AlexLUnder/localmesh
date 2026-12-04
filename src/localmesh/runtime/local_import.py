"""Zero-copy local GGUF discovery and hardlink importer (Ollama, LM Studio, HuggingFace)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from localmesh.registry.catalog import ModelRegistry, ModelSpec
from localmesh.runtime.downloader import default_models_dir


def _norm_key(text: str) -> str:
    """Normalize a model name/filename into alphanumeric tokens for fuzzy matching."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _is_valid_gguf(path: Path) -> bool:
    """Check that a file exists, is non-empty, and starts with the GGUF magic header."""
    try:
        if not path.is_file() or path.stat().st_size < 16:
            return False
        with path.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


LINKS_MANIFEST_NAME = "local_links.json"


def load_local_links(models_dir: Optional[Path] = None) -> dict[str, str]:
    """Load persisted zero-copy path pointers (filename -> external GGUF path)."""
    target_dir = models_dir or default_models_dir()
    mf = target_dir / LINKS_MANIFEST_NAME
    if not mf.exists():
        return {}
    try:
        raw = json.loads(mf.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_local_links(links: dict[str, str], models_dir: Optional[Path] = None) -> None:
    target_dir = models_dir or default_models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    mf = target_dir / LINKS_MANIFEST_NAME
    mf.write_text(json.dumps(links, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_model_file(models_dir: Path, filename: str) -> Path:
    """Resolve a model filename to either the direct file in models_dir or a zero-copy linked external GGUF."""
    direct = models_dir / filename
    if direct.exists() and direct.stat().st_size > 0:
        return direct
    links = load_local_links(models_dir)
    ext = links.get(filename)
    if ext:
        ext_path = Path(ext)
        if ext_path.exists() and ext_path.stat().st_size > 0:
            return ext_path
    return direct


def model_files_present(models_dir: Path, model: ModelSpec) -> bool:
    """True when every file the model needs is on disk: the GGUF (all parts if split) and its projector."""
    try:
        first = resolve_model_file(models_dir, model.filename)
        if not (first.exists() and first.stat().st_size > 0):
            return False
        for name in model.part_filenames()[1:]:
            part = first.parent / name
            if not (part.exists() and part.stat().st_size > 0):
                return False
        mmproj = model.local_mmproj_filename()
        if mmproj:
            proj = models_dir / mmproj
            return proj.exists() and proj.stat().st_size > 0
        return True
    except OSError:
        return False


def model_version_status(models_dir: Path, model: ModelSpec) -> Optional[str]:
    """'ok' / 'outdated' against the catalog's tested SHA-256, None when unknown (no recorded hash)."""
    if not model.sha256:
        return None
    from localmesh.runtime.gguf_meta import known_sha256

    first = resolve_model_file(models_dir, model.filename)
    if not first.exists():
        return None
    digest = known_sha256(first)
    if digest is None:
        return None
    return "ok" if digest == model.sha256.lower() else "outdated"


def _link_zero_copy(src: Path, dest: Path, models_dir: Path) -> str:
    """Create a zero-copy hardlink, symlink, or pointer manifest entry (works cross-drive & without admin)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
        return "hardlink"
    except OSError:
        pass
    try:
        os.symlink(src, dest)
        return "symlink"
    except OSError:
        links = load_local_links(models_dir)
        links[dest.name] = str(src.resolve())
        save_local_links(links, models_dir)
        return "pointer"


def _spec_match_tokens(spec: ModelSpec) -> tuple[str, list[str]]:
    """Return canonical stem and key tokens for matching a ModelSpec against Ollama/LM Studio files."""
    # e.g., "Qwen3.8-27B-UD-Q4_K_M.gguf" -> stem "qwen3827b"
    stem = spec.filename
    for suffix in (".gguf", "-ud-q4_k_m", "-q4_k_m", "-q4_k_s", "-q5_k_m", "-q8_0", "-it", "-instruct"):
        stem = re.sub(re.escape(suffix) + r"$", "", stem, flags=re.IGNORECASE)
    stem_norm = _norm_key(stem)

    # Also build from id without role suffix (-coder, -reasoner, -writer, -vision, -router, -summarizer)
    id_base = re.sub(r"-(coder|reasoner|writer|vision|router|summarizer)$", "", spec.id.lower())
    id_norm = _norm_key(id_base)

    keys = []
    for k in (stem_norm, id_norm):
        if k and k not in keys:
            keys.append(k)
    return stem_norm, keys


def _scan_ollama_models(ollama_root: Path) -> list[dict[str, Any]]:
    """Parse Ollama manifests and resolve their underlying GGUF blob files."""
    blobs_dir = ollama_root / "blobs"
    # Ollama >= 0.40.21 writes manifests to "manifests-v2" (same JSON); older ones to "manifests"
    manifest_dirs = [d for d in (ollama_root / "manifests-v2", ollama_root / "manifests") if d.exists()]
    if not manifest_dirs or not blobs_dir.exists():
        return []

    found: list[dict[str, Any]] = []
    seen_blobs: set[Path] = set()
    for manifests_dir, mf in ((d, f) for d in manifest_dirs for f in d.rglob("*")):
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        layers = data.get("layers", [])
        model_layer = next(
            (l for l in layers if "model" in str(l.get("mediaType", "")).lower()),
            None,
        )
        if not model_layer or not model_layer.get("digest"):
            continue

        digest = str(model_layer["digest"]).replace(":", "-")
        blob_path = blobs_dir / digest
        if blob_path in seen_blobs or not _is_valid_gguf(blob_path):
            continue
        seen_blobs.add(blob_path)

        # Relative path looks like registry.ollama.ai/library/qwen3.8/27b
        parts = mf.relative_to(manifests_dir).parts
        if len(parts) >= 2:
            model_name = parts[-2]
            tag = parts[-1]
            # Strip trailing quant tags like :27b-q4_K_M -> base tag
            tag_base = tag.split("-")[0]
            label = f"{model_name}:{tag}"
            norm = _norm_key(f"{model_name}{tag_base}")
        else:
            label = mf.name
            norm = _norm_key(mf.name)

        found.append(
            {
                "source": "ollama",
                "label": label,
                "norm": norm,
                # Ollama names blobs after their content hash: an exact, free version check
                "sha256": digest.split("-", 1)[-1].lower() if digest.startswith("sha256-") else None,
                "path": blob_path,
                "size_gb": round(blob_path.stat().st_size / (1024**3), 2),
            }
        )
    return found


def _scan_gguf_dirs(dirs: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    """Scan LM Studio / HuggingFace / custom directories for existing .gguf files."""
    found: list[dict[str, Any]] = []
    for source_name, root in dirs:
        if not root.exists():
            continue
        for p in root.rglob("*.gguf"):
            if "mmproj" in p.name.lower():
                continue
            if not _is_valid_gguf(p):
                continue
            found.append(
                {
                    "source": source_name,
                    "label": p.name,
                    "norm": _norm_key(p.stem),
                    "path": p,
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                }
            )
    return found


def discover_and_link_local_models(
    registry: ModelRegistry,
    *,
    models_dir: Optional[Path] = None,
    ollama_dir: Optional[Path] = None,
    extra_dirs: Optional[list[Path]] = None,
) -> dict[str, Any]:
    """Discover existing GGUF models in Ollama / LM Studio / HF cache and hardlink them zero-copy."""
    target_dir = models_dir or default_models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    home = Path.home()
    env_ollama = os.environ.get("OLLAMA_MODELS")
    resolved_ollama = ollama_dir or (Path(env_ollama) if env_ollama else home / ".ollama" / "models")
    scan_dirs: list[tuple[str, Path]] = [
        ("lmstudio", home / ".lmstudio" / "models"),
        ("lmstudio", home / ".cache" / "lm-studio" / "models"),
        ("huggingface", home / ".cache" / "huggingface" / "hub"),
    ]
    for d in extra_dirs or []:
        scan_dirs.append(("custom", Path(d)))

    candidates = _scan_ollama_models(resolved_ollama) + _scan_gguf_dirs(scan_dirs)

    # Deduplicate catalog specs by target filename (shared GGUFs only need one link)
    specs_by_filename: dict[str, list[ModelSpec]] = {}
    for spec in registry.models:
        specs_by_filename.setdefault(spec.filename, []).append(spec)

    linked: list[dict[str, Any]] = []
    already_present: list[str] = []

    for filename, specs in specs_by_filename.items():
        dest = target_dir / filename
        resolved = resolve_model_file(target_dir, filename)
        if resolved.exists() and resolved.stat().st_size > 0:
            already_present.append(filename)
            continue

        primary = specs[0]
        _, match_keys = _spec_match_tokens(primary)
        matched_cand: Optional[dict[str, Any]] = None
        pinned_sha = next((sp.sha256.lower() for sp in specs if sp.sha256), None)
        parts = primary.part_filenames()

        # 0. The exact tested upload (Ollama blob named after the catalog SHA-256)
        if pinned_sha:
            matched_cand = next((c for c in candidates if c.get("sha256") == pinned_sha), None)

        # 1. Exact filename match (for split GGUFs every part must sit next to the first one)
        if matched_cand is None:
            for cand in candidates:
                if cand["path"].name.lower() == filename.lower() and all(
                    (cand["path"].parent / name).exists() for name in parts[1:]
                ):
                    matched_cand = cand
                    break

        # 2. Normalized model name match (e.g. ollama qwen3.8:27b -> qwen3827b). Never for split models, and
        # never an Ollama blob whose hash proves it is a different upload than the pinned one (Ollama's own
        # library quant of Qwen3.8 27B reasons ~4x less than the Unsloth file in our tests).
        if matched_cand is None and len(parts) == 1:
            for cand in candidates:
                if pinned_sha and cand.get("sha256") and cand["sha256"] != pinned_sha:
                    continue
                cnorm = cand["norm"]
                if any(cnorm == k or cnorm.startswith(k) or k == cnorm for k in match_keys):
                    matched_cand = cand
                    break

        if matched_cand is not None:
            try:
                link_mode = _link_zero_copy(matched_cand["path"], dest, target_dir)
                for name in parts[1:]:
                    _link_zero_copy(matched_cand["path"].parent / name, target_dir / name, target_dir)
                if matched_cand.get("sha256") and link_mode in {"hardlink", "symlink"}:
                    from localmesh.runtime.gguf_meta import write_sha256_sidecar

                    write_sha256_sidecar(dest, matched_cand["sha256"])
                linked.append(
                    {
                        "filename": filename,
                        "model_ids": [s.id for s in specs],
                        "source": matched_cand["source"],
                        "source_label": matched_cand["label"],
                        "link_mode": link_mode,
                        "size_gb": matched_cand["size_gb"],
                    }
                )
            except OSError:
                continue

    return {
        "linked": linked,
        "linked_count": len(linked),
        "saved_gb": round(sum(x["size_gb"] for x in linked), 2),
        "already_present_count": len(already_present),
        "candidates_found": len(candidates),
    }
