"""Declarative model registry for future-proof open-weight specialist selection."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import yaml
from pydantic import BaseModel, Field, field_validator

from localmesh.hardware.profiler import HardwareProfile


class SpecialistRole(str, Enum):
    """Supported specialist roles in a LocalMesh pipeline."""

    ROUTER = "router"
    CODER = "coder"
    REASONER = "reasoner"
    WRITER = "writer"
    SUMMARIZER = "summarizer"
    VISION = "vision"
    #: text embeddings (/v1/embeddings, knowledge-base search by meaning); never part of a chat pipeline
    EMBEDDER = "embedder"


class ModelSpec(BaseModel):
    """Specification of a single open-weight GGUF model."""

    id: str
    name: str
    role: SpecialistRole
    family: str = ""
    hf_repo: str
    filename: str
    mmproj_filename: Optional[str] = None
    mlx_repo: Optional[str] = None
    quantization: str = "Q4_K_M"
    params_b: float = Field(gt=0.0)
    est_ram_gb: float = Field(gt=0.0)
    est_vram_gb: float = Field(gt=0.0)
    min_tier: int = Field(ge=0, le=3)
    ctx_size: int = Field(default=4096, ge=512)
    gpu_layers: int = -1
    kv_quant: str = "q8_0"
    system_prompt: str = ""
    local_path: Optional[str] = None
    #: folder inside the Hugging Face repo holding the file(s), e.g. "UD-IQ4_XS" for split quants
    hf_subdir: str = ""
    #: SHA-256 of the tested file (first part for split GGUFs): an older local copy is flagged as outdated
    sha256: Optional[str] = None
    #: draft tokens per step when the GGUF has built-in MTP layers (llama-server --spec-type draft-mtp)
    mtp_draft_max: int = Field(default=3, ge=1, le=16)
    #: largest context the Extended preset may use for this model (None = the tier default)
    max_ctx_extended: Optional[int] = Field(default=None, ge=512)
    #: extra llama-server flags (allow-listed below), e.g. keeping Qwen4's engram embeddings in RAM
    extra_args: list[str] = Field(default_factory=list)
    #: sampling that fills what a request leaves unset (top_p, top_k, min_p, presence_penalty, repeat_penalty)
    sampling: dict[str, float] = Field(default_factory=dict)
    #: the same while the model thinks (reasoning on); may also set temperature. Empty = use `sampling`.
    #: Qwen4 thinking with the non-thinking 0.2 / top_p 0.8 looped without ever closing (Claude Code, 2026-12-05)
    sampling_thinking: dict[str, float] = Field(default_factory=dict)
    #: never recommended for download automatically; used only once the user has downloaded it
    opt_in: bool = False
    #: never picked for a role or a pipeline step: used only when a client names it (e.g. an abliterated variant
    #: that shares the GPU slot of the main chat model)
    explicit_only: bool = False

    @field_validator("extra_args")
    @classmethod
    def _check_extra_args(cls, args: list[str]) -> list[str]:
        for a in args:
            if a.startswith("-") and a not in _ALLOWED_EXTRA_FLAGS:
                raise ValueError(f"llama-server flag '{a}' is not allowed in models.yaml extra_args")
        return args

    @field_validator("sampling", "sampling_thinking")
    @classmethod
    def _check_sampling(cls, values: dict[str, float], info) -> dict[str, float]:
        allowed = _ALLOWED_SAMPLING_KEYS | ({"temperature"} if info.field_name == "sampling_thinking" else set())
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unsupported sampling keys: {sorted(unknown)}")
        return values

    def part_filenames(self) -> list[str]:
        """Every file of the model: one name, or all parts of a split GGUF (x-00001-of-0000N.gguf)."""
        from localmesh.runtime.gguf_meta import split_part_names

        return split_part_names(self.filename)

    def hf_file_url(self, filename: str) -> str:
        sub = self.hf_subdir.strip("/")
        path = f"{sub}/{filename}" if sub else filename
        return f"https://huggingface.co/{self.hf_repo}/resolve/main/{path}"

    def estimated_memory_gb(self, use_gpu: bool) -> float:
        """Return estimated memory footprint based on execution target."""
        return self.est_vram_gb if use_gpu else self.est_ram_gb

    def local_mmproj_filename(self) -> Optional[str]:
        """Return a collision-free local filename for mmproj projectors."""
        if not self.mmproj_filename:
            return None
        generic = {"mmproj-f16.gguf", "mmproj-bf16.gguf", "mmproj-f32.gguf", "mmproj-q8_0.gguf"}
        if self.mmproj_filename.lower() in generic:
            return f"{self.id}-{self.mmproj_filename}"
        return self.mmproj_filename


_ALLOWED_EXTRA_FLAGS = {
    "-ot",
    "--override-tensor",
    "-lm",
    "--load-mode",
    "-lzm",
    "--lazy-mode",
    "--cpu-moe",
    "--n-cpu-moe",
    "--swa-full",
    "--no-mmap",
    "--mlock",
}
_ALLOWED_SAMPLING_KEYS = {"top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"}


class CatalogFile(BaseModel):
    """Schema of models.yaml."""

    version: str = "1.0"
    models: list[ModelSpec]


class ModelRegistry:
    """Loads specialist models and selects the best fit for any hardware profile."""

    def __init__(self, models: list[ModelSpec]) -> None:
        self._models = models
        self._by_id = {m.id: m for m in models}
        #: optional measured results of this machine: callable(model) -> result of the model benchmark or None
        self.measured: Optional[Callable[[ModelSpec], object]] = None
        #: optional "is this model's file on disk?" checker, set by the server (see select_best_model)
        self.availability: Optional[Callable[[ModelSpec], bool]] = None
        #: optional "is this model served by a healthy external llama-server?" checker (runtime/external.py)
        self.served_externally: Optional[Callable[[ModelSpec], bool]] = None

    @classmethod
    def default_config_path(cls) -> Path:
        """Locate the model catalog.

        Order: $LOCALMESH_MODELS_YAML, ~/.localmesh/models.yaml (user override), ./config/models.yaml
        (legacy checkout layout), then the copy bundled inside the package (always present after pip install).
        """
        import os

        candidates = []
        env_path = os.environ.get("LOCALMESH_MODELS_YAML")
        if env_path:
            candidates.append(Path(env_path).expanduser())
        candidates += [
            Path.home() / ".localmesh" / "models.yaml",
            Path.cwd() / "config" / "models.yaml",
            Path(__file__).resolve().parents[1] / "data" / "models.yaml",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            "Could not find models.yaml (bundled copy missing?). Pass an explicit path to ModelRegistry.load_from_file()."
        )

    @classmethod
    def load_default(cls) -> ModelRegistry:
        registry = cls.load_from_file(cls.default_config_path())
        from localmesh.registry.custom import merge_custom_into

        merge_custom_into(registry)  # models the user added from Hugging Face (~/.localmesh/custom_models.yaml)
        return registry

    def add_model(self, spec: ModelSpec) -> bool:
        """Add a model at runtime; False when the id is already taken."""
        if spec.id in self._by_id:
            return False
        self._models.append(spec)
        self._by_id[spec.id] = spec
        return True

    def remove_model(self, model_id: str) -> bool:
        spec = self._by_id.pop(model_id, None)
        if spec is None:
            return False
        self._models.remove(spec)
        return True

    @classmethod
    def load_from_file(cls, path: Path) -> ModelRegistry:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        catalog = CatalogFile.model_validate(raw)
        return cls(catalog.models)

    @property
    def models(self) -> list[ModelSpec]:
        return list(self._models)

    def get(self, model_id: str) -> ModelSpec:
        if model_id not in self._by_id:
            raise KeyError(f"Unknown model id: {model_id}")
        return self._by_id[model_id]

    def by_role(self, role: SpecialistRole) -> list[ModelSpec]:
        """Models that may fill `role` (explicit-only variants are used only when a client names them)."""
        return [m for m in self._models if m.role == role and not m.explicit_only]

    def select_best_model(
        self,
        role: SpecialistRole,
        profile: HardwareProfile,
        *,
        allow_fallback: bool = True,
        prefer_available: bool = False,
    ) -> ModelSpec:
        """Choose the model for `role` on `profile` (see _select_with_reason for the rules)."""
        return self._select_with_reason(role, profile, allow_fallback=allow_fallback, prefer_available=prefer_available)[0]

    def selection_reason(self, role: SpecialistRole, profile: HardwareProfile) -> Optional[str]:
        """Why the model in use differs from the largest one that fits, when measurements decided it."""
        try:
            return self._select_with_reason(role, profile, prefer_available=True)[1]
        except (RuntimeError, ValueError):
            return None

    #: a smaller model replaces a larger one only when it passed at least this many more benchmark tasks
    MEASURED_TASK_MARGIN = 2
    #: below this writing speed a model is unusable for chat; a 3x faster one of similar quality replaces it
    MEASURED_MIN_TOK_S = 3.0

    def _measured(self, m: ModelSpec):
        if self.measured is None:
            return None
        try:
            res = self.measured(m)
        except Exception:
            return None
        if res is None or getattr(res, "error", "") or int(getattr(res, "tasks_total", 0) or 0) < 5:
            return None
        return res

    def _measured_choice(self, role: SpecialistRole, candidates: list[ModelSpec]) -> tuple[ModelSpec, Optional[str]]:
        """Largest candidate, unless the model benchmark of this machine shows a smaller one is clearly better.

        Quality (code tasks) decides for coder and reasoner only: the tasks say little about prose or vision.
        Speed decides for every role, and only when the largest model is too slow to use."""
        best = max(candidates, key=lambda m: (m.params_b, m.ctx_size))
        rb = self._measured(best)
        if rb is None:
            return best, None
        others = [(m, self._measured(m)) for m in candidates if m.filename != best.filename]
        others = [(m, r) for m, r in others if r is not None]
        if role in {SpecialistRole.CODER, SpecialistRole.REASONER}:
            better = [(m, r) for m, r in others if r.tasks_passed - rb.tasks_passed >= self.MEASURED_TASK_MARGIN]
            if better:
                m, r = max(better, key=lambda mr: (mr[1].tasks_passed, mr[0].params_b))
                return m, (f"measured on this machine: {r.tasks_passed}/{r.tasks_total} code tasks, "
                           f"against {rb.tasks_passed}/{rb.tasks_total} for {best.name}")
        if 0 < rb.write_tok_s < self.MEASURED_MIN_TOK_S:
            faster = [(m, r) for m, r in others
                      if r.write_tok_s >= 3 * rb.write_tok_s and r.tasks_passed >= rb.tasks_passed - 1]
            if faster:
                m, r = max(faster, key=lambda mr: (mr[1].tasks_passed, mr[1].write_tok_s))
                return m, (f"measured on this machine: {r.write_tok_s:g} tok/s, against {rb.write_tok_s:g} tok/s "
                           f"for {best.name}")
        return best, None

    def _select_with_reason(
        self,
        role: SpecialistRole,
        profile: HardwareProfile,
        *,
        allow_fallback: bool = True,
        prefer_available: bool = False,
    ) -> tuple[ModelSpec, Optional[str]]:
        """Choose the most capable model for `role` that fits `profile`.

        With `prefer_available=True` (used when actually running a request) and an `availability` checker
        set on the registry, a model that is already on disk wins over an ideal one that is not downloaded:
        first the best downloaded model that fits the budget, then the smallest downloaded model allowed
        for the tier (llama.cpp offloads the rest to RAM). The recommended lineup (prefer_available=False)
        still shows the ideal model so the UI keeps suggesting the download.
        """
        candidates = self.by_role(role)
        if not candidates:
            raise ValueError(f"No models registered for role '{role.value}'.")
        # A model another service already keeps in VRAM (configured with --external) costs no local memory:
        # it wins over anything LocalMesh would have to load itself, on any tier.
        if self.served_externally is not None:
            external = [m for m in candidates if self._is_served_externally(m)]
            if external:
                return max(external, key=lambda m: (m.params_b, m.ctx_size)), None

        # opt-in models (e.g. a new architecture still being benchmarked) are only used once downloaded
        if any(m.opt_in for m in candidates):
            downloaded_opt_in = {m.id for m in candidates if m.opt_in and self._is_available(m)}
            regular = [m for m in candidates if not m.opt_in or m.id in downloaded_opt_in]
            candidates = regular or candidates

        fitting = [
            m
            for m in candidates
            if m.min_tier <= int(profile.tier)
            and m.estimated_memory_gb(profile.use_gpu) <= profile.safe_memory_budget_gb
        ]

        if prefer_available and self.availability is not None:
            _avail = self._is_available

            fitting_avail = [m for m in fitting if _avail(m)]
            if fitting_avail:
                return self._measured_choice(role, fitting_avail)
            ideal = max(fitting, key=lambda m: (m.params_b, m.ctx_size)) if fitting else None
            if ideal is None or not _avail(ideal):
                tier_avail = [m for m in candidates if m.min_tier <= int(profile.tier) and _avail(m)]
                if tier_avail:
                    return min(tier_avail, key=lambda m: m.estimated_memory_gb(profile.use_gpu)), None

        if fitting:
            return max(fitting, key=lambda m: (m.params_b, m.ctx_size)), None

        if allow_fallback:
            return min(candidates, key=lambda m: m.estimated_memory_gb(profile.use_gpu)), None

        raise RuntimeError(
            f"No model for role '{role.value}' fits memory budget ({profile.safe_memory_budget_gb} GB)."
        )

    def _is_served_externally(self, m: ModelSpec) -> bool:
        try:
            return bool(self.served_externally and self.served_externally(m))
        except Exception:
            return False

    def _is_available(self, m: ModelSpec) -> bool:
        if self.availability is None:
            return False
        try:
            return bool(self.availability(m))
        except Exception:
            return False

    def recommend_for_profile(self, profile: HardwareProfile) -> dict[SpecialistRole, ModelSpec]:
        """Return the recommended specialist lineup for the given hardware profile."""
        return {
            role: self.select_best_model(role, profile)
            for role in SpecialistRole
            if self.by_role(role)
        }
