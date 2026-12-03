"""Declarative model registry for future-proof open-weight specialist selection."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

from localmesh.hardware.profiler import HardwareProfile


class SpecialistRole(str, Enum):
    """Supported specialist roles in a LocalMesh pipeline."""

    ROUTER = "router"
    CODER = "coder"
    REASONER = "reasoner"
    WRITER = "writer"
    SUMMARIZER = "summarizer"
    VISION = "vision"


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


class CatalogFile(BaseModel):
    """Schema of models.yaml."""

    version: str = "1.0"
    models: list[ModelSpec]


class ModelRegistry:
    """Loads specialist models and selects the best fit for any hardware profile."""

    def __init__(self, models: list[ModelSpec]) -> None:
        self._models = models
        self._by_id = {m.id: m for m in models}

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
        return cls.load_from_file(cls.default_config_path())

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
        return [m for m in self._models if m.role == role]

    def select_best_model(
        self,
        role: SpecialistRole,
        profile: HardwareProfile,
        *,
        allow_fallback: bool = True,
    ) -> ModelSpec:
        """Choose the most capable model for `role` that fits `profile`."""
        candidates = self.by_role(role)
        if not candidates:
            raise ValueError(f"No models registered for role '{role.value}'.")

        fitting = [
            m
            for m in candidates
            if m.min_tier <= int(profile.tier)
            and m.estimated_memory_gb(profile.use_gpu) <= profile.safe_memory_budget_gb
        ]

        if fitting:
            return max(fitting, key=lambda m: (m.params_b, m.ctx_size))

        if allow_fallback:
            return min(candidates, key=lambda m: m.estimated_memory_gb(profile.use_gpu))

        raise RuntimeError(
            f"No model for role '{role.value}' fits memory budget ({profile.safe_memory_budget_gb} GB)."
        )

    def recommend_for_profile(self, profile: HardwareProfile) -> dict[SpecialistRole, ModelSpec]:
        """Return the recommended specialist lineup for the given hardware profile."""
        return {
            role: self.select_best_model(role, profile)
            for role in SpecialistRole
            if self.by_role(role)
        }
