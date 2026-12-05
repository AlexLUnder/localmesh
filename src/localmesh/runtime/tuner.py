"""Hardware-aware runtime tuner: dynamic KV-cache quantization, hybrid GPU offload, and speculative decoding."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from localmesh.hardware.profiler import HardwareProfile, HardwareTier
from localmesh.registry.catalog import ModelRegistry, ModelSpec, SpecialistRole


class ContextBudget(BaseModel):
    """Tier-scaled memory/prompt context budgets across handoff, history, and docs."""

    preset: str = "auto"
    handoff_token_budget: int = Field(ge=256)
    max_history_chars: int = Field(ge=800)
    max_doc_chars: int = Field(ge=1000)
    max_output_tokens: int = Field(ge=256)
    max_turns: int = Field(ge=2)


class TunedLaunchConfig(BaseModel):
    """Computed llama-server launch parameters optimized for a specific model + hardware profile."""

    model_id: str
    ctx_size: int = Field(ge=512)
    gpu_layers: int
    kv_quant: str
    flash_attn: bool
    batch_size: int
    threads: int
    draft_model_id: Optional[str] = None
    draft_model_path: Optional[Path] = None
    draft_max_tokens: int = 8
    #: llama-server --spec-type (e.g. "draft-mtp" for models with built-in MTP layers); None = off
    spec_type: Optional[str] = None
    notes: list[str] = Field(default_factory=list)


class RuntimeTuner:
    """Computes safe, high-throughput llama.cpp launch configs for consumer hardware."""

    #: free VRAM/RAM beyond the model estimate required before a model's long Extended context is used
    LONG_CONTEXT_HEADROOM_GB = 3.0
    #: hard ceiling for one reply (~1000+ lines of code); the backend still clamps it to the free context
    MAX_OUTPUT_TOKENS = 16384
    #: with a 128K+ window: Qwen recommends 32K-token replies (thinking included) for ordinary use
    MAX_OUTPUT_TOKENS_LONG_CTX = 32768

    @classmethod
    def max_output_cap(cls, ctx_size: Optional[int] = None) -> int:
        """Ceiling for one reply when the client sets none: LOCALMESH_MAX_OUTPUT_TOKENS, else 32K for a 128K+
        window (a long thinking answer fits), else 16K. A reply cut by a loop costs at most this many tokens."""
        import os

        env = (os.environ.get("LOCALMESH_MAX_OUTPUT_TOKENS") or "").strip()
        if env.isdigit() and int(env) >= 256:
            return int(env)
        return cls.MAX_OUTPUT_TOKENS_LONG_CTX if (ctx_size or 0) >= 131072 else cls.MAX_OUTPUT_TOKENS

    _BASE_CONTEXT_BY_TIER = {
        HardwareTier.TIER_0_ULTRALIGHT: dict(
            handoff_token_budget=800,
            max_history_chars=2400,
            max_doc_chars=3000,
            max_output_tokens=3584,
            max_turns=6,
        ),
        HardwareTier.TIER_1_CONSUMER: dict(
            handoff_token_budget=2200,
            max_history_chars=6400,
            max_doc_chars=6000,
            max_output_tokens=4096,
            max_turns=10,
        ),
        HardwareTier.TIER_2_PROSUMER: dict(
            handoff_token_budget=4500,
            max_history_chars=14000,
            max_doc_chars=12000,
            max_output_tokens=6144,
            max_turns=16,
        ),
        HardwareTier.TIER_3_CLUSTER: dict(
            handoff_token_budget=6000,
            max_history_chars=20000,
            max_doc_chars=18000,
            max_output_tokens=8192,
            max_turns=20,
        ),
    }

    @classmethod
    def context_budget(
        cls,
        tier: HardwareTier,
        preset: str = "auto",
        *,
        safe_memory_budget_gb: Optional[float] = None,
    ) -> ContextBudget:
        """Compute tier-scaled context budgets adjusted by safe memory headroom and preset."""
        effective_tier = tier
        if safe_memory_budget_gb is not None:
            if safe_memory_budget_gb < 4.5:
                effective_tier = HardwareTier.TIER_0_ULTRALIGHT
            elif safe_memory_budget_gb < 10.0 and effective_tier > HardwareTier.TIER_1_CONSUMER:
                effective_tier = HardwareTier.TIER_1_CONSUMER

        base = cls._BASE_CONTEXT_BY_TIER[effective_tier]
        norm_preset = preset if preset in {"compact", "auto", "extended"} else "auto"
        scale = {"compact": 0.6, "auto": 1.0, "extended": 1.5}[norm_preset]

        return ContextBudget(
            preset=norm_preset,
            handoff_token_budget=max(400, min(8192, int(round(base["handoff_token_budget"] * scale)))),
            max_history_chars=max(1200, min(28000, int(round(base["max_history_chars"] * scale)))),
            max_doc_chars=max(1500, min(24000, int(round(base["max_doc_chars"] * scale)))),
            max_output_tokens=max(512, min(cls.max_output_cap(), int(round(base["max_output_tokens"] * scale)))),
            max_turns=max(3, min(30, int(round(base["max_turns"] * scale)))),
        )

    @classmethod
    def tune(
        cls,
        model: ModelSpec,
        profile: HardwareProfile,
        *,
        registry: Optional[ModelRegistry] = None,
        models_dir: Optional[Path] = None,
        enable_speculative: bool = False,
        context_preset: str = "auto",
        mtp_layers: int = 0,
        engine_supports_mtp: bool = False,
    ) -> TunedLaunchConfig:
        notes: list[str] = []
        est_mem = model.estimated_memory_gb(profile.use_gpu)
        headroom_gb = round(profile.safe_memory_budget_gb - est_mem, 2)

        # 1. Dynamic KV-cache quantization based on tier and memory headroom
        # Vision models (mmproj) degrade severely with q4_0 KV-cache -> keep at least q8_0
        if model.role == SpecialistRole.VISION or model.mmproj_filename:
            kv_quant = "q8_0"
            notes.append("KV cache kept at q8_0 for Vision stability (avoids visual token degeneration).")
        elif profile.tier == HardwareTier.TIER_0_ULTRALIGHT or headroom_gb < 1.5:
            kv_quant = "q4_0"
            notes.append("KV cache set to q4_0 to save memory on a tight budget.")
        else:
            kv_quant = model.kv_quant or "q8_0"

        # 2. Adaptive context window so KV cache never triggers OOM
        ctx_size = model.ctx_size
        is_vision = model.role == SpecialistRole.VISION or bool(model.mmproj_filename)
        norm_preset = context_preset if context_preset in {"compact", "auto", "extended"} else "auto"

        if norm_preset == "compact":
            ctx_size = min(ctx_size, 8192 if profile.tier >= HardwareTier.TIER_2_PROSUMER else 4096)
            notes.append(f"Compact context preset: ctx_size={ctx_size}.")
        elif norm_preset == "extended" and not is_vision:
            ext_target = {
                HardwareTier.TIER_0_ULTRALIGHT: 8192,
                HardwareTier.TIER_1_CONSUMER: 24576,
                HardwareTier.TIER_2_PROSUMER: 65536,
                HardwareTier.TIER_3_CLUSTER: 65536,
            }[profile.tier]
            # Models measured to keep quality at long context (e.g. Qwen3.8 27B: 128K with q4_0 KV fully in
            # 24 GB VRAM) may go further, but only with real headroom left for the larger cache.
            if (
                model.max_ctx_extended
                and profile.tier >= HardwareTier.TIER_2_PROSUMER
                and headroom_gb >= cls.LONG_CONTEXT_HEADROOM_GB
            ):
                ext_target = max(ext_target, model.max_ctx_extended)
            ctx_size = max(ctx_size, ext_target)
            kv_quant = "q4_0"
            notes.append(f"Extended context preset: ctx_size={ctx_size} with q4_0 KV cache.")
        elif headroom_gb < 0.8:
            if profile.tier >= HardwareTier.TIER_1_CONSUMER and est_mem <= profile.safe_memory_budget_gb:
                ctx_size = min(ctx_size, 8192)
            else:
                ctx_size = min(ctx_size, 4096)
            notes.append(f"Context window reduced to {ctx_size} to maintain RAM/VRAM safety headroom.")
        elif profile.tier == HardwareTier.TIER_0_ULTRALIGHT:
            ctx_size = min(ctx_size, 4096)

        # 3. Hybrid GPU layer offloading when a model exceeds VRAM budget
        if not profile.use_gpu:
            gpu_layers = 0
            flash_attn = False
        elif est_mem <= profile.safe_memory_budget_gb:
            gpu_layers = model.gpu_layers  # -1 = full offload
            flash_attn = True
        else:
            # Estimate partial offload ratio (assuming ~32 layers as a safe baseline)
            ratio = max(0.15, min(0.85, (profile.safe_memory_budget_gb * 0.85) / max(0.5, est_mem)))
            gpu_layers = max(1, int(round(32 * ratio)))
            flash_attn = True
            notes.append(f"Hybrid GPU+CPU offload: {gpu_layers} layers in VRAM (model > VRAM budget).")

        # 4. Batch size scaled by tier
        batch_size = {
            HardwareTier.TIER_0_ULTRALIGHT: 512,
            HardwareTier.TIER_1_CONSUMER: 1024,
            HardwareTier.TIER_2_PROSUMER: 2048,
            HardwareTier.TIER_3_CLUSTER: 2048,
        }[profile.tier]

        # 5. Speculative decoding. Built-in MTP layers (Qwen3.8 / Qwen4 GGUFs) need no extra model and
        # measured ~1.8x faster writing at equal quality, so they are on by default (LOCALMESH_MTP=0 disables).
        draft_model_id: Optional[str] = None
        draft_model_path: Optional[Path] = None
        draft_max_tokens = 8
        spec_type: Optional[str] = None
        mtp_disabled = os.environ.get("LOCALMESH_MTP", "1").strip().lower() in {"0", "false", "off", "no"}
        if mtp_layers > 0 and not is_vision and not mtp_disabled:
            if engine_supports_mtp:
                spec_type = "draft-mtp"
                draft_max_tokens = model.mtp_draft_max
                notes.append(f"Built-in MTP speculative decoding active ({draft_max_tokens} draft tokens).")
            else:
                notes.append("This model has built-in MTP layers: update the engine to enable faster decoding.")
        if spec_type is None and enable_speculative and registry is not None and model.family:
            draft = cls._find_compatible_draft(model, profile, registry, models_dir, headroom_gb)
            if draft is not None:
                draft_spec, draft_path = draft
                draft_model_id = draft_spec.id
                draft_model_path = draft_path
                notes.append(
                    f"Speculative decoding active: draft '{draft_spec.id}' ({draft_spec.params_b}B) "
                    f"paired with '{model.id}' ({model.params_b}B)."
                )

        return TunedLaunchConfig(
            model_id=model.id,
            ctx_size=ctx_size,
            gpu_layers=gpu_layers,
            kv_quant=kv_quant,
            flash_attn=flash_attn,
            batch_size=batch_size,
            threads=profile.cpu_cores_physical,
            draft_model_id=draft_model_id,
            draft_model_path=draft_model_path,
            draft_max_tokens=draft_max_tokens,
            spec_type=spec_type,
            notes=notes,
        )

    @staticmethod
    def _find_compatible_draft(
        target: ModelSpec,
        profile: HardwareProfile,
        registry: ModelRegistry,
        models_dir: Optional[Path],
        headroom_gb: float,
    ) -> Optional[tuple[ModelSpec, Path]]:
        """Pick the smallest downloaded same-family model that is at least 2.5x smaller than target."""
        if models_dir is None:
            return None

        candidates = [
            m
            for m in registry.models
            if m.id != target.id
            and m.family == target.family
            and m.params_b <= (target.params_b / 2.5)
            and m.estimated_memory_gb(profile.use_gpu) <= max(0.0, headroom_gb - 0.3)
        ]
        if not candidates:
            return None

        candidates.sort(key=lambda m: m.params_b)
        for cand in candidates:
            path = Path(cand.local_path) if cand.local_path else (models_dir / cand.filename)
            try:
                if path.exists() and path.stat().st_size > 0:
                    return cand, path
            except OSError:
                continue
        return None
