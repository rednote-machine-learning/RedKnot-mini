"""Four-axis zero-config AdaptivePlanner for RedKnot-mini.

Unifies the consumer user experience into two steps:
  1. ``redknot index <paths>``  (one-click local compact bank creation)
  2. ``redknot ask ...``        (zero-config adaptive inference)

The planner makes transparent, auditable decisions across four axes:
  1. Route: Prefix Cache (>=50% leading hit) vs RedKnot Non-Prefix vs Full+TailCompact.
  2. Architecture: Gemma-4 SWA+Global+KV-Shared vs Qwen3.8/3.5 Gated DeltaNet+Full.
  3. Score-Concentration Budget: tight 12% for sharp retrieval/multi-hop -> 20%/30%
     (or lossless full_compact) for flat/whole-document summarization.
  4. Hardware & Memory Guard: auto-selects chunk sizes, cache limits, and contiguous
     granularity (``block64``/``chunk`` for zero-custom-kernel llama.cpp compatibility).
"""
from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .router import PrefixFirstRouter, RouteDecision
from .selector import DocumentSpan, SelectionConfig, compute_score_concentration


@dataclass(frozen=True)
class HardwareProfile:
    """Auto-detected local hardware capabilities (zero GPU allocation)."""

    device_family: str  # "apple_silicon" | "cuda" | "cpu"
    device_name: str
    total_memory_gb: float
    recommended_chunk_size: int
    metal_cache_limit_gb: float
    prefer_contiguous_blocks: bool = True

    @classmethod
    def detect(cls, *, prefer_contiguous_blocks: bool = True) -> "HardwareProfile":
        sys_name = platform.system()
        if sys_name == "Darwin" and platform.machine() == "arm64":
            mem_gb = 16.0
            dev_name = "Apple Silicon"
            try:
                mem_b = int(
                    subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
                )
                mem_gb = round(mem_b / (1024**3), 2)
            except Exception:
                pass
            try:
                dev_name = subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                ).strip()
            except Exception:
                pass
            # Conservative cache limit on 16-24 GB daily-driver Macs to avoid OS swap
            cache_lim = 1.5 if mem_gb <= 24.0 else 4.0
            chunk_sz = 1024 if mem_gb <= 24.0 else 2048
            return cls(
                device_family="apple_silicon",
                device_name=dev_name,
                total_memory_gb=mem_gb,
                recommended_chunk_size=chunk_sz,
                metal_cache_limit_gb=cache_lim,
                prefer_contiguous_blocks=prefer_contiguous_blocks,
            )

        return cls(
            device_family="cpu",
            device_name=platform.processor() or "CPU",
            total_memory_gb=16.0,
            recommended_chunk_size=1024,
            metal_cache_limit_gb=0.0,
            prefer_contiguous_blocks=prefer_contiguous_blocks,
        )


@dataclass
class AdaptivePlan:
    """Resolved execution plan produced by :class:`AdaptivePlanner`."""

    route: str  # "prefix_cache" | "redknot" | "full_compact"
    model_family: str  # "gemma4" | "qwen3_5"
    selection_cfg: SelectionConfig
    chunk_size: int
    metal_cache_limit_gb: float
    prefix_match_tokens: int = 0
    bank_hit_fraction: float = 0.0
    concentration: Dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> str:
        c_str = ""
        if self.concentration:
            c_str = (
                f" | top12_mass={self.concentration.get('top12_mass', 0.0):.2f}, "
                f"H={self.concentration.get('normalized_entropy', 0.0):.2f}"
            )
        return (
            f"AdaptivePlan(route={self.route}, family={self.model_family}, "
            f"method={self.selection_cfg.method}, granularity={self.selection_cfg.granularity}, "
            f"chunk={self.chunk_size}{c_str}) -> {'; '.join(self.reasons)}"
        )


class AdaptivePlanner:
    """Zero-config four-axis adaptive execution planner for consumer devices."""

    def __init__(
        self,
        *,
        hardware: Optional[HardwareProfile] = None,
        router: Optional[PrefixFirstRouter] = None,
        min_sparse_tokens: int = 4096,
        short_summary_full_limit: int = 16384,
        prefer_contiguous_blocks: bool = True,
        tight_top12_threshold: float = 0.50,
        moderate_top12_threshold: float = 0.32,
        flat_entropy_threshold: float = 0.88,
    ):
        self.hardware = (
            hardware
            if hardware is not None
            else HardwareProfile.detect(prefer_contiguous_blocks=prefer_contiguous_blocks)
        )
        self.router = router if router is not None else PrefixFirstRouter(
            min_redknot_tokens=min_sparse_tokens
        )
        self.min_sparse_tokens = int(min_sparse_tokens)
        self.short_summary_full_limit = int(short_summary_full_limit)
        self.prefer_contiguous_blocks = bool(prefer_contiguous_blocks)
        self.tight_top12_threshold = float(tight_top12_threshold)
        self.moderate_top12_threshold = float(moderate_top12_threshold)
        self.flat_entropy_threshold = float(flat_entropy_threshold)

    def plan_initial(
        self,
        token_ids: Sequence[int],
        *,
        model_family: str,
        documents: Sequence[DocumentSpan],
        bank_hit_fraction: float,
        has_warm_prefix_cache: bool = False,
        has_kv_sharing: bool = False,
    ) -> AdaptivePlan:
        """Axis 1 + Axis 2 + Axis 4 pre-prefill routing decision (< 0.2 ms)."""
        n = len(token_ids)
        reasons: list[str] = []
        decision: RouteDecision = self.router.decide(
            token_ids,
            has_warm_prefix_cache=has_warm_prefix_cache,
            bank_hit_fraction=bank_hit_fraction,
        )

        if decision.route == "prefix_cache":
            reasons.append(decision.reason)
            return AdaptivePlan(
                route="prefix_cache",
                model_family=model_family,
                selection_cfg=SelectionConfig(method="full_compact"),
                chunk_size=self.hardware.recommended_chunk_size,
                metal_cache_limit_gb=self.hardware.metal_cache_limit_gb,
                prefix_match_tokens=decision.prefix_match_tokens,
                bank_hit_fraction=bank_hit_fraction,
                reasons=reasons,
            )

        if decision.route != "redknot" or not documents:
            reasons.append(decision.reason if documents else "no indexed documents -> lossless full")
            return AdaptivePlan(
                route="full_compact",
                model_family=model_family,
                selection_cfg=SelectionConfig(method="full_compact"),
                chunk_size=self.hardware.recommended_chunk_size,
                metal_cache_limit_gb=self.hardware.metal_cache_limit_gb,
                prefix_match_tokens=decision.prefix_match_tokens,
                bank_hit_fraction=bank_hit_fraction,
                reasons=reasons,
            )

        # Non-prefix RedKnot route: pick architecture-native granularity
        reasons.append(decision.reason)
        if model_family == "qwen3_5":
            # Gated DeltaNet requires contiguous whole-chunk refresh + O(1) affine compose on rest
            granularity = "chunk"
            cfg = SelectionConfig(
                method="onestage12",
                final_fraction=0.20,
                head_width=0,
                tail_width=0,
                last_tail_width=0,
                granularity=granularity,
            )
            reasons.append("qwen3_5 DeltaNet -> contiguous chunk refresh + affine (B_d, M_d) chain")
        else:
            granularity = "block64" if self.prefer_contiguous_blocks else "token"
            cfg = SelectionConfig(
                method="progressive12",
                granularity=granularity,
                short_chunk_guard=True,
            )
            reasons.append(
                f"gemma4 -> two-stage progressive ({granularity})"
                + (" + 1-row MinimalCone" if has_kv_sharing else "")
            )

        return AdaptivePlan(
            route="redknot",
            model_family=model_family,
            selection_cfg=cfg,
            chunk_size=self.hardware.recommended_chunk_size,
            metal_cache_limit_gb=self.hardware.metal_cache_limit_gb,
            prefix_match_tokens=decision.prefix_match_tokens,
            bank_hit_fraction=bank_hit_fraction,
            reasons=reasons,
        )

    def adapt_budget_from_anchor(
        self,
        plan: AdaptivePlan,
        *,
        anchor_scores: np.ndarray,
        documents: Sequence[DocumentSpan],
        prompt_tokens: int,
        has_kv_sharing: bool = False,
    ) -> AdaptivePlan:
        """Axis 3 post-anchor budget adaptation based on attention concentration & entropy.

        Sharp retrieval / multi-hop queries keep tight 12% (or 20% chunk for Qwen3.8).
        Flat whole-document summarization queries automatically widen to 20%-30%
        (or lossless ``full_compact`` on short KV-shared prompts) to protect fidelity.
        """
        if plan.route != "redknot" or not documents:
            return plan

        conc = compute_score_concentration(anchor_scores, documents, top_fraction=0.12)
        top12 = conc["top12_mass"]
        norm_h = conc["normalized_entropy"]
        gran = plan.selection_cfg.granularity

        if plan.model_family == "qwen3_5":
            # Chunk-level budget adaptation for Gated DeltaNet hybrids
            if top12 >= self.tight_top12_threshold or norm_h <= 0.78:
                frac = 0.20
                tier = "tight chunk refresh (20%)"
            elif top12 >= self.moderate_top12_threshold:
                frac = 0.35
                tier = "moderate chunk refresh (35%)"
            else:
                frac = 0.50
                tier = "broad summary chunk refresh (50%)"
            new_cfg = SelectionConfig(
                method="onestage12",
                final_fraction=frac,
                head_width=0,
                tail_width=0,
                last_tail_width=0,
                granularity="chunk",
            )
            return AdaptivePlan(
                route="redknot",
                model_family=plan.model_family,
                selection_cfg=new_cfg,
                chunk_size=plan.chunk_size,
                metal_cache_limit_gb=plan.metal_cache_limit_gb,
                prefix_match_tokens=plan.prefix_match_tokens,
                bank_hit_fraction=plan.bank_hit_fraction,
                concentration=conc,
                reasons=[*plan.reasons, f"anchor score entropy -> {tier}"],
            )

        # Gemma-4 / SWA+Global progressive budget adaptation
        if top12 >= self.tight_top12_threshold or norm_h <= 0.78:
            new_cfg = SelectionConfig(
                method="progressive12",
                granularity=gran,
                short_chunk_guard=True,
            )
            reason = f"concentrated evidence (top12={top12:.2f}, H={norm_h:.2f}) -> tight 12%"
            new_route = "redknot"
        elif top12 >= self.moderate_top12_threshold:
            new_cfg = SelectionConfig(
                method="progressive20",
                granularity=gran,
                short_chunk_guard=True,
            )
            reason = f"moderate spread (top12={top12:.2f}, H={norm_h:.2f}) -> balanced 20%"
            new_route = "redknot"
        elif norm_h >= self.flat_entropy_threshold and has_kv_sharing and prompt_tokens <= self.short_summary_full_limit:
            new_cfg = SelectionConfig(method="all", granularity=gran)
            reason = f"flat global summary (top12={top12:.2f}, H={norm_h:.2f}) -> lossless full_compact"
            new_route = "redknot"
        else:
            new_cfg = SelectionConfig(
                method="progressive30",
                granularity=gran,
                short_chunk_guard=True,
            )
            reason = f"broad global query (top12={top12:.2f}, H={norm_h:.2f}) -> wide 30%"
            new_route = "redknot"

        return AdaptivePlan(
            route=new_route,
            model_family=plan.model_family,
            selection_cfg=new_cfg,
            chunk_size=plan.chunk_size,
            metal_cache_limit_gb=plan.metal_cache_limit_gb,
            prefix_match_tokens=plan.prefix_match_tokens,
            bank_hit_fraction=plan.bank_hit_fraction,
            concentration=conc,
            reasons=[*plan.reasons, reason],
        )
