"""Four-axis zero-config AdaptivePlanner for RedKnot-mini (Pure Python + NumPy).

Axes:
  1. Route: Prefix-First (>=50% leading hit) vs Hybrid Hot/Warm RedKnot vs Lossless Full+TailCompact.
  2. Model Family: Gemma 4 (SWA+Global+MinimalCone) vs Qwen 3.8/3.5 (DeltaNet affine + chunk refresh).
  3. Score-Concentration / Entropy Budget: tight 12% -> balanced 20% -> wide 30% / lossless.
  4. Hardware & Memory Guard: chunk sizing, cache caps, and contiguous granularity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

from .contracts import ContextSpan, HardwareProfile, ModelSpec
from .router import PrefixFirstRouter, RouteDecision
from .selector import SelectionConfig, compute_score_concentration


@dataclass
class AdaptivePlan:
    """Resolved execution plan produced by :class:`AdaptivePlanner`."""

    route: str  # "prefix_cache" | "redknot" | "full_compact"
    model_family: str  # "gemma4" | "qwen3_5"
    selection_cfg: SelectionConfig
    chunk_size: int
    metal_cache_limit_gb: float
    transport_mode: str = "unified_mmap"
    prefix_match_tokens: int = 0
    warm_hit_fraction: float = 0.0
    hot_span_count: int = 0
    warm_span_count: int = 0
    concentration: Dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    @property
    def bank_hit_fraction(self) -> float:
        return self.warm_hit_fraction

    def summary(self) -> str:
        c_str = ""
        if self.concentration:
            c_str = (
                f" | top12={self.concentration.get('top12_mass', 0.0):.2f}, "
                f"H={self.concentration.get('normalized_entropy', 0.0):.2f}"
            )
        return (
            f"AdaptivePlan(route={self.route}, family={self.model_family}, "
            f"method={self.selection_cfg.method}, gran={self.selection_cfg.granularity}, "
            f"warm={self.warm_span_count}, hot={self.hot_span_count}{c_str}) -> {'; '.join(self.reasons)}"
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
        self.router = (
            router
            if router is not None
            else PrefixFirstRouter(min_redknot_tokens=min_sparse_tokens)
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
        model_family: Optional[str] = None,
        spec: Optional[ModelSpec] = None,
        documents: Sequence[ContextSpan] = (),
        bank_hit_fraction: Optional[float] = None,
        has_warm_prefix_cache: bool = False,
        has_kv_sharing: Optional[bool] = None,
    ) -> AdaptivePlan:
        """Axis 1 + Axis 2 + Axis 4 pre-prefill routing decision (< 0.2 ms)."""
        fam = spec.family if spec is not None else (model_family or "gemma4")
        kv_shared = spec.supports_minimal_cone if spec is not None else bool(has_kv_sharing)

        warm_spans = [d for d in documents if d.is_warm_reusable]
        hot_spans = [d for d in documents if not d.is_warm_reusable]
        if bank_hit_fraction is None:
            warm_toks = sum(d.length for d in warm_spans)
            warm_frac = warm_toks / max(1, len(token_ids))
        else:
            warm_frac = float(bank_hit_fraction)

        reasons: list[str] = []
        decision: RouteDecision = self.router.decide(
            token_ids,
            has_warm_prefix_cache=has_warm_prefix_cache,
            bank_hit_fraction=warm_frac,
        )

        if decision.route == "prefix_cache":
            reasons.append(decision.reason)
            return AdaptivePlan(
                route="prefix_cache",
                model_family=fam,
                selection_cfg=SelectionConfig(method="full_compact"),
                chunk_size=self.hardware.recommended_chunk_size,
                metal_cache_limit_gb=self.hardware.cache_limit_gb,
                transport_mode=self.hardware.transport_mode,
                prefix_match_tokens=decision.prefix_match_tokens,
                warm_hit_fraction=warm_frac,
                hot_span_count=len(hot_spans),
                warm_span_count=len(warm_spans),
                reasons=reasons,
            )

        if decision.route != "redknot" or not warm_spans:
            reasons.append(
                decision.reason
                if warm_spans
                else f"all-hot/cold context ({len(hot_spans)} hot spans, 0 warm) -> lossless full"
            )
            return AdaptivePlan(
                route="full_compact",
                model_family=fam,
                selection_cfg=SelectionConfig(method="full_compact"),
                chunk_size=self.hardware.recommended_chunk_size,
                metal_cache_limit_gb=self.hardware.cache_limit_gb,
                transport_mode=self.hardware.transport_mode,
                prefix_match_tokens=decision.prefix_match_tokens,
                warm_hit_fraction=warm_frac,
                hot_span_count=len(hot_spans),
                warm_span_count=len(warm_spans),
                reasons=reasons,
            )

        reasons.append(decision.reason)
        if hot_spans:
            reasons.append(
                f"hybrid hot/warm ({len(warm_spans)} warm banked + {len(hot_spans)} hot online)"
            )

        if fam == "qwen3_5":
            cfg = SelectionConfig(
                method="onestage12",
                final_fraction=0.20,
                head_width=0,
                tail_width=0,
                last_tail_width=0,
                granularity="chunk",
            )
            reasons.append("qwen3_5 DeltaNet -> contiguous chunk refresh + O(1) affine (B_d, M_d)")
        else:
            granularity = "block64" if self.prefer_contiguous_blocks else "token"
            cfg = SelectionConfig(
                method="progressive12",
                granularity=granularity,
                short_chunk_guard=True,
            )
            reasons.append(
                f"gemma4 -> two-stage progressive ({granularity})"
                + (" + 1-row MinimalCone" if kv_shared else "")
            )

        return AdaptivePlan(
            route="redknot",
            model_family=fam,
            selection_cfg=cfg,
            chunk_size=self.hardware.recommended_chunk_size,
            metal_cache_limit_gb=self.hardware.cache_limit_gb,
            transport_mode=self.hardware.transport_mode,
            prefix_match_tokens=decision.prefix_match_tokens,
            warm_hit_fraction=warm_frac,
            hot_span_count=len(hot_spans),
            warm_span_count=len(warm_spans),
            reasons=reasons,
        )

    def adapt_budget_from_anchor(
        self,
        plan: AdaptivePlan,
        *,
        anchor_scores: np.ndarray,
        documents: Sequence[ContextSpan],
        prompt_tokens: int,
        has_kv_sharing: bool = False,
    ) -> AdaptivePlan:
        """Axis 3 post-anchor budget adaptation from attention concentration & entropy."""
        if plan.route != "redknot" or not documents:
            return plan

        conc = compute_score_concentration(anchor_scores, documents, top_fraction=0.12)
        top12 = conc["top12_mass"]
        norm_h = conc["normalized_entropy"]
        gran = plan.selection_cfg.granularity

        if plan.model_family == "qwen3_5":
            if top12 >= self.tight_top12_threshold or norm_h <= 0.78:
                frac, tier = 0.20, "tight chunk refresh (20%)"
            elif top12 >= self.moderate_top12_threshold:
                frac, tier = 0.35, "moderate chunk refresh (35%)"
            else:
                frac, tier = 0.50, "broad summary chunk refresh (50%)"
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
                transport_mode=plan.transport_mode,
                prefix_match_tokens=plan.prefix_match_tokens,
                warm_hit_fraction=plan.warm_hit_fraction,
                hot_span_count=plan.hot_span_count,
                warm_span_count=plan.warm_span_count,
                concentration=conc,
                reasons=[*plan.reasons, f"anchor entropy -> {tier}"],
            )

        if top12 >= self.tight_top12_threshold or norm_h <= 0.78:
            new_cfg = SelectionConfig(
                method="progressive12", granularity=gran, short_chunk_guard=True
            )
            reason = f"concentrated evidence (top12={top12:.2f}, H={norm_h:.2f}) -> tight 12%"
        elif top12 >= self.moderate_top12_threshold:
            new_cfg = SelectionConfig(
                method="progressive20", granularity=gran, short_chunk_guard=True
            )
            reason = f"moderate spread (top12={top12:.2f}, H={norm_h:.2f}) -> balanced 20%"
        elif (
            norm_h >= self.flat_entropy_threshold
            and has_kv_sharing
            and prompt_tokens <= self.short_summary_full_limit
        ):
            new_cfg = SelectionConfig(method="all", granularity=gran)
            reason = f"flat summary (top12={top12:.2f}, H={norm_h:.2f}) -> lossless full_compact"
        else:
            new_cfg = SelectionConfig(
                method="progressive30", granularity=gran, short_chunk_guard=True
            )
            reason = f"broad query (top12={top12:.2f}, H={norm_h:.2f}) -> wide 30%"

        return AdaptivePlan(
            route="redknot",
            model_family=plan.model_family,
            selection_cfg=new_cfg,
            chunk_size=plan.chunk_size,
            metal_cache_limit_gb=plan.metal_cache_limit_gb,
            transport_mode=plan.transport_mode,
            prefix_match_tokens=plan.prefix_match_tokens,
            warm_hit_fraction=plan.warm_hit_fraction,
            hot_span_count=plan.hot_span_count,
            warm_span_count=plan.warm_span_count,
            concentration=conc,
            reasons=[*plan.reasons, reason],
        )
