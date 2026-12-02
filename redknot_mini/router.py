"""Honest Prefix-First + Non-Prefix Fallback router for consumer Apple Silicon serving.

Reflects the empirical routing boundary established in RedKnot-Anchor (Round L29):
- High exact leading prefix overlap (>= 50%): route to lossless native Prefix Cache.
- Reordered/recombined multi-document queries (< 50% prefix overlap) with warm
  compact KV banks (>= 35% bank coverage): route to RedKnot-Anchor progressive reuse.
- Short or cold prompts: route to bit-exact TailCompact Full prefill.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence


@dataclass(frozen=True)
class RouteDecision:
    route: str  # "prefix_cache" | "redknot" | "full_compact"
    prefix_match_tokens: int
    prefix_match_fraction: float
    bank_hit_fraction: float
    reason: str


@dataclass
class RouterStats:
    total_requests: int = 0
    prefix_cache_routes: int = 0
    redknot_routes: int = 0
    full_compact_routes: int = 0
    prefix_match_sum: float = 0.0
    bank_hit_sum: float = 0.0

    def record(self, decision: RouteDecision) -> None:
        self.total_requests += 1
        self.prefix_match_sum += decision.prefix_match_fraction
        self.bank_hit_sum += decision.bank_hit_fraction
        if decision.route == "prefix_cache":
            self.prefix_cache_routes += 1
        elif decision.route == "redknot":
            self.redknot_routes += 1
        else:
            self.full_compact_routes += 1

    def to_dict(self) -> Dict[str, object]:
        n = max(1, self.total_requests)
        return {
            "total_requests": self.total_requests,
            "prefix_cache_routes": self.prefix_cache_routes,
            "redknot_routes": self.redknot_routes,
            "full_compact_routes": self.full_compact_routes,
            "mean_prefix_match_fraction": round(self.prefix_match_sum / n, 4),
            "mean_bank_hit_fraction": round(self.bank_hit_sum / n, 4),
        }


def longest_common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class PrefixFirstRouter:
    """Automatic router deciding between native Prefix Cache, RedKnot-Anchor, and Full."""

    def __init__(
        self,
        *,
        prefix_hit_threshold: float = 0.50,
        min_bank_hit_fraction: float = 0.35,
        min_redknot_tokens: int = 2048,
    ):
        self.prefix_hit_threshold = prefix_hit_threshold
        self.min_bank_hit_fraction = min_bank_hit_fraction
        self.min_redknot_tokens = min_redknot_tokens
        self.last_prefix_tokens: Optional[tuple[int, ...]] = None
        self.stats = RouterStats()

    def update_warm_prefix(self, token_ids: Sequence[int]) -> None:
        self.last_prefix_tokens = tuple(int(t) for t in token_ids)

    def clear_warm_prefix(self) -> None:
        self.last_prefix_tokens = None

    def decide(
        self,
        token_ids: Sequence[int],
        *,
        has_warm_prefix_cache: bool,
        bank_hit_fraction: float,
        force_route: Optional[str] = None,
    ) -> RouteDecision:
        n = len(token_ids)
        lcp = 0
        if has_warm_prefix_cache and self.last_prefix_tokens is not None:
            lcp = longest_common_prefix(token_ids, self.last_prefix_tokens)
        prefix_frac = lcp / max(1, n)

        if force_route is not None:
            decision = RouteDecision(
                route=force_route,
                prefix_match_tokens=lcp,
                prefix_match_fraction=prefix_frac,
                bank_hit_fraction=bank_hit_fraction,
                reason=f"explicit_override:{force_route}",
            )
            self.stats.record(decision)
            return decision

        if has_warm_prefix_cache and prefix_frac >= self.prefix_hit_threshold and lcp >= 128:
            decision = RouteDecision(
                route="prefix_cache",
                prefix_match_tokens=lcp,
                prefix_match_fraction=prefix_frac,
                bank_hit_fraction=bank_hit_fraction,
                reason=f"prefix_hit={prefix_frac:.1%}>={self.prefix_hit_threshold:.0%}",
            )
        elif n >= self.min_redknot_tokens and bank_hit_fraction >= self.min_bank_hit_fraction:
            decision = RouteDecision(
                route="redknot",
                prefix_match_tokens=lcp,
                prefix_match_fraction=prefix_frac,
                bank_hit_fraction=bank_hit_fraction,
                reason=(
                    f"low_prefix={prefix_frac:.1%}, warm_bank={bank_hit_fraction:.1%}"
                    f">={self.min_bank_hit_fraction:.0%}"
                ),
            )
        else:
            decision = RouteDecision(
                route="full_compact",
                prefix_match_tokens=lcp,
                prefix_match_fraction=prefix_frac,
                bank_hit_fraction=bank_hit_fraction,
                reason=(
                    f"short_or_cold(len={n}, bank_hit={bank_hit_fraction:.1%})"
                ),
            )

        self.stats.record(decision)
        return decision
