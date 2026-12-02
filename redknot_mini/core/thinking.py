"""Zero-training Thinking-mode anti-rumination guard and step budget (Pure Python)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class RuminationEvent:
    triggered_at_step: int
    kind: str  # "exact_periodic" | "ngram_rumination" | "thought_step_budget"
    period: int

    @property
    def reason(self) -> str:
        return self.kind


@dataclass(frozen=True)
class TrajectoryReport:
    category: str  # "closed" | "exact_periodic" | "ngram_rumination" | "unclosed"
    total_tokens: int
    thought_tokens: int
    thought_closed: bool
    repeated_ngram_hits: int
    period: Optional[int] = None


def _detect_periodic_tail(buf: Sequence[int], *, max_period: int = 24, repeats: int = 3) -> Optional[int]:
    n = len(buf)
    for period in range(2, max_period + 1):
        span = period * repeats
        if n < span:
            break
        pat = tuple(buf[-period:])
        if all(
            tuple(buf[-period * (k + 1) : -period * k]) == pat
            for k in range(1, repeats)
        ):
            return period
    return None


class OnlineRuminationGuard:
    """Zero-training online detector for Thinking-mode rumination loops + Agent step budget."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        thought_start_ids: Sequence[int] = (),
        thought_end_ids: Sequence[int] = (),
        ngram_size: int = 10,
        ngram_repeat_threshold: int = 3,
        max_period: int = 24,
        period_repeats: int = 3,
        min_thought_tokens: int = 96,
        check_interval: int = 1,
        max_thought_tokens: Optional[int] = None,
    ):
        self.enabled = enabled
        self.thought_start_ids = set(int(x) for x in thought_start_ids)
        self.thought_end_ids = set(int(x) for x in thought_end_ids)
        self.ngram_size = int(ngram_size)
        self.ngram_repeat_threshold = int(ngram_repeat_threshold)
        self.max_period = int(max_period)
        self.period_repeats = int(period_repeats)
        self.min_thought_tokens = int(min_thought_tokens)
        self.check_interval = max(1, int(check_interval))
        self.max_thought_tokens = max_thought_tokens

        self.in_thought = False
        self.thought_tokens_seen = 0
        self.closed_early = False
        self._recent: Deque[int] = deque(maxlen=max_period * period_repeats + 4)
        self._ngram_counts: Dict[Tuple[int, ...], int] = {}

    def reset(self, *, start_in_thought: bool = False) -> None:
        self.in_thought = start_in_thought
        self.thought_tokens_seen = 0
        self.closed_early = False
        self._recent.clear()
        self._ngram_counts.clear()

    def observe(self, token_id: int, step: int) -> Optional[RuminationEvent]:
        if not self.enabled or self.closed_early:
            return None

        tid = int(token_id)
        if tid in self.thought_end_ids and self.in_thought:
            self.in_thought = False
            self._recent.clear()
            self._ngram_counts.clear()
            return None
        if tid in self.thought_start_ids and not self.in_thought:
            self.in_thought = True
            self.thought_tokens_seen = 0
            self._recent.clear()
            self._ngram_counts.clear()
            return None

        if not self.in_thought:
            return None

        self.thought_tokens_seen += 1
        self._recent.append(tid)

        if len(self._recent) >= self.ngram_size:
            ng = tuple(list(self._recent)[-self.ngram_size :])
            self._ngram_counts[ng] = self._ngram_counts.get(ng, 0) + 1

        if (
            self.max_thought_tokens is not None
            and self.thought_tokens_seen >= self.max_thought_tokens
        ):
            self.closed_early = True
            self.in_thought = False
            return RuminationEvent(
                triggered_at_step=step,
                kind="thought_step_budget",
                period=self.max_thought_tokens,
            )

        if self.thought_tokens_seen < self.min_thought_tokens:
            return None
        if self.thought_tokens_seen % self.check_interval != 0:
            return None

        buf = list(self._recent)
        period = _detect_periodic_tail(buf, max_period=self.max_period, repeats=self.period_repeats)
        if period is not None:
            self.closed_early = True
            self.in_thought = False
            return RuminationEvent(
                triggered_at_step=step,
                kind="exact_periodic",
                period=period,
            )

        if len(buf) >= self.ngram_size:
            ng = tuple(buf[-self.ngram_size :])
            if self._ngram_counts.get(ng, 0) >= self.ngram_repeat_threshold:
                self.closed_early = True
                self.in_thought = False
                return RuminationEvent(
                    triggered_at_step=step,
                    kind="ngram_rumination",
                    period=self.ngram_size,
                )

        return None


def classify_trajectory(
    token_ids: Sequence[int],
    *,
    thought_end_ids: Sequence[int] = (),
    ngram_size: int = 10,
    max_period: int = 24,
) -> TrajectoryReport:
    """Offline Thinking-mode trajectory classifier."""
    ends = set(int(x) for x in thought_end_ids)
    seq = [int(t) for t in token_ids]

    close_idx: Optional[int] = None
    for i, tid in enumerate(seq):
        if tid in ends:
            close_idx = i
            break

    thought_closed = close_idx is not None
    thought_slice = seq[:close_idx] if close_idx is not None else seq

    counts: Dict[Tuple[int, ...], int] = {}
    repeat_hits = 0
    for i in range(ngram_size, len(thought_slice) + 1):
        ng = tuple(thought_slice[i - ngram_size : i])
        c = counts.get(ng, 0) + 1
        counts[ng] = c
        if c >= 3:
            repeat_hits += 1

    period = _detect_periodic_tail(thought_slice, max_period=max_period, repeats=3)
    if thought_closed:
        cat = "closed"
    elif period is not None:
        cat = "exact_periodic"
    elif repeat_hits > 0:
        cat = "ngram_rumination"
    else:
        cat = "unclosed"

    return TrajectoryReport(
        category=cat,
        total_tokens=len(seq),
        thought_tokens=len(thought_slice),
        thought_closed=thought_closed,
        repeated_ngram_hits=repeat_hits,
        period=period,
    )
