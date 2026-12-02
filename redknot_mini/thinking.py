"""Zero-training Thinking-mode anti-rumination guard for Gemma-4 reasoning loops.

Directly implements the Phase-0 & Track-A findings from RedKnot-Anchor:
under sparse KV reuse in long-chain Thinking mode, unclosed failures are ~100%
true periodic or semantic rumination loops that start early (t ~ 300-700) and
waste thousands of decode tokens. Detecting loop onset online and injecting the
native thought-closing delimiter recovers both accuracy and end-to-end latency.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class RuminationEvent:
    kind: str  # "exact_periodic" | "semantic_rumination"
    step: int
    period: Optional[int] = None
    ngram_repeat_ratio: Optional[float] = None


@dataclass(frozen=True)
class TrajectoryReport:
    category: str  # "closed" | "exact_periodic" | "semantic_rumination" | "nonrep_cap"
    total_tokens: int
    thought_tokens: int
    thought_closed: bool
    onset_step: Optional[int]
    period: Optional[int]
    tail_10gram_repeat: float


def compute_ngram_repeat_ratio(tokens: Sequence[int], n: int = 10) -> float:
    """Fraction of ``n``-grams in ``tokens`` that repeat an earlier ``n``-gram."""
    total = len(tokens) - n + 1
    if total <= 0:
        return 0.0
    seen = set()
    repeats = 0
    for i in range(total):
        gram = tuple(tokens[i : i + n])
        if gram in seen:
            repeats += 1
        else:
            seen.add(gram)
    return repeats / total


def find_periodic_loop(
    tokens: Sequence[int],
    *,
    min_period: int = 4,
    max_period: int = 180,
    min_repeats: int = 3,
) -> Optional[Tuple[int, int]]:
    """Detect ``>= min_repeats`` consecutive exact repeats of period ``p in [min_period, max_period]``.

    Returns ``(onset_index, period)`` for the earliest detected loop, or ``None``.
    """
    n = len(tokens)
    if n < min_period * min_repeats:
        return None
    positions: dict[Tuple[int, int, int, int], List[int]] = defaultdict(list)
    for i in range(n - 3):
        key = (tokens[i], tokens[i + 1], tokens[i + 2], tokens[i + 3])
        prevs = positions[key]
        for prev in reversed(prevs[-8:]):
            p = i - prev
            if min_period <= p <= max_period and prev + min_repeats * p <= n:
                pat = tokens[prev : prev + p]
                if all(
                    tokens[prev + k * p : prev + (k + 1) * p] == pat
                    for k in range(1, min_repeats)
                ):
                    return prev, p
        prevs.append(i)
    return None


class OnlineRuminationGuard:
    """Streaming online detector for periodic & semantic thinking loops.

    Designed for O(1) amortized cost per decode token so it adds negligible
    overhead during Apple Silicon token-by-token generation.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_period: int = 4,
        max_period: int = 180,
        min_repeats: int = 3,
        window_size: int = 256,
        ngram_size: int = 10,
        semantic_threshold: float = 0.35,
        check_interval: int = 16,
        min_thought_tokens: int = 64,
        thought_start_ids: Sequence[int] = (),
        thought_end_ids: Sequence[int] = (),
    ):
        self.enabled = enabled
        self.min_period = min_period
        self.max_period = max_period
        self.min_repeats = min_repeats
        self.window_size = window_size
        self.ngram_size = ngram_size
        self.semantic_threshold = semantic_threshold
        self.check_interval = check_interval
        self.min_thought_tokens = min_thought_tokens
        self.thought_start_ids = set(thought_start_ids)
        self.thought_end_ids = set(thought_end_ids)

        self.in_thought = False
        self.thought_closed = False
        self.thought_tokens: List[int] = []
        self.triggered_event: Optional[RuminationEvent] = None

    def reset(self, *, start_in_thought: bool = False) -> None:
        self.in_thought = start_in_thought
        self.thought_closed = False
        self.thought_tokens.clear()
        self.triggered_event = None

    def observe(self, token_id: int, step: int) -> Optional[RuminationEvent]:
        """Observe one generated token and return a :class:`RuminationEvent` if trapped."""
        if not self.enabled or self.triggered_event is not None:
            return None

        if token_id in self.thought_start_ids and not self.thought_closed:
            self.in_thought = True
            return None

        if token_id in self.thought_end_ids and self.in_thought:
            self.in_thought = False
            self.thought_closed = True
            return None

        if not self.in_thought:
            return None

        self.thought_tokens.append(token_id)
        t_len = len(self.thought_tokens)
        if t_len < self.min_thought_tokens:
            return None

        # Fast trailing exact periodic check every step for the last 3*max_period tokens
        if t_len % 4 == 0:
            tail = self.thought_tokens[-min(t_len, self.min_repeats * self.max_period + 8) :]
            per = self._check_trailing_periodic(tail)
            if per is not None:
                self.triggered_event = RuminationEvent(
                    kind="exact_periodic",
                    step=step,
                    period=per,
                )
                return self.triggered_event

        # Sliding-window semantic 10-gram check every `check_interval` steps
        if t_len >= self.window_size and t_len % self.check_interval == 0:
            win = self.thought_tokens[-self.window_size :]
            ratio = compute_ngram_repeat_ratio(win, n=self.ngram_size)
            if ratio >= self.semantic_threshold:
                self.triggered_event = RuminationEvent(
                    kind="semantic_rumination",
                    step=step,
                    ngram_repeat_ratio=ratio,
                )
                return self.triggered_event

        return None

    def _check_trailing_periodic(self, tail: Sequence[int]) -> Optional[int]:
        n = len(tail)
        max_p = min(self.max_period, n // self.min_repeats)
        for p in range(self.min_period, max_p + 1):
            base = tail[n - p : n]
            ok = True
            for k in range(2, self.min_repeats + 1):
                if tail[n - k * p : n - (k - 1) * p] != base:
                    ok = False
                    break
            if ok:
                return p
        return None


def classify_trajectory(
    tokens: Sequence[int],
    *,
    thought_end_ids: Sequence[int] = (),
    tail_window: int = 1024,
    slide_window: int = 256,
    ngram_size: int = 10,
) -> TrajectoryReport:
    """Offline forensic loop classification matching ICML Phase-0 taxonomy."""
    end_set = set(thought_end_ids)
    closed_idx = next((i for i, t in enumerate(tokens) if t in end_set), None)
    thought_closed = closed_idx is not None
    thought_slice = tokens[:closed_idx] if thought_closed else tokens
    tail = thought_slice[-min(len(thought_slice), tail_window) :]
    tail_rep = compute_ngram_repeat_ratio(tail, n=ngram_size)

    if thought_closed:
        return TrajectoryReport(
            category="closed",
            total_tokens=len(tokens),
            thought_tokens=len(thought_slice),
            thought_closed=True,
            onset_step=None,
            period=None,
            tail_10gram_repeat=tail_rep,
        )

    per = find_periodic_loop(thought_slice)
    if per is not None:
        return TrajectoryReport(
            category="exact_periodic",
            total_tokens=len(tokens),
            thought_tokens=len(thought_slice),
            thought_closed=False,
            onset_step=per[0],
            period=per[1],
            tail_10gram_repeat=tail_rep,
        )

    onset = None
    if len(thought_slice) >= slide_window:
        for end in range(slide_window, len(thought_slice) + 1, 32):
            if compute_ngram_repeat_ratio(thought_slice[end - slide_window : end], n=ngram_size) >= 0.35:
                onset = end - slide_window
                break

    if tail_rep >= 0.25 or onset is not None:
        return TrajectoryReport(
            category="semantic_rumination",
            total_tokens=len(tokens),
            thought_tokens=len(thought_slice),
            thought_closed=False,
            onset_step=onset,
            period=None,
            tail_10gram_repeat=tail_rep,
        )

    return TrajectoryReport(
        category="nonrep_cap",
        total_tokens=len(tokens),
        thought_tokens=len(thought_slice),
        thought_closed=False,
        onset_step=None,
        period=None,
        tail_10gram_repeat=tail_rep,
    )
