"""Pure-question decoupled scoring and two-stage progressive token selection.

Implements RedKnot-Anchor's query-aware selection alongside strictly matched
baselines (Offline-Only / Zero, Head-Only, Random, CacheBlend-HKVD, OneStage-Query)
with optional exact-row-count matching (0-row-difference parity) and short-chunk
boundary protection for personal notes & code files.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np


METHODS = (
    "full",
    "full_compact",
    "all",
    "offline_only",
    "head_only",
    "random12",
    "hkvd12",
    "onestage12",
    "progressive12",
    "progressive20",
    "progressive30",
)


@dataclass(frozen=True)
class DocumentSpan:
    """Contiguous cacheable document span ``[start, end)`` inside a prompt."""

    doc_id: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SelectionConfig:
    """Configuration for non-prefix sparse row selection & ablations."""

    method: str = "progressive12"
    stage1_fraction: Optional[float] = None
    final_fraction: Optional[float] = None
    head_width: Optional[int] = None  # None -> adaptive (64 <96K, 128 >=96K)
    tail_width: Optional[int] = None  # None -> 128 (or capped under short_chunk_guard)
    last_tail_width: int = 128
    short_chunk_guard: bool = True
    window: Tuple[int, int] = (0, 0)  # (left, right) smoothing in tokens; (0,0) = pure token grid
    granularity: str = "token"  # "token" | "block64" | "block128" | "chunk"
    block_size: int = 64
    random_seed: int = 42
    target_body_rows: Optional[int] = None  # Optional strict 0-row-diff matching override

    def resolved_block_size(self) -> int:
        if self.granularity == "block64":
            return 64
        if self.granularity == "block128":
            return 128
        return max(1, int(self.block_size))

    def resolved_fractions(self) -> Tuple[float, ...]:
        if self.method == "progressive12":
            s1 = 0.09 if self.stage1_fraction is None else self.stage1_fraction
            sf = 0.12 if self.final_fraction is None else self.final_fraction
            return (s1, sf)
        if self.method == "progressive20":
            s1 = 0.12 if self.stage1_fraction is None else self.stage1_fraction
            sf = 0.20 if self.final_fraction is None else self.final_fraction
            return (s1, sf)
        if self.method == "progressive30":
            s1 = 0.18 if self.stage1_fraction is None else self.stage1_fraction
            sf = 0.30 if self.final_fraction is None else self.final_fraction
            return (s1, sf)
        if self.method in ("onestage12", "hkvd12", "random12"):
            sf = 0.12 if self.final_fraction is None else self.final_fraction
            return (sf,)
        if self.method in ("offline_only", "head_only"):
            return (0.0,)
        if self.method in ("all", "full", "full_compact"):
            return (1.0,)
        raise ValueError(f"Unknown selection method: {self.method!r}")


def resolve_boundary_widths(
    seq_len: int,
    doc_len: int,
    is_last_doc: bool,
    cfg: SelectionConfig,
) -> Tuple[int, int]:
    """Compute ``(head_width, tail_width)`` for one document chunk.

    When ``short_chunk_guard`` is enabled and ``head_width``/``tail_width`` are
    not explicitly pinned, short personal notes/files (< 2,048 tokens) cap their
    per-chunk head/tail refresh so fixed seams never starve query selection.
    """
    default_head = 128 if seq_len >= 98304 else 64
    head = default_head if cfg.head_width is None else cfg.head_width

    if is_last_doc:
        tail = cfg.last_tail_width if cfg.tail_width is None else cfg.tail_width
    else:
        tail = 128 if cfg.tail_width is None else cfg.tail_width

    if cfg.short_chunk_guard and doc_len < 2048:
        if cfg.head_width is None:
            head = min(head, max(16, doc_len // 32))
        if cfg.tail_width is None and not is_last_doc:
            # Independent short notes do not need cross-doc SWA tail continuity
            # except right before the trailing user question.
            tail = 0

    head = min(max(0, head), doc_len)
    tail = min(max(0, tail), max(0, doc_len - head))
    return head, tail


def build_region_masks(
    seq_len: int,
    documents: Sequence[DocumentSpan],
    cfg: SelectionConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks ``(body_mask, fixed_body_mask, non_doc_mask)`` of shape ``(seq_len,)``.

    - ``body_mask``: all tokens belonging to cacheable documents.
    - ``fixed_body_mask``: mandatory boundary rows inside documents (chunk heads & tails).
    - ``non_doc_mask``: system prefix, separators, and user question suffix (always online).
    """
    body = np.zeros(seq_len, dtype=bool)
    fixed = np.zeros(seq_len, dtype=bool)
    prev_end = 0
    n_docs = len(documents)
    for j, doc in enumerate(documents):
        if not (prev_end <= doc.start < doc.end <= seq_len):
            raise ValueError(
                f"Invalid/overlapping document span [{doc.start}, {doc.end}) for seq_len={seq_len}"
            )
        prev_end = doc.end
        body[doc.start : doc.end] = True
        head_w, tail_w = resolve_boundary_widths(
            seq_len=seq_len,
            doc_len=doc.length,
            is_last_doc=(j == n_docs - 1),
            cfg=cfg,
        )
        if head_w > 0:
            fixed[doc.start : doc.start + head_w] = True
        if tail_w > 0:
            fixed[doc.end - tail_w : doc.end] = True

    non_doc = ~body
    return body, fixed, non_doc


def _smooth_document_scores(
    scores: np.ndarray,
    documents: Sequence[DocumentSpan],
    window: Tuple[int, int],
) -> np.ndarray:
    """Apply optional within-document asymmetric max-pooling ``(left, right)``."""
    left, right = window
    if left == 0 and right == 0:
        return scores
    out = scores.copy()
    k = left + right + 1
    for doc in documents:
        seg = scores[doc.start : doc.end]
        if len(seg) == 0:
            continue
        padded = np.pad(seg, (left, right), mode="constant", constant_values=-np.inf)
        # Sliding max window of size k
        windows = np.lib.stride_tricks.sliding_window_view(padded, k)
        out[doc.start : doc.end] = np.max(windows, axis=-1)
    return out


def select_active_positions(
    *,
    seq_len: int,
    documents: Sequence[DocumentSpan],
    scores: Optional[np.ndarray],
    fraction: float,
    cfg: SelectionConfig,
    previous_positions: Optional[np.ndarray] = None,
    target_body_rows: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically select sorted active token indices for a sparse stage.

    Returns:
        ``(active_positions, newly_added_positions)`` as sorted ``int32`` arrays.
        Always includes all ``non_doc`` tokens (system prefix + user question) and
        the final token ``seq_len - 1``.
    """
    body, fixed, non_doc = build_region_masks(seq_len, documents, cfg)
    body_count = int(body.sum())

    if cfg.method in ("all", "full", "full_compact"):
        all_pos = np.arange(seq_len, dtype=np.int32)
        if previous_positions is None:
            return all_pos, all_pos
        prev_mask = np.zeros(seq_len, dtype=bool)
        prev_mask[previous_positions] = True
        return all_pos, all_pos[~prev_mask]

    if cfg.method == "offline_only":
        active_mask = non_doc.copy()
        active_mask[-1] = True
        pos = np.flatnonzero(active_mask).astype(np.int32)
        return pos, pos

    if cfg.method == "head_only":
        active_mask = non_doc | fixed
        active_mask[-1] = True
        pos = np.flatnonzero(active_mask).astype(np.int32)
        return pos, pos

    active_mask = non_doc | fixed
    active_mask[-1] = True
    prev_mask = np.zeros(seq_len, dtype=bool)
    if previous_positions is not None:
        prev_mask[previous_positions] = True
        active_mask |= prev_mask

    fixed_body_count = int((active_mask & body).sum())
    if target_body_rows is not None:
        target = max(fixed_body_count, min(body_count, int(target_body_rows)))
    else:
        target = max(fixed_body_count, min(body_count, ceil(fraction * body_count)))

    need = target - int((active_mask & body).sum())
    if need > 0:
        eligible = np.flatnonzero(body & ~active_mask)
        if len(eligible) > 0:
            take_n = min(need, len(eligible))
            if cfg.granularity in ("block64", "block128", "block"):
                bs = cfg.resolved_block_size()
                blocks: List[Tuple[float, np.ndarray]] = []
                eff = scores if scores is not None else make_random_scores(seq_len, seed=cfg.random_seed)
                for doc in documents:
                    for b_start in range(doc.start, doc.end, bs):
                        b_end = min(doc.end, b_start + bs)
                        idx = np.arange(b_start, b_end, dtype=np.int32)
                        idx = idx[~active_mask[idx]]
                        if len(idx) == 0:
                            continue
                        b_score = float(np.max(eff[idx]))
                        blocks.append((b_score, idx))
                # Stable descending by score; earlier block breaks ties
                blocks.sort(key=lambda item: (-item[0], int(item[1][0])))
                picked = 0
                for _, idx in blocks:
                    if picked >= take_n:
                        break
                    if target_body_rows is not None and picked + len(idx) > take_n:
                        # Exact 0-row-diff trim only when explicitly requested
                        rem = take_n - picked
                        active_mask[idx[:rem]] = True
                        picked += rem
                    else:
                        active_mask[idx] = True
                        picked += len(idx)
            elif cfg.granularity == "chunk":
                chunks: List[Tuple[float, np.ndarray]] = []
                eff = scores if scores is not None else make_random_scores(seq_len, seed=cfg.random_seed)
                for doc in documents:
                    idx = np.arange(doc.start, doc.end, dtype=np.int32)
                    idx = idx[~active_mask[idx]]
                    if len(idx) == 0:
                        continue
                    # Top-8 mean balances peak evidence sensitivity and noise resistance
                    seg_sc = eff[idx]
                    k_top = min(8, len(seg_sc))
                    top_vals = np.partition(seg_sc, -k_top)[-k_top:]
                    c_score = float(np.mean(top_vals))
                    chunks.append((c_score, idx))
                chunks.sort(key=lambda item: (-item[0], int(item[1][0])))
                picked = 0
                for _, idx in chunks:
                    if picked >= take_n and picked > 0:
                        break
                    active_mask[idx] = True
                    picked += len(idx)
            elif scores is None:
                rng = np.random.default_rng(cfg.random_seed)
                chosen = rng.choice(eligible, size=take_n, replace=False)
                active_mask[chosen] = True
            else:
                eff_scores = np.where(body & ~active_mask, scores, -np.inf)
                eff_scores = _smooth_document_scores(eff_scores, documents, cfg.window)
                # Stable descending sort; lower token position breaks ties deterministically
                order = np.argsort(-eff_scores[eligible], kind="stable")
                chosen = eligible[order[:take_n]]
                active_mask[chosen] = True

    active = np.flatnonzero(active_mask).astype(np.int32)
    if previous_positions is None:
        added = active
    else:
        added = np.flatnonzero(active_mask & ~prev_mask).astype(np.int32)
    return active, added


def extract_contiguous_spans(positions: np.ndarray) -> List[Tuple[int, int]]:
    """Compress sorted 1-D integer positions into half-open ``[(start, end), ...]`` spans."""
    if len(positions) == 0:
        return []
    pos = np.asarray(positions, dtype=np.int64)
    breaks = np.flatnonzero(np.diff(pos) > 1) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(pos)]))
    return [(int(pos[s]), int(pos[e - 1]) + 1) for s, e in zip(starts, ends)]


def compute_score_concentration(
    scores: np.ndarray,
    documents: Sequence[DocumentSpan],
    *,
    top_fraction: float = 0.12,
) -> dict[str, float]:
    """Measure anchor-layer attention concentration to drive adaptive sparse budgeting.

    Returns:
        - ``top12_mass``: fraction of total body probability mass in the top ``top_fraction`` tokens.
        - ``normalized_entropy``: Shannon entropy normalized to ``[0, 1]`` (0=single needle, 1=uniform).
        - ``top1_chunk_share``: fraction of mass concentrated in the single top document chunk.
    """
    if not documents or len(scores) == 0:
        return {"top12_mass": 1.0, "normalized_entropy": 0.0, "top1_chunk_share": 1.0}

    body_segs = []
    chunk_masses = []
    for doc in documents:
        seg = np.asarray(scores[doc.start : doc.end], dtype=np.float64)
        seg = np.where(np.isfinite(seg), np.maximum(seg, 0.0), 0.0)
        body_segs.append(seg)
        chunk_masses.append(float(seg.sum()))

    vals = np.concatenate(body_segs) if body_segs else np.zeros(0, dtype=np.float64)
    n = len(vals)
    total = float(vals.sum())
    if n <= 1 or total <= 1e-12:
        return {"top12_mass": 0.0, "normalized_entropy": 1.0, "top1_chunk_share": 0.0}

    p = vals / total
    k = max(1, min(n, ceil(top_fraction * n)))
    top_mass = float(np.partition(p, -k)[-k:].sum())

    nz = p[p > 0.0]
    entropy = float(-np.sum(nz * np.log(nz)))
    norm_entropy = float(entropy / np.log(n)) if n > 1 else 0.0
    top1_chunk = max(chunk_masses) / total if chunk_masses else 0.0
    return {
        "top12_mass": round(top_mass, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "top1_chunk_share": round(top1_chunk, 4),
    }


def default_question_positions(
    seq_len: int,
    documents: Sequence[DocumentSpan],
    *,
    query_start: Optional[int] = None,
    query_end: Optional[int] = None,
) -> np.ndarray:
    """Return strict post-document pure-question token indices (never document tails).

    If ``query_start`` is not provided, uses all tokens strictly after the last
    cacheable document ``[documents[-1].end, seq_len)``.
    """
    if not documents:
        lo = 0 if query_start is None else max(0, query_start)
        hi = seq_len if query_end is None else min(seq_len, query_end)
        return np.arange(lo, hi, dtype=np.int32)

    last_doc_end = max(d.end for d in documents)
    lo = last_doc_end if query_start is None else max(last_doc_end, query_start)
    hi = seq_len if query_end is None else min(seq_len, query_end)
    if hi <= lo:
        # Fallback to final token if prompt ended immediately after last document
        return np.array([seq_len - 1], dtype=np.int32)
    return np.arange(lo, hi, dtype=np.int32)


def make_random_scores(seq_len: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(seq_len, dtype=np.float32)
