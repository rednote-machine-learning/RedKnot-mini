"""Pure-question decoupled scoring, Hot/Warm hybrid masking, and progressive selection.

Pure Python + NumPy (zero framework imports). Supports:
- ``token``, ``block64``, ``block128``, and ``chunk`` granularities;
- Hybrid Hot/Warm prompts where ``temperature == "hot"`` or ``pinned_online == True``
  spans are forced 100% online while ``warm`` spans undergo sparse selection;
- Exact 0-row-difference matched budgeting for rigorous ablations;
- Anchor attention concentration & normalized Shannon entropy metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import ContextSpan

# Backwards-compatible alias
DocumentSpan = ContextSpan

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
class SelectionConfig:
    """Configuration for non-prefix sparse row selection & ablations."""

    method: str = "progressive12"
    stage1_fraction: Optional[float] = None
    final_fraction: Optional[float] = None
    head_width: Optional[int] = None  # None -> adaptive (64 <96K, 128 >=96K)
    tail_width: Optional[int] = None  # None -> 128 (or capped under short_chunk_guard)
    last_tail_width: int = 128
    short_chunk_guard: bool = True
    window: Tuple[int, int] = (0, 0)
    granularity: str = "token"  # "token" | "block64" | "block128" | "chunk"
    block_size: int = 64
    random_seed: int = 42
    target_body_rows: Optional[int] = None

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
    """Compute ``(head_width, tail_width)`` for one Warm-banked document span."""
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
            tail = 0

    head = min(max(0, head), doc_len)
    tail = min(max(0, tail), max(0, doc_len - head))
    return head, tail


def build_region_masks(
    seq_len: int,
    documents: Sequence[ContextSpan],
    cfg: SelectionConfig,
    *,
    available_bank_ids: Optional[set[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks ``(body_mask, fixed_body_mask, non_doc_mask)`` of shape ``(seq_len,)``.

    Hybrid Hot/Warm separation rule:
    - Warm-banked spans (``doc.is_warm_reusable`` and present in ``available_bank_ids``
      when provided) belong to ``body_mask`` and get boundary-only ``fixed_body_mask``.
    - Hot / dirty / pinned-online / unbanked spans are treated as mandatory online
      regions in ``non_doc_mask`` so 100% of their rows execute online with zero
      offline bank dependency and zero stale cache reads!
    """
    body = np.zeros(seq_len, dtype=bool)
    fixed = np.zeros(seq_len, dtype=bool)
    prev_end = 0
    warm_docs: List[ContextSpan] = []

    for doc in documents:
        if not (prev_end <= doc.start < doc.end <= seq_len):
            raise ValueError(
                f"Invalid/overlapping span [{doc.start}, {doc.end}) for seq_len={seq_len}"
            )
        prev_end = doc.end
        is_warm = doc.is_warm_reusable and (
            available_bank_ids is None or doc.doc_id in available_bank_ids
        )
        if is_warm:
            warm_docs.append(doc)

    n_warm = len(warm_docs)
    for j, doc in enumerate(warm_docs):
        body[doc.start : doc.end] = True
        head_w, tail_w = resolve_boundary_widths(
            seq_len=seq_len,
            doc_len=doc.length,
            is_last_doc=(j == n_warm - 1),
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
    documents: Sequence[ContextSpan],
    window: Tuple[int, int],
) -> np.ndarray:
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
        windows = np.lib.stride_tricks.sliding_window_view(padded, k)
        out[doc.start : doc.end] = np.max(windows, axis=-1)
    return out


def make_random_scores(seq_len: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(seq_len, dtype=np.float32)


def select_active_positions(
    *,
    seq_len: int,
    documents: Sequence[ContextSpan],
    scores: Optional[np.ndarray],
    fraction: float,
    cfg: SelectionConfig,
    previous_positions: Optional[np.ndarray] = None,
    target_body_rows: Optional[int] = None,
    available_bank_ids: Optional[set[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically select sorted active token indices for a sparse stage.

    Always keeps all ``non_doc`` tokens (system prefix, tools, user question), all
    Hot / unbanked spans, Warm mandatory boundaries, and the final token ``seq_len - 1``.
    """
    body, fixed, non_doc = build_region_masks(
        seq_len, documents, cfg, available_bank_ids=available_bank_ids
    )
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
                    if not np.any(body[doc.start : doc.end]):
                        continue
                    for b_start in range(doc.start, doc.end, bs):
                        b_end = min(doc.end, b_start + bs)
                        idx = np.arange(b_start, b_end, dtype=np.int32)
                        idx = idx[body[idx] & ~active_mask[idx]]
                        if len(idx) == 0:
                            continue
                        blocks.append((float(np.max(eff[idx])), idx))
                blocks.sort(key=lambda item: (-item[0], int(item[1][0])))
                picked = 0
                for _, idx in blocks:
                    if picked >= take_n:
                        break
                    if target_body_rows is not None and picked + len(idx) > take_n:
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
                    if not np.any(body[doc.start : doc.end]):
                        continue
                    idx = np.arange(doc.start, doc.end, dtype=np.int32)
                    idx = idx[body[idx] & ~active_mask[idx]]
                    if len(idx) == 0:
                        continue
                    seg_sc = eff[idx]
                    k_top = min(8, len(seg_sc))
                    top_vals = np.partition(seg_sc, -k_top)[-k_top:]
                    chunks.append((float(np.mean(top_vals)), idx))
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
    documents: Sequence[ContextSpan],
    *,
    top_fraction: float = 0.12,
) -> Dict[str, float]:
    """Measure anchor-layer attention concentration to drive adaptive sparse budgeting."""
    warm_docs = [d for d in documents if d.is_warm_reusable]
    target_docs = warm_docs if warm_docs else list(documents)
    if not target_docs or len(scores) == 0:
        return {"top12_mass": 1.0, "normalized_entropy": 0.0, "top1_chunk_share": 1.0}

    body_segs = []
    chunk_masses = []
    for doc in target_docs:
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
    documents: Sequence[ContextSpan],
    *,
    query_start: Optional[int] = None,
    query_end: Optional[int] = None,
) -> np.ndarray:
    """Return strict post-document pure-question token indices (never document tails)."""
    if not documents:
        start = max(0, seq_len - 32) if query_start is None else query_start
        end = seq_len if query_end is None else min(seq_len, query_end)
        return np.arange(start, end, dtype=np.int32)
    start = documents[-1].end if query_start is None else query_start
    end = seq_len if query_end is None else min(seq_len, query_end)
    if start >= end:
        start = max(0, seq_len - 1)
        end = seq_len
    return np.arange(start, end, dtype=np.int32)
