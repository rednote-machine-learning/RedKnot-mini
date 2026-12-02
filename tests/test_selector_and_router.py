"""Tests for short-chunk guard, pure-question selection, Prefix-First router, and Thinking guard."""
from __future__ import annotations

import numpy as np

from redknot_mini.core.router import PrefixFirstRouter
from redknot_mini.core.selector import (
    DocumentSpan,
    SelectionConfig,
    build_region_masks,
    default_question_positions,
    select_active_positions,
)
from redknot_mini.core.thinking import OnlineRuminationGuard, classify_trajectory


def test_short_chunk_guard_prevents_note_budget_starvation():
    # 20 short notes x 1000 tokens each = 20,000 body tokens
    spans = [DocumentSpan(doc_id=f"n{i}", start=10 + i * 1000, end=10 + (i + 1) * 1000) for i in range(20)]
    seq_len = 20050

    cfg_naive = SelectionConfig(method="progressive12", short_chunk_guard=False)
    body, fixed_naive, _ = build_region_masks(seq_len, spans, cfg_naive)
    # Without short_chunk_guard, 20 x (64+128) = 3,840 fixed tokens = 19.2% > 12% budget!
    assert fixed_naive.sum() / body.sum() > 0.18

    cfg_guarded = SelectionConfig(method="progressive12", short_chunk_guard=True)
    body, fixed_guarded, _ = build_region_masks(seq_len, spans, cfg_guarded)
    # With short_chunk_guard, fixed tax drops below 4%, preserving >8% budget for query selection!
    assert fixed_guarded.sum() / body.sum() < 0.05


def test_pure_question_excludes_document_tails():
    spans = [DocumentSpan("d0", 10, 510), DocumentSpan("d1", 520, 1020)]
    q_pos = default_question_positions(1060, spans)
    assert int(q_pos[0]) == 1020 and int(q_pos[-1]) == 1059
    assert all(p >= 1020 for p in q_pos)


def test_prefix_first_router_boundary():
    router = PrefixFirstRouter(prefix_hit_threshold=0.50, min_bank_hit_fraction=0.35, min_redknot_tokens=2048)
    doc_a = list(range(100, 2100))
    doc_b = list(range(3000, 5000))
    q1 = [1, 2, 3] + doc_a + doc_b + [9, 10]
    router.update_warm_prefix(q1)

    # Same prefix + new question -> lossless Prefix Cache!
    q2 = [1, 2, 3] + doc_a + doc_b + [11, 12, 13]
    d2 = router.decide(q2, has_warm_prefix_cache=True, bank_hit_fraction=0.95)
    assert d2.route == "prefix_cache"
    assert d2.prefix_match_fraction > 0.99

    # Reordered documents (B before A) -> 0% prefix hit -> RedKnot-Anchor!
    q3 = [1, 2, 3] + doc_b + doc_a + [11, 12, 13]
    d3 = router.decide(q3, has_warm_prefix_cache=True, bank_hit_fraction=0.95)
    assert d3.route == "redknot"
    assert d3.prefix_match_fraction < 0.01

    # Cold low bank hit (< 35%) -> full_compact fallback!
    d4 = router.decide(q3, has_warm_prefix_cache=True, bank_hit_fraction=0.20)
    assert d4.route == "full_compact"


def test_thinking_anti_rumination_guard_detects_periodic_and_semantic_loops():
    guard = OnlineRuminationGuard(
        enabled=True,
        thought_start_ids=(100,),
        thought_end_ids=(101,),
        min_thought_tokens=32,
        check_interval=8,
    )
    guard.reset(start_in_thought=False)
    guard.observe(100, 0)  # enter thought

    # Inject a 12-token repeating periodic loop
    pattern = list(range(200, 212))
    stream = list(range(300, 324)) + pattern * 4
    triggered = None
    for step, tok in enumerate(stream, start=1):
        ev = guard.observe(tok, step)
        if ev is not None:
            triggered = ev
            break
    assert triggered is not None
    assert triggered.kind == "exact_periodic"
    assert triggered.period == 12

    # Offline taxonomy test
    rep = classify_trajectory(stream, thought_end_ids=(101,))
    assert rep.category == "exact_periodic" and not rep.thought_closed
    rep_closed = classify_trajectory(stream[:20] + [101, 500, 501], thought_end_ids=(101,))
    assert rep_closed.category == "closed" and rep_closed.thought_closed
