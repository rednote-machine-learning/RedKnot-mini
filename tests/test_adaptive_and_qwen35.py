"""Unit tests for block64/chunk selection, AdaptivePlanner, and Qwen3.8 Gated DeltaNet affine engine."""
from __future__ import annotations

import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.qwen3_5 import GatedDeltaNet, TextModel as Qwen35TextModel, TextModelArgs as Qwen35Args

from redknot_mini.backends.mlx.bank_io import BankStore
from redknot_mini.backends.mlx.gemma4_exec import RedKnotEngine
from redknot_mini.backends.mlx.qwen35_exec import (
    Qwen35RedKnotEngine,
    capture_qwen35_bank,
    compose_deltanet_state,
    compute_chunk_affine_operator,
    load_qwen35_bank,
    save_qwen35_bank,
)
from redknot_mini.core.contracts import HardwareProfile
from redknot_mini.core.planner import AdaptivePlanner
from redknot_mini.core.selector import (
    DocumentSpan,
    SelectionConfig,
    compute_score_concentration,
    extract_contiguous_spans,
    select_active_positions,
)
from redknot_mini.models.qwen3_5 import inspect_qwen35_topology


def test_block64_and_chunk_selection_and_span_compression():
    docs = [DocumentSpan(f"d{i}", 16 + i * 256, 16 + (i + 1) * 256) for i in range(8)]
    n = docs[-1].end + 32
    rng = np.random.default_rng(7)
    scores = rng.uniform(0.0, 0.01, size=n).astype(np.float32)
    # Plant two sharp needles in doc 2 and doc 6
    scores[docs[2].start + 100] = 5.0
    scores[docs[6].start + 150] = 4.0

    cfg_tok = SelectionConfig(method="onestage12", granularity="token", head_width=16, tail_width=16, last_tail_width=16, short_chunk_guard=False)
    cfg_blk = SelectionConfig(method="onestage12", granularity="block64", head_width=16, tail_width=16, last_tail_width=16, short_chunk_guard=False)
    cfg_chk = SelectionConfig(method="onestage12", final_fraction=0.25, granularity="chunk", head_width=0, tail_width=0, last_tail_width=0)

    pos_tok, _ = select_active_positions(seq_len=n, documents=docs, scores=scores, fraction=0.25, cfg=cfg_tok)
    pos_blk, _ = select_active_positions(seq_len=n, documents=docs, scores=scores, fraction=0.25, cfg=cfg_blk, target_body_rows=int(sum(d.start <= p < d.end for d in docs for p in pos_tok)))
    pos_chk, _ = select_active_positions(seq_len=n, documents=docs, scores=scores, fraction=0.25, cfg=cfg_chk)

    # Both needles MUST be selected by block64 and chunk modes!
    assert (docs[2].start + 100) in set(pos_blk.tolist())
    assert (docs[6].start + 150) in set(pos_blk.tolist())
    assert (docs[2].start + 100) in set(pos_chk.tolist())
    assert (docs[6].start + 150) in set(pos_chk.tolist())

    # Contiguous block64 compresses span count dramatically vs scattered token selection
    spans_tok = extract_contiguous_spans(pos_tok)
    spans_blk = extract_contiguous_spans(pos_blk)
    spans_chk = extract_contiguous_spans(pos_chk)
    assert len(spans_blk) < len(spans_tok), f"Expected fewer spans in block64 ({len(spans_blk)}) vs token ({len(spans_tok)})"
    # Chunk mode picks exactly 2 whole chunks + prefix + suffix (at most 4 spans!)
    assert len(spans_chk) <= 4
    # Exact 0-row-diff match when target_body_rows is pinned
    body_tok = sum(d.start <= p < d.end for d in docs for p in pos_tok)
    body_blk = sum(d.start <= p < d.end for d in docs for p in pos_blk)
    assert body_tok == body_blk


def test_adaptive_planner_entropy_and_routing():
    hw = HardwareProfile(
        device_family="apple_silicon",
        device_name="Test M3 Pro",
        total_memory_gb=18.0,
        transport_mode="unified_mmap",
        recommended_chunk_size=1024,
        cache_limit_gb=1.5,
        prefer_contiguous_blocks=True,
    )
    planner = AdaptivePlanner(hardware=hw, min_sparse_tokens=2048)
    docs = [DocumentSpan(f"d{i}", 32 + i * 512, 32 + (i + 1) * 512) for i in range(8)]
    n = docs[-1].end + 32
    prompt = list(range(n))

    # 1. Non-prefix Gemma-4 -> block64 progressive12
    plan_g = planner.plan_initial(
        prompt, model_family="gemma4", documents=docs, bank_hit_fraction=0.95, has_kv_sharing=True
    )
    assert plan_g.route == "redknot"
    assert plan_g.selection_cfg.granularity == "block64"

    # Sharp needle scores -> stays tight 12%
    sharp = np.full(n, 1e-5, dtype=np.float32)
    sharp[docs[3].start + 100 : docs[3].start + 120] = 1.0
    plan_sharp = planner.adapt_budget_from_anchor(
        plan_g, anchor_scores=sharp, documents=docs, prompt_tokens=n, has_kv_sharing=True
    )
    assert plan_sharp.selection_cfg.method == "progressive12"
    assert plan_sharp.concentration["top12_mass"] > 0.90

    # Flat summarization scores on <=16K KV-shared model -> auto-upgrades to lossless full_compact ("all")
    flat = np.ones(n, dtype=np.float32) / float(n)
    plan_flat = planner.adapt_budget_from_anchor(
        plan_g, anchor_scores=flat, documents=docs, prompt_tokens=n, has_kv_sharing=True
    )
    assert plan_flat.selection_cfg.method == "all"

    # Flat summarization scores on >16K -> upgrades to wide progressive30
    plan_flat_long = planner.adapt_budget_from_anchor(
        plan_g, anchor_scores=flat, documents=docs, prompt_tokens=32768, has_kv_sharing=True
    )
    assert plan_flat_long.selection_cfg.method == "progressive30"

    # 2. Qwen3.8 / Qwen3.5 -> chunk-level affine strategy
    plan_q = planner.plan_initial(
        prompt, model_family="qwen3_5", documents=docs, bank_hit_fraction=0.95, has_kv_sharing=False
    )
    assert plan_q.route == "redknot"
    assert plan_q.selection_cfg.granularity == "chunk"
    plan_q_broad = planner.adapt_budget_from_anchor(
        plan_q, anchor_scores=flat, documents=docs, prompt_tokens=32768, has_kv_sharing=False
    )
    assert plan_q_broad.selection_cfg.final_fraction == 0.50


def test_gemma4_block64_redknot_parity_and_execution(tiny_e4b_model):
    model, tok = tiny_e4b_model
    engine = RedKnotEngine(model, tok, model_id="tiny-e4b", chunk_size=32)

    prefix = [3, 18, 19, 20]
    doc_a = list(range(30, 94))   # 64 tok
    doc_b = list(range(100, 164)) # 64 tok
    suffix = [21, 22, 23, 24, 25, 26]
    ids = prefix + doc_a + doc_b + suffix
    spans = [
        DocumentSpan("A", len(prefix), len(prefix) + len(doc_a)),
        DocumentSpan("B", len(prefix) + len(doc_a), len(prefix) + len(doc_a) + len(doc_b)),
    ]

    with tempfile.TemporaryDirectory() as td:
        store = BankStore(td, model_id="tiny-e4b", topology=engine.topology, swa_bits=4, global_bits=16)
        b_a, _ = store.get_or_build(model, doc_a, chunk_size=32)
        b_b, _ = store.get_or_build(model, doc_b, chunk_size=32)
        bank_map = {"A": b_a, "B": b_b}

        cfg_blk = SelectionConfig(
            method="progressive12",
            granularity="block64",
            block_size=16,
            stage1_fraction=0.25,
            final_fraction=0.50,
            head_width=8,
            tail_width=8,
            last_tail_width=8,
            short_chunk_guard=False,
        )
        l_on, c_on, st_on = engine.prefill_redknot(ids, spans, bank_map, selection_cfg=cfg_blk, minimal_cone=True)
        l_off, _, _ = engine.prefill_redknot(ids, spans, bank_map, selection_cfg=cfg_blk, minimal_cone=False)
        mx.eval(l_on, l_off)
        assert float(mx.max(mx.abs(l_on - l_off)).item()) < 1e-4
        assert st_on.final_body_rows < len(doc_a) + len(doc_b)


def test_deltanet_exact_affine_composition_math():
    """MATHEMATICAL PROOF: S_in @ M_d + B_d == gated_delta_update(chunk, state=S_in)."""
    mx.random.seed(123)
    args = Qwen35Args(
        model_type="qwen3_5_text",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        vocab_size=256,
        full_attention_interval=4,
        partial_rotary_factor=0.25,
    )
    gdn = GatedDeltaNet(args)
    mx.eval(gdn.parameters())

    # Random chunk inputs & arbitrary non-zero incoming recurrent state S_in
    chunk_x = mx.random.normal((1, 48, 128)).astype(mx.float32)
    s_in = mx.random.normal((1, 4, 32, 32)).astype(mx.float32) * 0.5
    mx.eval(chunk_x, s_in)

    # 1. Exact offline affine operator extraction (zero custom shaders!)
    _, summary = compute_chunk_affine_operator(gdn, chunk_x, state_bits=16, prune_eps=0.0)
    s_composed = compose_deltanet_state(s_in, summary, dtype=mx.float32)

    # 2. Ground truth: run native gated_delta_update directly starting from s_in (with zero conv_state)
    qkv = gdn.in_proj_qkv(chunk_x)
    b = gdn.in_proj_b(chunk_x)
    a = gdn.in_proj_a(chunk_x)
    conv_zero = mx.zeros((1, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=chunk_x.dtype)
    conv_out = mx.nn.silu(gdn.conv1d(mx.concatenate([conv_zero, qkv], axis=1))) if hasattr(mx, "nn") else (
        gdn.conv1d(mx.concatenate([conv_zero, qkv], axis=1))
    )
    # Use mlx.nn.silu properly
    import mlx.nn as nn
    conv_out = nn.silu(gdn.conv1d(mx.concatenate([conv_zero, qkv], axis=1)))
    q, k, v = [
        t.reshape(1, 48, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
        )
    ]
    q, k = normalize_qk(q, k, inv_scale=gdn.head_k_dim**-0.5, eps=1e-6)
    _, s_ref = gated_delta_update(q, k, v, a, b, gdn.A_log, gdn.dt_bias, state=s_in, mask=None, use_kernel=True)
    mx.eval(s_composed, s_ref)

    max_err = float(mx.max(mx.abs(s_composed - s_ref)).item())
    assert max_err < 1e-4, f"DeltaNet affine composition S_in @ M_d + B_d mismatch: {max_err}"

    # Verify fast-decay head pruning works cleanly when A_log is large
    gdn.A_log = mx.array([4.0, 4.0, -3.0, -3.0], dtype=mx.float32)  # heads 0,1 decay fast; 2,3 persist
    _, summary_pruned = compute_chunk_affine_operator(gdn, chunk_x, state_bits=16, prune_eps=1e-3)
    assert summary_pruned.pruned_fraction >= 0.45, f"Expected fast-decay heads pruned, got {summary_pruned.active_heads}"


def test_qwen35_end_to_end_bank_roundtrip_and_parity():
    """End-to-end tiny Qwen3.8/3.5 (8L: 6 GatedDeltaNet + 2 FullAttn) bank + affine engine test."""
    mx.random.seed(99)
    args = Qwen35Args(
        model_type="qwen3_5_text",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        vocab_size=256,
        full_attention_interval=4,  # L3 and L7 are Full Attention; L0,1,2,4,5,6 are GatedDeltaNet!
        partial_rotary_factor=0.25,
    )
    model = Qwen35TextModel(args)
    mx.eval(model.parameters())

    topo = inspect_qwen35_topology(model)
    assert topo.full_attention_layers == (3, 7)
    assert topo.linear_layers == (0, 1, 2, 4, 5, 6)
    assert topo.default_anchor_layer == 3

    engine = Qwen35RedKnotEngine(model, tokenizer=None, model_id="tiny-qwen3.8", chunk_size=32)

    prefix = [5, 6, 7, 8]
    doc_a = list(range(20, 52))   # 32 tok
    doc_b = list(range(60, 92))   # 32 tok
    suffix = [10, 11, 12, 13]
    ids = prefix + doc_a + doc_b + suffix
    spans = [
        DocumentSpan("A", len(prefix), len(prefix) + len(doc_a)),
        DocumentSpan("B", len(prefix) + len(doc_a), len(prefix) + len(doc_a) + len(doc_b)),
    ]

    with tempfile.TemporaryDirectory() as td:
        b_a, _ = capture_qwen35_bank(model, doc_a, full_bits=16, state_bits=16, group_size=32)
        b_b, _ = capture_qwen35_bank(model, doc_b, full_bits=16, state_bits=16, group_size=32)
        p_a = Path(td) / "a.safetensors"
        save_qwen35_bank(b_a, p_a)
        b_a_loaded, _ = load_qwen35_bank(p_a)
        bank_map = {"A": b_a_loaded, "B": b_b}

        # 1. RedKnot(method='all') MUST match Stock Full bit-closely AND decode identically!
        l_full, c_full, st_full = engine.prefill_full_native(ids)
        l_all, c_all, st_all = engine.prefill_redknot(
            ids, spans, bank_map, selection_cfg=SelectionConfig(method="all")
        )
        mx.eval(l_full, l_all)
        diff = float(mx.max(mx.abs(l_full - l_all)).item())
        assert diff < 1e-3, f"Qwen3.5 RedKnot(all) vs Full mismatch: {diff}"

        # Multi-step native mlx-lm decode parity check
        t_full, t_all = [], []
        lf, la = l_full, l_all
        for _ in range(4):
            tf = int(mx.argmax(lf).item())
            ta = int(mx.argmax(la).item())
            t_full.append(tf)
            t_all.append(ta)
            lf = model(mx.array([[tf]], dtype=mx.int32), cache=c_full)[0, -1, :]
            la = model(mx.array([[ta]], dtype=mx.int32), cache=c_all)[0, -1, :]
            mx.eval(lf, la)
        assert t_full == t_all, f"Qwen3.5 decode parity mismatch: {t_full} vs {t_all}"

        # 2. Chunk-select (skipping 50% of chunks via O(1) affine compose) skips half the body rows
        cfg_chunk = SelectionConfig(
            method="onestage12",
            final_fraction=0.50,
            granularity="chunk",
            head_width=0,
            tail_width=0,
            last_tail_width=0,
        )
        l_sp, c_sp, st_sp = engine.prefill_redknot(ids, spans, bank_map, selection_cfg=cfg_chunk)
        mx.eval(l_sp)
        assert st_sp.final_body_rows == len(doc_a)  # exactly 1 of 2 chunks refreshed online!
        assert st_sp.total_layer_rows < st_full.total_layer_rows
        # Verify clean handoff into stock mlx-lm autoregressive decode step
        next_tok = int(mx.argmax(l_sp).item())
        l_next = model(mx.array([[next_tok]], dtype=mx.int32), cache=c_sp)[0, -1, :]
        mx.eval(l_next)
        assert bool(mx.all(mx.isfinite(l_next)).item())
