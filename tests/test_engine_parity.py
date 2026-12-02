"""End-to-end parity & correctness tests for RedKnotEngine on E4B (KV-shared+PLE) and 26B (MoE+K=V)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from redknot_mini.backends.mlx.bank_io import BankStore, capture_document_bank, load_bank, save_bank
from redknot_mini.backends.mlx.gemma4_exec import RedKnotEngine
from redknot_mini.core.selector import DocumentSpan, SelectionConfig
from redknot_mini.models.gemma4 import inspect_topology


def test_e4b_full_tail_compact_bit_exact_and_decode_parity(tiny_e4b_model):
    model, tok = tiny_e4b_model
    topo = inspect_topology(model)
    assert topo.num_hidden_layers == 12
    assert topo.num_kv_shared_layers == 4
    assert topo.first_kv_shared_layer == 8
    assert topo.default_anchor_layer == 3
    assert topo.default_relay_layer == 7
    assert topo.has_per_layer_inputs is True

    engine = RedKnotEngine(model, tok, model_id="tiny-e4b", chunk_size=32)
    ids = list(range(20, 116))  # 96 tokens > sliding_window(16) and > chunk_size(32)

    logits_full, cache_full, st_full = engine.prefill_full_native(ids)
    logits_cmp, cache_cmp, st_cmp = engine.prefill_full_tail_compact(ids)
    mx.eval(logits_full, logits_cmp)

    max_diff = float(mx.max(mx.abs(logits_full - logits_cmp)).item())
    assert max_diff < 1e-4, f"Full vs Full+TailCompact logits drift: {max_diff}"
    assert st_cmp.tail_layer_rows == topo.num_kv_shared_layers  # Strictly 1 row per shared tail layer!
    assert st_cmp.total_layer_rows < st_full.total_layer_rows

    # Multi-step greedy decode parity after cache handoff
    out_full, _, _, _ = engine.decode(logits_full, cache_full, max_tokens=10, anti_rumination=False)
    out_cmp, _, _, _ = engine.decode(logits_cmp, cache_cmp, max_tokens=10, anti_rumination=False)
    assert out_full == out_cmp, f"Decode divergence: {out_full} vs {out_cmp}"


def test_e4b_redknot_all_rows_matches_full_and_bank_roundtrip(tiny_e4b_model):
    model, tok = tiny_e4b_model
    engine = RedKnotEngine(model, tok, model_id="tiny-e4b", chunk_size=32)

    prefix = [3, 18, 19, 20]
    doc_a = list(range(30, 62))   # 32 tok
    doc_b = list(range(70, 102))  # 32 tok
    suffix = [21, 22, 23, 24, 25, 26]
    ids = prefix + doc_a + doc_b + suffix
    spans = [
        DocumentSpan(doc_id="A", start=len(prefix), end=len(prefix) + len(doc_a)),
        DocumentSpan(doc_id="B", start=len(prefix) + len(doc_a), end=len(prefix) + len(doc_a) + len(doc_b)),
    ]

    # Capture compact banks (Early-Exit at L7, skipping L8..L11!) and roundtrip via safetensors
    with tempfile.TemporaryDirectory() as td:
        store = BankStore(td, model_id="tiny-e4b", topology=engine.topology, swa_bits=4, global_bits=16)
        bank_a, info_a = store.get_or_build(model, doc_a, chunk_size=32)
        bank_b, info_b = store.get_or_build(model, doc_b, chunk_size=32)
        assert not info_a["hit"] and not info_b["hit"]
        # Reload from SSD via zero-copy mmap
        store.clear_ram_cache()
        bank_a_loaded, _, in_ram = store.get(info_a["bank_key"])
        assert not in_ram
        assert bank_a_loaded.num_tokens == len(doc_a)
        assert all(layer < engine.topology.first_kv_shared_layer for layer, _ in bank_a_loaded.tensors)
        assert all(layer > engine.topology.default_anchor_layer for layer, _ in bank_a_loaded.tensors)

        bank_map = {"A": bank_a_loaded, "B": bank_b}

        # 1. RedKnot method='all' (100% online rows) MUST match Stock Full bit-closely!
        logits_full, cache_full, _ = engine.prefill_full_native(ids)
        logits_all, cache_all, st_all = engine.prefill_redknot(
            ids, spans, bank_map, selection_cfg=SelectionConfig(method="all"), minimal_cone=True
        )
        mx.eval(logits_full, logits_all)
        diff_all = float(mx.max(mx.abs(logits_full - logits_all)).item())
        assert diff_all < 1e-4, f"RedKnot(all) vs Full mismatch: {diff_all}"

        out_full, _, _, _ = engine.decode(logits_full, cache_full, max_tokens=6, anti_rumination=False)
        out_all, _, _, _ = engine.decode(logits_all, cache_all, max_tokens=6, anti_rumination=False)
        assert out_full == out_all

        # 2. MinimalCone=True vs MinimalCone=False MUST produce identical logits on sparse methods!
        cfg_prog = SelectionConfig(
            method="progressive12",
            stage1_fraction=0.25,
            final_fraction=0.50,
            head_width=4,
            tail_width=4,
            last_tail_width=4,
            short_chunk_guard=False,
        )
        # Use anchor=3, relay=7 -> actually relay=7 is last KV layer; still tests full backfill path!
        l_mc_on, _, st_on = engine.prefill_redknot(
            ids, spans, bank_map, selection_cfg=cfg_prog, minimal_cone=True
        )
        l_mc_off, _, st_off = engine.prefill_redknot(
            ids, spans, bank_map, selection_cfg=cfg_prog, minimal_cone=False
        )
        mx.eval(l_mc_on, l_mc_off)
        diff_mc = float(mx.max(mx.abs(l_mc_on - l_mc_off)).item())
        assert diff_mc < 1e-4, f"MinimalCone on/off mismatch: {diff_mc}"
        assert st_on.tail_layer_rows < st_off.tail_layer_rows

        # 3. Smoke test all ablation arms with matched final row count
        target_rows = st_on.final_body_rows
        for m in ("offline_only", "head_only", "random12", "hkvd12", "onestage12"):
            m_cfg = SelectionConfig(
                method=m,
                final_fraction=0.50,
                head_width=4,
                tail_width=4,
                last_tail_width=4,
                short_chunk_guard=False,
                target_body_rows=target_rows if m in ("random12", "hkvd12", "onestage12") else None,
            )
            l_m, c_m, st_m = engine.prefill_redknot(ids, spans, bank_map, selection_cfg=m_cfg)
            mx.eval(l_m)
            assert l_m.shape == logits_full.shape
            if m in ("random12", "hkvd12", "onestage12"):
                assert st_m.final_body_rows == target_rows, f"0-row-diff failed for {m}"


def test_26b_moe_k_eq_v_parity(tiny_26b_moe_model):
    """Verify the same engine handles Gemma-4-26B-A4B (MoE + K=V global + no KV sharing)."""
    model, tok = tiny_26b_moe_model
    topo = inspect_topology(model)
    assert topo.enable_moe_block is True
    assert topo.attention_k_eq_v is True
    assert topo.num_kv_shared_layers == 0
    assert topo.default_anchor_layer == 2
    assert topo.default_relay_layer == 5

    engine = RedKnotEngine(model, tok, model_id="tiny-26b", chunk_size=32)
    prefix = [3, 18, 19]
    doc = list(range(40, 88))  # 48 tok
    suffix = [20, 21, 22, 23]
    ids = prefix + doc + suffix
    spans = [DocumentSpan(doc_id="D0", start=len(prefix), end=len(prefix) + len(doc))]

    bank, _ = capture_document_bank(model, doc, doc_id="D0", topology=topo, swa_bits=16, global_bits=16, chunk_size=32)
    # K=V global layer 5 & 8 must store only raw_k (not separate k/v)
    assert (5, "raw_k") in bank.tensors and (5, "v") not in bank.tensors

    logits_full, _, _ = engine.prefill_full_native(ids)
    logits_all, _, _ = engine.prefill_redknot(
        ids, spans, {"D0": bank}, selection_cfg=SelectionConfig(method="all")
    )
    mx.eval(logits_full, logits_all)
    diff = float(mx.max(mx.abs(logits_full - logits_all)).item())
    assert diff < 1e-4, f"26B MoE+K=V RedKnot(all) mismatch: {diff}"

    # Also test progressive12 (L2 -> L5 -> L8)
    l_prog, c_prog, st_prog = engine.prefill_redknot(
        ids,
        spans,
        {"D0": bank},
        selection_cfg=SelectionConfig(
            method="progressive12",
            stage1_fraction=0.25,
            final_fraction=0.50,
            head_width=4,
            tail_width=4,
            last_tail_width=4,
            short_chunk_guard=False,
        ),
    )
    out, _, _, _ = engine.decode(l_prog, c_prog, max_tokens=5, anti_rumination=False)
    assert len(out) > 0 and len(st_prog.stage_body_rows) == 2
