"""Tests for strict Hot/Cold separation, Hybrid Hot/Warm prefill, cancel_event, and RedKnotRuntime."""
from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path

import mlx.core as mx
import pytest
from mlx_lm.models.qwen3_5 import TextModel as Qwen35TextModel, TextModelArgs as Qwen35Args

from redknot_mini import (
    CancelledError,
    ContextSpan,
    DecodeConfig,
    MLXBackend,
    Qwen35RedKnotEngine,
    RedKnotEngine,
    RedKnotRuntime,
    SelectionConfig,
    TieredStore,
    capture_qwen35_bank,
)
from redknot_mini.backends.mlx.bank_io import BankStore


def test_gemma4_hybrid_hot_warm_mixed_prefill_parity(tiny_e4b_model):
    """Doc A is Warm (.rkbank) while Doc B is Hot (edited/unbanked -> 100% online)."""
    model, tok = tiny_e4b_model
    engine = RedKnotEngine(model, tok, model_id="tiny-e4b", chunk_size=32)

    prefix = [3, 18, 19, 20]
    doc_a = list(range(30, 94))    # 64 tok (Warm-banked)
    doc_b = list(range(100, 148))  # 48 tok (Hot edited file, NO bank!)
    suffix = [21, 22, 23, 24, 25, 26]
    ids = prefix + doc_a + doc_b + suffix

    spans = [
        ContextSpan("A", len(prefix), len(prefix) + len(doc_a), temperature="warm"),
        ContextSpan("B", len(prefix) + len(doc_a), len(prefix) + len(doc_a) + len(doc_b), temperature="hot"),
    ]

    with tempfile.TemporaryDirectory() as td:
        store = BankStore(td, model_id="tiny-e4b", topology=engine.topology, swa_bits=16, global_bits=16)
        bank_a, _ = store.get_or_build(model, doc_a, chunk_size=32)
        # Notice: bank_map ONLY contains "A"! "B" has NO offline bank at all!
        bank_map = {"A": bank_a}

        # 1. Method="all" with mixed Warm+Hot MUST match Full bit-closely!
        l_full, _, _ = engine.prefill_full_native(ids)
        l_all, _, _ = engine.prefill_redknot(
            ids, spans, bank_map, selection_cfg=SelectionConfig(method="all")
        )
        mx.eval(l_full, l_all)
        assert float(mx.max(mx.abs(l_full - l_all)).item()) < 1e-4

        # 2. Sparse progressive12 runs sparse on Warm "A" and 100% online on Hot "B"!
        cfg = SelectionConfig(
            method="progressive12",
            granularity="block",
            block_size=16,
            stage1_fraction=0.25,
            final_fraction=0.50,
            head_width=8,
            tail_width=8,
            last_tail_width=8,
            short_chunk_guard=False,
        )
        l_hyb, c_hyb, st = engine.prefill_redknot(ids, spans, bank_map, selection_cfg=cfg)
        mx.eval(l_hyb)
        assert st.body_tokens == len(doc_a)  # Only Warm A is in sparse body pool; Hot B is 100% online
        assert st.final_body_rows < len(doc_a)
        out_toks, _, _, _ = engine.decode(l_hyb, c_hyb, max_tokens=4, anti_rumination=False)
        assert len(out_toks) == 4


def test_qwen35_hybrid_hot_warm_deltanet_mixed_prefill():
    """On Qwen3.8/3.5, Warm unselected chunk uses O(1) S@M_d+B_d while Hot chunk runs 100% online."""
    mx.random.seed(7)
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
        full_attention_interval=4,
        partial_rotary_factor=0.25,
    )
    model = Qwen35TextModel(args)
    mx.eval(model.parameters())
    engine = Qwen35RedKnotEngine(model, tokenizer=None, model_id="tiny-qwen3.8", chunk_size=32)

    prefix = [5, 6, 7, 8]
    doc_a = list(range(20, 52))   # 32 tok (Warm banked)
    doc_b = list(range(60, 92))   # 32 tok (Hot edited file, NO bank!)
    suffix = [10, 11, 12, 13]
    ids = prefix + doc_a + doc_b + suffix
    spans = [
        ContextSpan("A", len(prefix), len(prefix) + len(doc_a), temperature="warm"),
        ContextSpan("B", len(prefix) + len(doc_a), len(prefix) + len(doc_a) + len(doc_b), temperature="hot"),
    ]

    bank_a, _ = capture_qwen35_bank(model, doc_a, full_bits=16, state_bits=16, group_size=32)
    # Only "A" is banked; "B" is Hot with NO bank!
    cfg_zero_warm = SelectionConfig(method="offline_only", granularity="chunk")
    l_hyb, c_hyb, st = engine.prefill_redknot(ids, spans, {"A": bank_a}, selection_cfg=cfg_zero_warm)
    mx.eval(l_hyb)
    # Doc A skipped via O(1) affine compose; Doc B ran 100% online!
    assert st.final_body_rows == len(doc_b)
    next_tok = int(mx.argmax(l_hyb).item())
    l_next = model(mx.array([[next_tok]], dtype=mx.int32), cache=c_hyb)[0, -1, :]
    mx.eval(l_next)
    assert bool(mx.all(mx.isfinite(l_next)).item())


def test_cooperative_cancel_event_aborts_cleanly(tiny_e4b_model):
    model, tok = tiny_e4b_model
    backend = MLXBackend(model, tok, model_id="tiny-e4b", chunk_size=32)
    ev = threading.Event()
    ev.set()

    with pytest.raises(CancelledError):
        backend.prefill_lossless(list(range(20, 84)), cancel_event=ev)

    with pytest.raises(CancelledError):
        backend.prefill_front_and_score(list(range(20, 84)), [80, 81, 82, 83], cancel_event=ev)


def test_strict_hot_cold_lifecycle_dirty_and_lru_eviction(tiny_e4b_model):
    """Verify 0-GPU Cold scan -> Hot first miss -> Async promote -> Warm hit -> Dirty downgrade -> LRU."""
    model, tok = tiny_e4b_model
    backend = MLXBackend(model, tok, model_id="tiny-e4b", chunk_size=32)

    with tempfile.TemporaryDirectory() as td:
        docs_dir = Path(td) / "workspace"
        docs_dir.mkdir()
        bank_dir = Path(td) / "banks"

        f1 = docs_dir / "core.py"
        f2 = docs_dir / "utils.py"
        f1.write_text("alpha beta gamma delta " * 20, encoding="utf-8")
        f2.write_text("epsilon zeta eta theta " * 20, encoding="utf-8")

        rt = RedKnotRuntime(
            backend,
            bank_dir=bank_dir,
            max_disk_gb=4.0,
            promote_after_hits=2,
            min_promote_tokens=16,
            min_sparse_tokens=64,
            enable_async_promoter=True,
        )
        try:
            # 1. Cold scan MUST do 0 GPU calls!
            scan = rt.index([docs_dir])
            assert scan.files_scanned == 2
            assert scan.gpu_calls == 0
            assert rt.store.stats()["warm_chunks"] == 0

            # 2. First query: Cold miss -> executes immediately as Hot (lossless), 0 blocking build!
            res1, plan1 = rt.ask("What does core do?", decode_cfg=DecodeConfig(max_tokens=4))
            assert plan1.route == "full_compact"
            assert plan1.warm_span_count == 0 and plan1.hot_span_count == 2
            assert len(res1.token_ids) == 4

            # 3. Second query crosses promote_after_hits=2 -> background async promoter builds .rkbank!
            _, _ = rt.ask("Explain utils", decode_cfg=DecodeConfig(max_tokens=4))
            assert rt.store.promoter is not None
            rt.store.promoter.wait_idle(timeout=10.0)
            assert rt.store.stats()["warm_chunks"] == 2, (
                rt.store.stats(),
                rt.store.promoter.last_error,
            )

            # 4. Third query now hits Warm .rkbank -> routes to RedKnot!
            _, plan3 = rt.ask("Compare core and utils", decode_cfg=DecodeConfig(max_tokens=4))
            assert plan3.route == "redknot"
            assert plan3.warm_span_count == 2 and plan3.hot_span_count == 0

            # 5. Agent edits core.py on disk -> millisecond dirty check downgrades ONLY core.py to Hot!
            time.sleep(0.02)
            f1.write_text("alpha beta NEW_REFACTORED_CODE omega " * 22, encoding="utf-8")
            os.utime(f1, (time.time() + 2, time.time() + 2))
            _, plan4 = rt.ask("Check refactored core.py", decode_cfg=DecodeConfig(max_tokens=4))
            assert plan4.warm_span_count == 1 and plan4.hot_span_count == 1
            assert plan4.route == "redknot"  # Hybrid Hot + Warm!

            # 6. Dual-budget disk LRU cap evicts old warm banks cleanly when cap shrinks
            rt.store.max_disk_bytes = 1  # force eviction down to 1 entry
            rt.store.promote_chunk_sync(next(iter(rt.store.records.keys())))
            assert len(list(bank_dir.glob("*.safetensors"))) == 1
        finally:
            if rt.store.promoter is not None:
                rt.store.promoter.stop()
