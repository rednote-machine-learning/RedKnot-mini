"""Unified Apple Silicon MLX inference engine for RedKnot-mini (Gemma 4 family).

Supports:
- ``full``: Stock mlx-lm chunked full prefill baseline.
- ``full_compact``: 100% bit-exact 1-row MinimalCone tail compaction for KV-shared
  Gemma-4 models (E2B / E4B), eliminating 43%-57% of layers (up to 73% of MLP FLOPs)
  with zero approximation.
- ``redknot`` / ``progressive12`` / ``progressive20`` / ``onestage12`` / ``hkvd12`` /
  ``random12`` / ``offline_only`` / ``head_only`` / ``all``:
  Direct-stage non-prefix KV reuse with Pre-pRoPE Global + INT4 SWA banks,
  pure-question decoupled two-stage progressive refinement, exact causal backfill,
  optional MinimalCone ablation toggle, and seamless handoff to native mlx-lm decode.
- Built-in Prefix-First + Non-Prefix Fallback routing and Thinking-mode
  anti-rumination guard.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache

from ...core.contracts import ContextSpan, FrontState, check_cancelled
from ...core.router import PrefixFirstRouter, RouteDecision
from ...core.selector import (
    DocumentSpan,
    SelectionConfig,
    build_region_masks,
    default_question_positions,
    make_random_scores,
    select_active_positions,
)
from ...core.thinking import OnlineRuminationGuard, RuminationEvent
from ...models.gemma4 import Gemma4Topology, inspect_topology, unwrap_gemma4
from .attention import score_queries_causal, sparse_position_attention
from .bank_io import DocumentBank, _compute_chunk_ple, _finish_decoder_layer_dense
from .quant import unpack_kv
from .rope import RopeSpec, apply_rope_at_positions, apply_rope_contiguous, extract_rope_spec


def query_macos_swap_used_mb() -> float:
    """Query macOS ``vm.swapusage`` via ``sysctl`` to monitor 0-Swap redline."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"], stderr=subprocess.DEVNULL, text=True
        )
        m = re.search(r"used\s*=\s*([0-9.]+)([MGT])", out)
        if not m:
            return 0.0
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "G":
            return val * 1024.0
        if unit == "T":
            return val * 1024.0 * 1024.0
        return val
    except Exception:
        return 0.0


def get_memory_snapshot() -> Dict[str, float]:
    return {
        "metal_active_gb": round(mx.get_active_memory() / 1e9, 3),
        "metal_peak_gb": round(mx.get_peak_memory() / 1e9, 3),
        "metal_cache_gb": round(mx.get_cache_memory() / 1e9, 3),
        "swap_used_mb": round(query_macos_swap_used_mb(), 2),
    }


@dataclass
class PrefillStats:
    method: str
    prompt_tokens: int
    body_tokens: int
    prefill_s: float
    front_s: float = 0.0
    middle_s: float = 0.0
    backfill_s: float = 0.0
    tail_s: float = 0.0
    bank_rebuild_s: float = 0.0
    minimal_cone: bool = True
    anchor_layer: int = 0
    relay_layer: int = 0
    stage_body_rows: List[Dict[str, Any]] = field(default_factory=list)
    final_body_rows: int = 0
    total_layer_rows: int = 0
    middle_layer_rows: int = 0
    tail_layer_rows: int = 0
    peak_metal_gb: float = 0.0
    active_metal_gb: float = 0.0
    swap_used_mb: float = 0.0
    route: Optional[str] = None
    prefix_match_tokens: int = 0


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int]
    ttft_s: float
    decode_s: float
    total_s: float
    decode_tok_s: float
    stop_reason: str
    prefill_stats: PrefillStats
    rumination_event: Optional[RuminationEvent] = None
    route_decision: Optional[RouteDecision] = None


def _populate_layer_cache(
    cache_slot: Any,
    k: mx.array,
    v: mx.array,
    *,
    is_sliding: bool,
    sliding_window: int,
    total_len: int,
) -> None:
    """Write finalized full-sequence ``(K, V)`` into a native mlx-lm cache slot."""
    if is_sliding:
        assert isinstance(cache_slot, RotatingKVCache)
        if total_len <= sliding_window:
            cache_slot.keys = k
            cache_slot.values = v
            cache_slot.offset = total_len
            cache_slot._idx = total_len
        else:
            # Keep strictly the last `sliding_window` tokens so native decode
            # `_update_in_place` overwrites slot 0 (token n-W) on step 1 bit-exactly.
            cache_slot.keys = k[:, :, total_len - sliding_window : total_len, :]
            cache_slot.values = v[:, :, total_len - sliding_window : total_len, :]
            cache_slot.offset = total_len
            cache_slot._idx = sliding_window
    else:
        assert isinstance(cache_slot, KVCache)
        cache_slot.keys = k
        cache_slot.values = v
        cache_slot.offset = total_len


def _compact_rotating_caches(cache: List[Any], topo: Gemma4Topology) -> None:
    """Trim any RotatingKVCache buffers left > max_size after chunked prefill."""
    for i, c in enumerate(cache):
        if isinstance(c, RotatingKVCache) and c.keys is not None and c.keys.shape[2] > c.max_size:
            ordered_k = c._temporal_order(c.keys)
            ordered_v = c._temporal_order(c.values)
            c.keys = ordered_k[:, :, -c.max_size :, :]
            c.values = ordered_v[:, :, -c.max_size :, :]
            c._idx = c.max_size


class RedKnotEngine:
    """Direct-stage Apple Silicon MLX engine for Gemma-4 non-prefix KV reuse."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_id: str = "gemma-4",
        chunk_size: int = 1024,
        attn_backend: str = "auto",
        router: Optional[PrefixFirstRouter] = None,
    ):
        self.outer_model, self.text_lm, self.text = unwrap_gemma4(model)
        # Materialize both parameters and private non-parameter arrays (e.g. ProportionalRoPE._freqs)
        # so multi-threaded servers never hit cross-thread Stream(gpu, 0) errors in MLX.
        extra_arrays = []
        for layer in self.text.layers:
            rope = layer.self_attn.rope
            if hasattr(rope, "_freqs") and isinstance(rope._freqs, mx.array):
                extra_arrays.append(rope._freqs)
        for attr_val in vars(self.text).values():
            if isinstance(attr_val, mx.array):
                extra_arrays.append(attr_val)
        mx.eval(self.outer_model.parameters(), *extra_arrays)
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.topology = inspect_topology(model)
        self.chunk_size = int(chunk_size)
        self.attn_backend = attn_backend
        self.router = router if router is not None else PrefixFirstRouter()

        # Pre-extract RoPE inverse frequencies per layer once (zero runtime overhead)
        self._rope_specs: List[RopeSpec] = [
            extract_rope_spec(layer.self_attn.rope) for layer in self.text.layers
        ]

        # Detect EOS and Thinking delimiters from tokenizer
        self.eos_ids = self._detect_eos_ids(tokenizer)
        self.thought_start_ids, self.thought_end_ids = self._detect_thought_ids(tokenizer)

        # Warm prefix cache state for Prefix-First routing
        self._warm_prefix_cache: Optional[List[Any]] = None

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        chunk_size: int = 1024,
        attn_backend: str = "auto",
    ) -> "RedKnotEngine":
        from mlx_lm import load

        model, tokenizer = load(model_path)
        mx.eval(model.parameters())
        return cls(
            model,
            tokenizer,
            model_id=model_path,
            chunk_size=chunk_size,
            attn_backend=attn_backend,
        )

    @staticmethod
    def _detect_eos_ids(tokenizer: Any) -> set[int]:
        eos: set[int] = set()
        if hasattr(tokenizer, "eos_token_ids") and tokenizer.eos_token_ids:
            for x in tokenizer.eos_token_ids:
                eos.add(int(x))
        elif getattr(tokenizer, "eos_token_id", None) is not None:
            val = tokenizer.eos_token_id
            if isinstance(val, (list, tuple, set)):
                eos.update(int(x) for x in val)
            else:
                eos.add(int(val))
        return eos

    @staticmethod
    def _detect_thought_ids(tokenizer: Any) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        starts: List[int] = []
        ends: List[int] = []
        vocab = getattr(tokenizer, "vocab", None) or {}
        for tok in ("<|thought|>", "<thought>", "<think>"):
            tid = vocab.get(tok)
            if tid is not None:
                starts.append(int(tid))
        for tok in ("<|thought|>", "</thought>", "</think>"):
            tid = vocab.get(tok)
            if tid is not None:
                ends.append(int(tid))
        # Also try convert_tokens_to_ids if vocab dict wasn't directly exposed
        if not starts and hasattr(tokenizer, "convert_tokens_to_ids"):
            for tok in ("<|thought|>", "<think>"):
                try:
                    tid = tokenizer.convert_tokens_to_ids(tok)
                    if isinstance(tid, int) and tid >= 0:
                        starts.append(tid)
                        if tok == "<|thought|>":
                            ends.append(tid)
                except Exception:
                    pass
            for tok in ("</think>", "</thought>"):
                try:
                    tid = tokenizer.convert_tokens_to_ids(tok)
                    if isinstance(tid, int) and tid >= 0:
                        ends.append(tid)
                except Exception:
                    pass
        return tuple(dict.fromkeys(starts)), tuple(dict.fromkeys(ends))

    def _lm_head_last(self, h_last: mx.array) -> mx.array:
        """Apply final RMSNorm, tied/untied LM head, and logit softcapping to shape ``(1, 1, H)``."""
        out = self.text.norm(h_last)
        if self.text_lm.tie_word_embeddings:
            logits = self.text.embed_tokens.as_linear(out)
        else:
            logits = self.text_lm.lm_head(out)
        softcap = self.text_lm.final_logit_softcapping
        if softcap is not None:
            logits = mx.tanh(logits / softcap) * softcap
        return logits[0, -1, :]

    def _compute_ple_for_positions(self, ids_all: np.ndarray, pos_np: np.ndarray) -> Optional[mx.array]:
        """Compute per-layer inputs strictly for selected indices ``pos_np``."""
        if not self.topology.has_per_layer_inputs:
            return None
        sel_ids = mx.array(ids_all[pos_np], dtype=mx.int32)[None]
        h_scaled = self.text.embed_tokens(sel_ids) * self.text.embed_scale
        return _compute_chunk_ple(self.text, sel_ids, h_scaled)

    # ------------------------------------------------------------------
    # Path 1: Stock mlx-lm Full Prefill Baseline
    # ------------------------------------------------------------------
    def prefill_full_native(
        self,
        token_ids: Sequence[int],
        *,
        chunk_size: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[mx.array, List[Any], PrefillStats]:
        """Stock mlx-lm chunked full prefill baseline (runs all layers over all tokens)."""
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        ids = [int(t) for t in token_ids]
        n = len(ids)
        cs = self.chunk_size if chunk_size is None else int(chunk_size)
        cache = self.text_lm.make_cache()

        logits = None
        for start in range(0, n, cs):
            check_cancelled(cancel_event)
            end = min(n, start + cs)
            chunk = mx.array(ids[start:end], dtype=mx.int32)[None]
            logits = self.outer_model(chunk, cache=cache)
            mx.eval(logits, [c.state for c in cache])

        last_logits = logits[0, -1, :]
        mx.eval(last_logits)
        dt = time.perf_counter() - t0
        mem = get_memory_snapshot()

        topo = self.topology
        stats = PrefillStats(
            method="full",
            prompt_tokens=n,
            body_tokens=n,
            prefill_s=dt,
            minimal_cone=False,
            anchor_layer=topo.default_anchor_layer,
            relay_layer=topo.default_relay_layer,
            final_body_rows=n,
            total_layer_rows=n * topo.num_hidden_layers,
            middle_layer_rows=n * max(0, topo.first_kv_shared_layer - topo.default_anchor_layer - 1),
            tail_layer_rows=n * topo.num_kv_shared_layers,
            peak_metal_gb=mem["metal_peak_gb"],
            active_metal_gb=mem["metal_active_gb"],
            swap_used_mb=mem["swap_used_mb"],
            route="full",
        )
        return last_logits, cache, stats

    # ------------------------------------------------------------------
    # Path 2: Bit-Exact 1-Row TailCompaction Full Prefill (MinimalCone)
    # ------------------------------------------------------------------
    def prefill_full_tail_compact(
        self,
        token_ids: Sequence[int],
        *,
        chunk_size: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[mx.array, List[Any], PrefillStats]:
        """100% bit-exact Full prefill using 1-row MinimalCone on KV-shared tail layers.

        Runs ``L0 .. first_kv_shared_layer - 1`` densely in chunks, then executes
        all ``num_kv_shared_layers`` tail layers strictly on the final token ``n - 1``.
        When ``num_kv_shared_layers == 0``, falls back seamlessly to ``prefill_full_native``.
        """
        topo = self.topology
        if not topo.has_kv_sharing:
            logits, cache, st = self.prefill_full_native(
                token_ids, chunk_size=chunk_size, cancel_event=cancel_event
            )
            st.method = "full_compact"
            return logits, cache, st

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        ids = [int(t) for t in token_ids]
        n = len(ids)
        cs = self.chunk_size if chunk_size is None else int(chunk_size)
        cache = self.text_lm.make_cache()

        h_last: Optional[mx.array] = None
        pli_last: Optional[mx.array] = None

        for start in range(0, n, cs):
            check_cancelled(cancel_event)
            end = min(n, start + cs)
            chunk = mx.array(ids[start:end], dtype=mx.int32)[None]
            h = self.text.embed_tokens(chunk) * self.text.embed_scale
            pli = _compute_chunk_ple(self.text, chunk, h)

            mask_by_type: Dict[str, Any] = {}
            for i in range(topo.first_kv_shared_layer):
                layer = self.text.layers[i]
                c = cache[i]
                ltype = layer.layer_type
                if ltype not in mask_by_type:
                    if ltype == "full_attention":
                        mask_by_type[ltype] = create_attention_mask(h, c)
                    else:
                        mask_by_type[ltype] = create_attention_mask(
                            h, c, window_size=topo.sliding_window
                        )
                pli_i = pli[:, :, i, :] if pli is not None else None
                h, _, _ = layer(h, mask_by_type[ltype], c, per_layer_input=pli_i)

            if end == n:
                h_last = h[:, -1:, :]
                pli_last = pli[:, -1:, :, :] if pli is not None else None
            mx.eval(h, [c.state for c in cache])

        t_kv_done = time.perf_counter()
        _compact_rotating_caches(cache, topo)

        # Run all shared-KV tail layers strictly on the single last token (pos = n - 1)
        assert h_last is not None
        h_tail = self._run_shared_tail_one_row(h_last, pli_last, cache, n)
        last_logits = self._lm_head_last(h_tail)
        mx.eval(last_logits)
        t_end = time.perf_counter()
        mem = get_memory_snapshot()

        stats = PrefillStats(
            method="full_compact",
            prompt_tokens=n,
            body_tokens=n,
            prefill_s=t_end - t0,
            front_s=t_kv_done - t0,
            tail_s=t_end - t_kv_done,
            minimal_cone=True,
            anchor_layer=topo.default_anchor_layer,
            relay_layer=topo.default_relay_layer,
            final_body_rows=n,
            total_layer_rows=n * topo.first_kv_shared_layer + topo.num_kv_shared_layers,
            middle_layer_rows=n * max(0, topo.first_kv_shared_layer - topo.default_anchor_layer - 1),
            tail_layer_rows=topo.num_kv_shared_layers,
            peak_metal_gb=mem["metal_peak_gb"],
            active_metal_gb=mem["metal_active_gb"],
            swap_used_mb=mem["swap_used_mb"],
            route="full_compact",
        )
        return last_logits, cache, stats

    # ------------------------------------------------------------------
    # Shared helpers for RedKnot-Anchor Direct Sparse Prefill
    # ------------------------------------------------------------------
    def _run_shared_tail_one_row(
        self,
        h_last: mx.array,
        pli_last: Optional[mx.array],
        cache: List[Any],
        total_len: int,
    ) -> mx.array:
        """Execute all KV-shared tail layers strictly on 1 token ``pos = total_len - 1``."""
        topo = self.topology
        h = h_last
        pos_last = mx.array([total_len - 1], dtype=mx.int32)
        for j in range(topo.first_kv_shared_layer, topo.num_hidden_layers):
            layer = self.text.layers[j]
            attn = layer.self_attn
            src_idx = topo.previous_kvs[j]
            src_cache = cache[src_idx]
            k_src, v_src = src_cache.keys_and_values()
            if isinstance(src_cache, RotatingKVCache):
                k_src = src_cache._temporal_order(k_src)
                v_src = src_cache._temporal_order(v_src)
                if k_src.shape[2] > topo.sliding_window:
                    k_src = k_src[:, :, -topo.sliding_window :, :]
                    v_src = v_src[:, :, -topo.sliding_window :, :]

            residual = h
            normed = layer.input_layernorm(h)
            q = attn.q_norm(attn.q_proj(normed).reshape(1, 1, attn.n_heads, attn.head_dim))
            q = apply_rope_at_positions(
                q.transpose(0, 2, 1, 3), pos_last, attn.rope, self._rope_specs[j]
            )
            # Token n-1 attends to ALL keys in src_cache (full global or last W SWA)
            attn_out = scaled_dot_product_attention(
                q, k_src, v_src, cache=None, scale=attn.scale, mask=None
            )
            attn_out = attn.o_proj(attn_out.transpose(0, 2, 1, 3).reshape(1, 1, -1))
            pli_j = pli_last[:, :, j, :] if pli_last is not None else None
            h = _finish_decoder_layer_dense(layer, residual, attn_out, pli_j)
        return h

    def _run_shared_tail_active_rows(
        self,
        h: mx.array,
        pos_np: np.ndarray,
        pli_pos: Optional[mx.array],
        cache: List[Any],
        total_len: int,
        last_swa_full_kv: Optional[Tuple[mx.array, mx.array]],
    ) -> mx.array:
        """Ablation helper: run shared-KV tail layers over all active rows (minimal_cone=False)."""
        topo = self.topology
        pos_mx = mx.array(pos_np, dtype=mx.int32)
        M = len(pos_np)
        for j in range(topo.first_kv_shared_layer, topo.num_hidden_layers):
            layer = self.text.layers[j]
            attn = layer.self_attn
            src_idx = topo.previous_kvs[j]
            if attn.is_sliding and last_swa_full_kv is not None:
                k_src, v_src = last_swa_full_kv
            else:
                k_src, v_src = cache[src_idx].keys_and_values()
            residual = h
            normed = layer.input_layernorm(h)
            q = attn.q_norm(attn.q_proj(normed).reshape(1, M, attn.n_heads, attn.head_dim))
            q = apply_rope_at_positions(
                q.transpose(0, 2, 1, 3), pos_mx, attn.rope, self._rope_specs[j]
            )
            win = topo.sliding_window if attn.is_sliding else 0
            attn_out = sparse_position_attention(
                q, k_src, v_src, pos_mx, window_size=win, scale=attn.scale, backend=self.attn_backend
            )
            attn_out = attn.o_proj(attn_out.transpose(0, 2, 1, 3).reshape(1, M, -1))
            pli_j = pli_pos[:, :, j, :] if pli_pos is not None else None
            h = _finish_decoder_layer_dense(layer, residual, attn_out, pli_j)
            mx.eval(h)
        return h[:, -1:, :]

    def _rebuild_layer_kv_from_bank(
        self,
        layer_idx: int,
        total_len: int,
        documents: Sequence[DocumentSpan],
        bank_map: Dict[str, DocumentBank],
        dtype: mx.Dtype,
    ) -> Tuple[mx.array, mx.array]:
        """Reassemble full ``(1, n_kv, total_len, head_dim)`` K and V for one layer from banks.

        Applies exact contiguous RoPE/p-RoPE relocation to each document span.
        Non-document regions are zero-initialized and subsequently overwritten by
        online projections (non-document rows are always active).
        """
        attn = self.text.layers[layer_idx].self_attn
        n_kv = attn.n_kv_heads
        d = attn.head_dim

        # Assemble contiguous segments along axis=2 via list concatenation
        # (avoids allocating & scattering into full-sequence mutable buffers when docs fill >95%!)
        k_segs: List[mx.array] = []
        v_segs: List[mx.array] = []
        cursor = 0

        for doc in documents:
            if doc.start > cursor:
                gap = doc.start - cursor
                k_segs.append(mx.zeros((1, n_kv, gap, d), dtype=dtype))
                v_segs.append(mx.zeros((1, n_kv, gap, d), dtype=dtype))

            # Hybrid Hot/Warm separation: Hot/dirty/unbanked spans use zero placeholders
            # and are 100% overwritten online by _run_selected_layer!
            if not doc.is_warm_reusable or doc.doc_id not in bank_map:
                k_segs.append(mx.zeros((1, n_kv, doc.length, d), dtype=dtype))
                v_segs.append(mx.zeros((1, n_kv, doc.length, d), dtype=dtype))
                cursor = doc.end
                continue

            bank = bank_map[doc.doc_id]
            if bank.num_tokens != doc.length:
                raise ValueError(
                    f"Bank length {bank.num_tokens} != document span length {doc.length} for {doc.doc_id}"
                )

            if attn.use_k_eq_v:
                raw_k = unpack_kv(bank.tensors[(layer_idx, "raw_k")], dtype=dtype)  # (L, n_kv, D)
                k_pre = attn.k_norm(raw_k).transpose(1, 0, 2)[None]  # (1, n_kv, L, D)
                v_t = attn.v_norm(raw_k).transpose(1, 0, 2)[None]
            else:
                k_pre = unpack_kv(bank.tensors[(layer_idx, "k")], dtype=dtype).transpose(1, 0, 2)[None]
                v_t = unpack_kv(bank.tensors[(layer_idx, "v")], dtype=dtype).transpose(1, 0, 2)[None]

            k_rot = apply_rope_contiguous(k_pre, attn.rope, offset=doc.start)
            k_segs.append(k_rot)
            v_segs.append(v_t)
            cursor = doc.end

        if cursor < total_len:
            gap = total_len - cursor
            k_segs.append(mx.zeros((1, n_kv, gap, d), dtype=dtype))
            v_segs.append(mx.zeros((1, n_kv, gap, d), dtype=dtype))

        k_full = k_segs[0] if len(k_segs) == 1 else mx.concatenate(k_segs, axis=2)
        v_full = v_segs[0] if len(v_segs) == 1 else mx.concatenate(v_segs, axis=2)
        return k_full, v_full

    def _run_selected_layer(
        self,
        layer_idx: int,
        h: mx.array,
        pos_np: np.ndarray,
        k_full: mx.array,
        v_full: mx.array,
        pli_layer: Optional[mx.array],
        *,
        query_positions_np: Optional[np.ndarray] = None,
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, Optional[mx.array]]:
        """Run one middle layer strictly on selected rows ``pos_np``, updating ``(k_full, v_full)``.

        Returns:
            ``(h_out, k_full_updated, v_full_updated, k_online_pos, v_online_pos, query_scores)``
        """
        layer = self.text.layers[layer_idx]
        attn = layer.self_attn
        rope_spec = self._rope_specs[layer_idx]
        M = len(pos_np)
        pos_mx = mx.array(pos_np, dtype=mx.int32)

        # Chunk linear projections + attention if M is large to bound peak scratch memory
        proj_chunk = min(self.chunk_size, max(256, M))
        k_pos_chunks: List[mx.array] = []
        v_pos_chunks: List[mx.array] = []
        q_pos_chunks: List[mx.array] = []

        for s in range(0, M, proj_chunk):
            e = min(M, s + proj_chunk)
            x = layer.input_layernorm(h[:, s:e, :])
            c_len = e - s
            p_sub = pos_mx[s:e]

            q = attn.q_norm(attn.q_proj(x).reshape(1, c_len, attn.n_heads, attn.head_dim))
            q_rot = apply_rope_at_positions(q.transpose(0, 2, 1, 3), p_sub, attn.rope, rope_spec)
            q_pos_chunks.append(q_rot)

            raw_k = attn.k_proj(x).reshape(1, c_len, attn.n_kv_heads, attn.head_dim)
            raw_v = raw_k if attn.use_k_eq_v else attn.v_proj(x).reshape(
                1, c_len, attn.n_kv_heads, attn.head_dim
            )
            k_pre = attn.k_norm(raw_k).transpose(0, 2, 1, 3)
            k_rot = apply_rope_at_positions(k_pre, p_sub, attn.rope, rope_spec)
            v_t = attn.v_norm(raw_v).transpose(0, 2, 1, 3)
            k_pos_chunks.append(k_rot)
            v_pos_chunks.append(v_t)

        q_pos = q_pos_chunks[0] if len(q_pos_chunks) == 1 else mx.concatenate(q_pos_chunks, axis=2)
        k_pos = k_pos_chunks[0] if len(k_pos_chunks) == 1 else mx.concatenate(k_pos_chunks, axis=2)
        v_pos = v_pos_chunks[0] if len(v_pos_chunks) == 1 else mx.concatenate(v_pos_chunks, axis=2)

        # Splice refreshed online K/V into full-sequence KV buffer
        k_full[:, :, pos_mx, :] = k_pos
        v_full[:, :, pos_mx, :] = v_pos

        scores: Optional[mx.array] = None
        if query_positions_np is not None:
            # Locate query rows inside sorted pos_np
            q_local = np.searchsorted(pos_np, query_positions_np)
            valid = (q_local < M) & (pos_np[np.minimum(q_local, M - 1)] == query_positions_np)
            q_local = q_local[valid]
            if len(q_local) == 0:
                raise ValueError("None of query_positions_np found in active positions.")
            q_local_mx = mx.array(q_local, dtype=mx.int32)
            q_sel = q_pos[:, :, q_local_mx, :]
            qp_mx = mx.array(pos_np[q_local], dtype=mx.int32)
            scores = score_queries_causal(q_sel, qp_mx, k_full, scale=attn.scale)

        win = self.topology.sliding_window if attn.is_sliding else 0
        attn_out_all = sparse_position_attention(
            q_pos, k_full, v_full, pos_mx, window_size=win, scale=attn.scale, backend=self.attn_backend
        )

        # Chunk o_proj + MLP + PLE for bounded Metal scratch memory
        out_chunks: List[mx.array] = []
        for s in range(0, M, proj_chunk):
            e = min(M, s + proj_chunk)
            c_len = e - s
            ao = attn.o_proj(attn_out_all[:, :, s:e, :].transpose(0, 2, 1, 3).reshape(1, c_len, -1))
            pli_sub = pli_layer[:, s:e, :] if pli_layer is not None else None
            out_chunks.append(_finish_decoder_layer_dense(layer, h[:, s:e, :], ao, pli_sub))

        h_out = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=1)
        return h_out, k_full, v_full, k_pos, v_pos, scores

    def _compute_hkvd_scores(
        self,
        h_anchor: mx.array,
        documents: Sequence[DocumentSpan],
        bank_map: Dict[str, DocumentBank],
        probe_layer: int,
    ) -> np.ndarray:
        """CacheBlend-style query-agnostic HKVD L2 divergence score at ``anchor + 1``."""
        layer = self.text.layers[probe_layer]
        attn = layer.self_attn
        n = int(h_anchor.shape[1])
        scores = np.full(n, -np.inf, dtype=np.float32)

        for doc in documents:
            if not doc.is_warm_reusable or doc.doc_id not in bank_map:
                continue
            bank = bank_map[doc.doc_id]
            for s in range(doc.start, doc.end, self.chunk_size):
                e = min(doc.end, s + self.chunk_size)
                c_len = e - s
                x = layer.input_layernorm(h_anchor[:, s:e, :])
                raw_k = attn.k_proj(x).reshape(1, c_len, attn.n_kv_heads, attn.head_dim)
                if attn.use_k_eq_v:
                    ref_k = unpack_kv(
                        bank.tensors[(probe_layer, "raw_k")].slice_tokens(s - doc.start, e - doc.start),
                        dtype=raw_k.dtype,
                    )
                    err = mx.sum(
                        (attn.k_norm(raw_k[0]).astype(mx.float32) - attn.k_norm(ref_k).astype(mx.float32)) ** 2,
                        axis=(1, 2),
                    )
                else:
                    raw_v = attn.v_proj(x).reshape(1, c_len, attn.n_kv_heads, attn.head_dim)
                    k_on = attn.k_norm(raw_k[0]).astype(mx.float32)
                    v_on = attn.v_norm(raw_v[0]).astype(mx.float32)
                    k_ref = unpack_kv(
                        bank.tensors[(probe_layer, "k")].slice_tokens(s - doc.start, e - doc.start),
                        dtype=raw_k.dtype,
                    ).astype(mx.float32)
                    v_ref = unpack_kv(
                        bank.tensors[(probe_layer, "v")].slice_tokens(s - doc.start, e - doc.start),
                        dtype=raw_v.dtype,
                    ).astype(mx.float32)
                    err = mx.sum((k_on - k_ref) ** 2 + (v_on - v_ref) ** 2, axis=(1, 2))
                sc = mx.sqrt(err)
                mx.eval(sc)
                scores[s:e] = np.asarray(sc, dtype=np.float32)
        return scores

    # ------------------------------------------------------------------
    # Path 3: RedKnot-Anchor Non-Prefix Direct Sparse Prefill
    # ------------------------------------------------------------------
    def prefill_front_and_score(
        self,
        token_ids: Sequence[int],
        question_positions: Sequence[int],
        *,
        anchor_layer: Optional[int] = None,
        need_scores: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> FrontState:
        """Run dense front ``L0..anchor`` and return backend-neutral pure-question scores."""
        mx.reset_peak_memory()
        t_start = time.perf_counter()
        topo = self.topology
        anchor = topo.default_anchor_layer if anchor_layer is None else int(anchor_layer)
        ids_np = np.asarray(token_ids, dtype=np.int32)
        n = len(ids_np)
        q_pos_np = np.asarray(question_positions, dtype=np.int32)
        q_set = set(int(p) for p in q_pos_np)

        cache = self.text_lm.make_cache()
        h_anchor_chunks: List[mx.array] = []
        q_anchor_vecs: List[mx.array] = []
        q_anchor_pos: List[np.ndarray] = []

        for start in range(0, n, self.chunk_size):
            check_cancelled(cancel_event)
            end = min(n, start + self.chunk_size)
            chunk = mx.array(ids_np[start:end], dtype=mx.int32)[None]
            h = self.text.embed_tokens(chunk) * self.text.embed_scale
            pli = _compute_chunk_ple(self.text, chunk, h)

            mask_by_type: Dict[str, Any] = {}
            for i in range(anchor + 1):
                layer = self.text.layers[i]
                c = cache[i]
                ltype = layer.layer_type
                if ltype not in mask_by_type:
                    if ltype == "full_attention":
                        mask_by_type[ltype] = create_attention_mask(h, c)
                    else:
                        mask_by_type[ltype] = create_attention_mask(
                            h, c, window_size=topo.sliding_window
                        )
                pli_i = pli[:, :, i, :] if pli is not None else None

                if i == anchor and need_scores:
                    local_q = [p - start for p in range(start, end) if p in q_set]
                    if local_q:
                        attn = layer.self_attn
                        lq_mx = mx.array(local_q, dtype=mx.int32)
                        x_q = layer.input_layernorm(h[:, lq_mx, :])
                        q_raw = attn.q_norm(
                            attn.q_proj(x_q).reshape(1, len(local_q), attn.n_heads, attn.head_dim)
                        )
                        p_glob = np.array([start + idx for idx in local_q], dtype=np.int32)
                        q_rot = apply_rope_at_positions(
                            q_raw.transpose(0, 2, 1, 3),
                            mx.array(p_glob, dtype=mx.int32),
                            attn.rope,
                            self._rope_specs[i],
                        )
                        q_anchor_vecs.append(q_rot)
                        q_anchor_pos.append(p_glob)

                h, _, _ = layer(h, mask_by_type[ltype], c, per_layer_input=pli_i)

            mx.eval(h, [cache[i].state for i in range(anchor + 1)])
            h_anchor_chunks.append(h)

        _compact_rotating_caches(cache[: anchor + 1], topo)
        h_anchor = (
            h_anchor_chunks[0]
            if len(h_anchor_chunks) == 1
            else mx.concatenate(h_anchor_chunks, axis=1)
        )
        del h_anchor_chunks

        score_anchor_np: Optional[np.ndarray] = None
        if need_scores and q_anchor_vecs:
            check_cancelled(cancel_event)
            q_cat = (
                q_anchor_vecs[0]
                if len(q_anchor_vecs) == 1
                else mx.concatenate(q_anchor_vecs, axis=2)
            )
            qp_cat = np.concatenate(q_anchor_pos)
            k_anchor, _ = cache[anchor].keys_and_values()
            sc_mx = score_queries_causal(
                q_cat,
                mx.array(qp_cat, dtype=mx.int32),
                k_anchor,
                scale=self.text.layers[anchor].self_attn.scale,
            )
            mx.eval(sc_mx)
            score_anchor_np = np.asarray(sc_mx, dtype=np.float32)

        return FrontState(
            prompt_tokens=n,
            anchor_layer=anchor,
            anchor_scores=score_anchor_np,
            front_s=time.perf_counter() - t_start,
            opaque={"cache": cache, "h_anchor": h_anchor, "ids_np": ids_np, "t_start": t_start},
        )

    def prefill_hybrid_tail(
        self,
        front: FrontState,
        documents: Sequence[ContextSpan],
        bank_map: Dict[str, DocumentBank],
        *,
        selection_cfg: Optional[SelectionConfig] = None,
        question_positions: Optional[Sequence[int]] = None,
        relay_layer: Optional[int] = None,
        minimal_cone: bool = True,
        promote_from_front: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[mx.array, List[Any], PrefillStats]:
        """Complete Hybrid Hot/Warm sparse middle + MinimalCone tail from a ``FrontState``."""
        cfg = SelectionConfig() if selection_cfg is None else selection_cfg
        topo = self.topology
        anchor = front.anchor_layer
        relay = topo.default_relay_layer if relay_layer is None else int(relay_layer)
        cache = front.opaque["cache"]
        h_anchor = front.opaque["h_anchor"]
        ids_np = front.opaque["ids_np"]
        t_start = front.opaque["t_start"]
        t_front_done = t_start + front.front_s
        n = front.prompt_tokens
        embed_dtype = h_anchor.dtype
        score_anchor_np = front.anchor_scores
        q_pos_np = (
            default_question_positions(n, documents)
            if question_positions is None
            else np.asarray(question_positions, dtype=np.int32)
        )
        avail_banks = set(bank_map.keys())

        # ---- Stage 1 Selection (Warm spans sparsified; Hot spans forced 100% online) ----
        body_mask, _, _ = build_region_masks(n, documents, cfg, available_bank_ids=avail_banks)
        body_count = int(body_mask.sum())
        fractions = cfg.resolved_fractions()
        is_progressive = cfg.method in ("progressive12", "progressive20", "progressive30") and relay > anchor

        if cfg.method == "hkvd12":
            s1_scores = self._compute_hkvd_scores(h_anchor, documents, bank_map, anchor + 1)
        elif cfg.method == "random12":
            s1_scores = make_random_scores(n, seed=cfg.random_seed)
        else:
            s1_scores = score_anchor_np

        s1_target = None if is_progressive else cfg.target_body_rows
        pos_np, _ = select_active_positions(
            seq_len=n,
            documents=documents,
            scores=s1_scores,
            fraction=fractions[0],
            cfg=cfg,
            previous_positions=None,
            target_body_rows=s1_target,
            available_bank_ids=avail_banks,
        )
        stage_logs: List[Dict[str, Any]] = [
            {
                "layer": anchor,
                "active_rows": int(len(pos_np)),
                "body_rows": int(body_mask[pos_np].sum()),
                "body_fraction": round(int(body_mask[pos_np].sum()) / max(1, body_count), 4),
            }
        ]

        h = h_anchor[:, mx.array(pos_np, dtype=mx.int32), :]
        pli_pos = self._compute_ple_for_positions(ids_np, pos_np)
        if not is_progressive:
            h_anchor = None
            front.opaque["h_anchor"] = None
        mx.eval(h)

        # ---- Sparse Middle Layers: anchor + 1 .. first_kv_shared_layer - 1 ----
        history: Dict[int, Tuple[mx.array, mx.array, np.ndarray]] = {}
        bank_rebuild_s = 0.0
        backfill_s = 0.0
        middle_layer_rows = 0
        last_swa_idx = max(topo.kv_sliding_layers) if topo.kv_sliding_layers else -1
        last_swa_full_kv: Optional[Tuple[mx.array, mx.array]] = None

        for i in range(anchor + 1, topo.first_kv_shared_layer):
            check_cancelled(cancel_event)
            middle_layer_rows += int(len(pos_np))
            t_rb = time.perf_counter()
            k_full, v_full = self._rebuild_layer_kv_from_bank(
                i, n, documents, bank_map, embed_dtype
            )
            bank_rebuild_s += time.perf_counter() - t_rb

            trigger_relay = is_progressive and (i == relay)
            pli_i = pli_pos[:, :, i, :] if pli_pos is not None else None
            h, k_full, v_full, k_pos, v_pos, s_relay = self._run_selected_layer(
                i,
                h,
                pos_np,
                k_full,
                v_full,
                pli_i,
                query_positions_np=q_pos_np if trigger_relay else None,
            )
            mx.eval(h, k_full, v_full, k_pos, v_pos)
            if s_relay is not None:
                mx.eval(s_relay)

            _populate_layer_cache(
                cache[i],
                k_full,
                v_full,
                is_sliding=not topo.is_global(i),
                sliding_window=topo.sliding_window,
                total_len=n,
            )

            if not minimal_cone and topo.has_kv_sharing and i == last_swa_idx:
                last_swa_full_kv = (k_full, v_full)

            if is_progressive and i <= relay:
                history[i] = (k_pos, v_pos, pos_np.copy())

            del k_full, v_full

            # ---- Stage-2 Progressive Promotion & Exact Causal Backfill ----
            if trigger_relay:
                t_bf = time.perf_counter()
                assert s_relay is not None
                s2_scores = (
                    score_anchor_np
                    if promote_from_front
                    else np.asarray(s_relay, dtype=np.float32)
                )
                new_pos_np, added_np = select_active_positions(
                    seq_len=n,
                    documents=documents,
                    scores=s2_scores,
                    fraction=fractions[-1],
                    cfg=cfg,
                    previous_positions=pos_np,
                    target_body_rows=cfg.target_body_rows,
                    available_bank_ids=avail_banks,
                )

                if len(added_np) > 0:
                    assert h_anchor is not None
                    promoted = h_anchor[:, mx.array(added_np, dtype=mx.int32), :]
                    pli_added = self._compute_ple_for_positions(ids_np, added_np)

                    for t in range(anchor + 1, i + 1):
                        check_cancelled(cancel_event)
                        middle_layer_rows += int(len(added_np))
                        t_rb2 = time.perf_counter()
                        kk, vv = self._rebuild_layer_kv_from_bank(
                            t, n, documents, bank_map, embed_dtype
                        )
                        bank_rebuild_s += time.perf_counter() - t_rb2

                        old_k, old_v, old_p = history[t]
                        old_p_mx = mx.array(old_p, dtype=mx.int32)
                        kk[:, :, old_p_mx, :] = old_k
                        vv[:, :, old_p_mx, :] = old_v

                        pli_t = pli_added[:, :, t, :] if pli_added is not None else None
                        promoted, kk, vv, add_k, add_v, _ = self._run_selected_layer(
                            t, promoted, added_np, kk, vv, pli_t, query_positions_np=None
                        )
                        mx.eval(promoted, add_k, add_v)

                        slot = cache[t]
                        if topo.is_global(t):
                            add_mx = mx.array(added_np, dtype=mx.int32)
                            slot.keys[:, :, add_mx, :] = add_k
                            slot.values[:, :, add_mx, :] = add_v
                        else:
                            if not minimal_cone and t == last_swa_idx and last_swa_full_kv is not None:
                                add_mx = mx.array(added_np, dtype=mx.int32)
                                last_swa_full_kv[0][:, :, add_mx, :] = add_k
                                last_swa_full_kv[1][:, :, add_mx, :] = add_v
                            win_start = max(0, n - topo.sliding_window)
                            keep = added_np >= win_start
                            if np.any(keep):
                                local_keep = np.flatnonzero(keep)
                                cp = added_np[keep] - win_start
                                lk_mx = mx.array(local_keep, dtype=mx.int32)
                                cp_mx = mx.array(cp, dtype=mx.int32)
                                slot.keys[:, :, cp_mx, :] = add_k[:, :, lk_mx, :]
                                slot.values[:, :, cp_mx, :] = add_v[:, :, lk_mx, :]
                        del kk, vv

                    merged = mx.zeros((1, len(new_pos_np), h.shape[-1]), dtype=h.dtype)
                    idx_old = mx.array(np.searchsorted(new_pos_np, pos_np), dtype=mx.int32)
                    idx_add = mx.array(np.searchsorted(new_pos_np, added_np), dtype=mx.int32)
                    merged[:, idx_old, :] = h
                    merged[:, idx_add, :] = promoted
                    h = merged

                    if pli_pos is not None and pli_added is not None:
                        merged_pli = mx.zeros(
                            (1, len(new_pos_np), pli_pos.shape[2], pli_pos.shape[3]),
                            dtype=pli_pos.dtype,
                        )
                        merged_pli[:, idx_old, :, :] = pli_pos
                        merged_pli[:, idx_add, :, :] = pli_added
                        pli_pos = merged_pli

                    pos_np = new_pos_np
                    mx.eval(h)
                    del promoted, pli_added

                stage_logs.append(
                    {
                        "layer": i,
                        "active_rows": int(len(pos_np)),
                        "body_rows": int(body_mask[pos_np].sum()),
                        "body_fraction": round(int(body_mask[pos_np].sum()) / max(1, body_count), 4),
                        "promoted_rows": int(len(added_np)),
                    }
                )
                history.clear()
                h_anchor = None
                front.opaque["h_anchor"] = None
                backfill_s += time.perf_counter() - t_bf

        t_middle_done = time.perf_counter()
        check_cancelled(cancel_event)

        # ---- Shared-KV Tail Layers (L24..L41 on E4B, L15..L34 on E2B) ----
        assert int(pos_np[-1]) == n - 1, "Final prompt token must remain active."
        if topo.has_kv_sharing:
            if minimal_cone:
                h_last = h[:, -1:, :]
                pli_last = pli_pos[:, -1:, :, :] if pli_pos is not None else None
                h_tail = self._run_shared_tail_one_row(h_last, pli_last, cache, n)
                tail_layer_rows = topo.num_kv_shared_layers
            else:
                h_tail = self._run_shared_tail_active_rows(
                    h, pos_np, pli_pos, cache, n, last_swa_full_kv
                )
                tail_layer_rows = topo.num_kv_shared_layers * int(len(pos_np))
        else:
            h_tail = h[:, -1:, :]
            tail_layer_rows = 0

        del last_swa_full_kv, pli_pos, h
        last_logits = self._lm_head_last(h_tail)
        mx.eval(last_logits)
        t_end = time.perf_counter()
        mem = get_memory_snapshot()

        front_layer_rows = n * (anchor + 1)
        stats = PrefillStats(
            method=cfg.method,
            prompt_tokens=n,
            body_tokens=body_count,
            prefill_s=t_end - t_start,
            front_s=front.front_s,
            middle_s=(t_middle_done - t_front_done) - backfill_s,
            backfill_s=backfill_s,
            tail_s=t_end - t_middle_done,
            bank_rebuild_s=bank_rebuild_s,
            minimal_cone=minimal_cone,
            anchor_layer=anchor,
            relay_layer=relay,
            stage_body_rows=stage_logs,
            final_body_rows=int(body_mask[pos_np].sum()),
            total_layer_rows=front_layer_rows + middle_layer_rows + tail_layer_rows,
            middle_layer_rows=middle_layer_rows,
            tail_layer_rows=tail_layer_rows,
            peak_metal_gb=mem["metal_peak_gb"],
            active_metal_gb=mem["metal_active_gb"],
            swap_used_mb=mem["swap_used_mb"],
            route="redknot",
        )
        return last_logits, cache, stats

    def prefill_redknot(
        self,
        token_ids: Sequence[int],
        documents: Sequence[DocumentSpan],
        bank_map: Dict[str, DocumentBank],
        *,
        selection_cfg: Optional[SelectionConfig] = None,
        question_positions: Optional[Sequence[int]] = None,
        anchor_layer: Optional[int] = None,
        relay_layer: Optional[int] = None,
        minimal_cone: bool = True,
        promote_from_front: bool = False,
        adaptive_planner: Optional[Any] = None,
        adaptive_plan: Optional[Any] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[mx.array, List[Any], PrefillStats]:
        """Execute RedKnot-Anchor Hybrid Hot/Warm sparse prefill on Apple Silicon MLX."""
        cfg = SelectionConfig() if selection_cfg is None else selection_cfg
        if cfg.method == "full":
            return self.prefill_full_native(token_ids, cancel_event=cancel_event)
        if cfg.method == "full_compact":
            return self.prefill_full_tail_compact(token_ids, cancel_event=cancel_event)

        n = len(token_ids)
        q_pos_np = (
            default_question_positions(n, documents)
            if question_positions is None
            else np.asarray(question_positions, dtype=np.int32)
        )
        need_scores = cfg.method in ("progressive12", "progressive20", "progressive30", "onestage12") or (
            adaptive_planner is not None
        )
        front = self.prefill_front_and_score(
            token_ids,
            q_pos_np,
            anchor_layer=anchor_layer,
            need_scores=need_scores,
            cancel_event=cancel_event,
        )
        if adaptive_planner is not None and adaptive_plan is not None and front.anchor_scores is not None:
            adaptive_plan = adaptive_planner.adapt_budget_from_anchor(
                adaptive_plan,
                anchor_scores=front.anchor_scores,
                documents=documents,
                prompt_tokens=n,
                has_kv_sharing=self.topology.has_kv_sharing,
            )
            cfg = adaptive_plan.selection_cfg

        return self.prefill_hybrid_tail(
            front,
            documents,
            bank_map,
            selection_cfg=cfg,
            question_positions=q_pos_np,
            relay_layer=relay_layer,
            minimal_cone=minimal_cone,
            promote_from_front=promote_from_front,
            cancel_event=cancel_event,
        )

    # ------------------------------------------------------------------
    # Path 4: Prefix-Cached Continuation (for Prefix-First Auto-Routing)
    # ------------------------------------------------------------------
    def _prefill_with_prefix_cache(
        self, token_ids: Sequence[int], prefix_len: int
    ) -> Tuple[mx.array, List[Any], PrefillStats]:
        """Reuse warm prefix cache up to ``prefix_len`` and compute only the new suffix."""
        assert self._warm_prefix_cache is not None
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        ids = [int(t) for t in token_ids]
        n = len(ids)
        # Note: RotatingKVCache cannot be trimmed once offset >= max_size, so we only
        # reuse prefix cache when exact prompt extends the previous prompt (no rollback needed)
        # OR every cache layer is trimmable.
        cache = self._warm_prefix_cache
        cur_offset = cache[0].offset if cache else 0
        if prefix_len < cur_offset:
            trim_n = cur_offset - prefix_len
            if all(c.is_trimmable() for c in cache):
                for c in cache:
                    c.trim(trim_n)
            else:
                # RotatingKVCache past sliding window cannot roll back -> fallback clean
                return self.prefill_full_tail_compact(token_ids)

        if prefix_len >= n:
            # Exact repeat: re-run last token cleanly if trimmable, else full_compact
            return self.prefill_full_tail_compact(token_ids)

        suffix = ids[prefix_len:]
        logits = None
        for s in range(0, len(suffix), self.chunk_size):
            e = min(len(suffix), s + self.chunk_size)
            chunk = mx.array(suffix[s:e], dtype=mx.int32)[None]
            logits = self.outer_model(chunk, cache=cache)
            mx.eval(logits, [c.state for c in cache])
        last_logits = logits[0, -1, :]
        mx.eval(last_logits)
        dt = time.perf_counter() - t0
        mem = get_memory_snapshot()

        topo = self.topology
        stats = PrefillStats(
            method="prefix_cache",
            prompt_tokens=n,
            body_tokens=n,
            prefill_s=dt,
            minimal_cone=False,
            anchor_layer=topo.default_anchor_layer,
            relay_layer=topo.default_relay_layer,
            final_body_rows=len(suffix),
            total_layer_rows=len(suffix) * topo.num_hidden_layers,
            peak_metal_gb=mem["metal_peak_gb"],
            active_metal_gb=mem["metal_active_gb"],
            swap_used_mb=mem["swap_used_mb"],
            route="prefix_cache",
            prefix_match_tokens=prefix_len,
        )
        return last_logits, cache, stats

    # ------------------------------------------------------------------
    # Unified Native Decode + Anti-Rumination Guard
    # ------------------------------------------------------------------
    def decode(
        self,
        first_logits: mx.array,
        cache: List[Any],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        anti_rumination: bool = True,
        max_thought_tokens: Optional[int] = None,
        early_close_answer_tokens: int = 128,
        start_in_thought: bool = False,
        on_token: Optional[Callable[[int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[List[int], float, str, Optional[RuminationEvent]]:
        """Run native mlx-lm Metal token-by-token decode from finalized KV cache."""
        t0 = time.perf_counter()
        generated: List[int] = []
        stop_reason = "length"
        logits = first_logits

        guard = OnlineRuminationGuard(
            enabled=anti_rumination and bool(self.thought_end_ids),
            thought_start_ids=self.thought_start_ids,
            thought_end_ids=self.thought_end_ids,
            max_thought_tokens=max_thought_tokens,
        )
        guard.reset(start_in_thought=start_in_thought)
        rumination_event: Optional[RuminationEvent] = None
        remaining_after_close: Optional[int] = None

        for step in range(max_tokens):
            check_cancelled(cancel_event)
            if temperature <= 0.0:
                tok_mx = mx.argmax(logits, axis=-1)
            else:
                tok_mx = mx.random.categorical(logits / float(temperature))
            mx.eval(tok_mx)
            tok_id = int(tok_mx.item())
            generated.append(tok_id)
            if on_token is not None:
                on_token(tok_id)

            if tok_id in self.eos_ids:
                stop_reason = "stop"
                break

            if remaining_after_close is not None:
                remaining_after_close -= 1
                if remaining_after_close <= 0:
                    stop_reason = "early_close_cap"
                    break

            if step + 1 >= max_tokens:
                break

            # Online Thinking anti-rumination Early-Close check
            ev = guard.observe(tok_id, step)
            if ev is not None and self.thought_end_ids:
                rumination_event = ev
                close_id = self.thought_end_ids[0]
                # Feed current token + closing thought token cleanly into KV cache
                pair = mx.array([[tok_id, close_id]], dtype=mx.int32)
                logits = self.outer_model(pair, cache=cache)[0, -1, :]
                mx.eval(logits)
                generated.append(close_id)
                if on_token is not None:
                    on_token(close_id)
                remaining_after_close = early_close_answer_tokens
                continue

            next_in = mx.array([[tok_id]], dtype=mx.int32)
            logits = self.outer_model(next_in, cache=cache)[0, -1, :]
            mx.eval(logits)

        decode_s = time.perf_counter() - t0
        return generated, decode_s, stop_reason, rumination_event

    def generate(
        self,
        token_ids: Sequence[int],
        *,
        documents: Sequence[DocumentSpan] = (),
        bank_map: Optional[Dict[str, DocumentBank]] = None,
        selection_cfg: Optional[SelectionConfig] = None,
        question_positions: Optional[Sequence[int]] = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        minimal_cone: bool = True,
        anti_rumination: bool = True,
        use_router: bool = False,
        keep_prefix_cache: bool = False,
        on_token: Optional[Callable[[int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> GenerationResult:
        """End-to-end prefill (routed or explicit) + native decode with full telemetry."""
        bank_map = bank_map or {}
        n = len(token_ids)
        doc_tokens = sum(d.length for d in documents if d.is_warm_reusable and d.doc_id in bank_map)
        bank_hit_frac = doc_tokens / max(1, n)

        decision: Optional[RouteDecision] = None
        if use_router:
            decision = self.router.decide(
                token_ids,
                has_warm_prefix_cache=self._warm_prefix_cache is not None,
                bank_hit_fraction=bank_hit_frac,
            )
            if decision.route == "prefix_cache":
                first_logits, cache, pstats = self._prefill_with_prefix_cache(
                    token_ids, decision.prefix_match_tokens
                )
            elif decision.route == "redknot" and any(
                d.is_warm_reusable and d.doc_id in bank_map for d in documents
            ):
                first_logits, cache, pstats = self.prefill_redknot(
                    token_ids,
                    documents,
                    bank_map,
                    selection_cfg=selection_cfg,
                    question_positions=question_positions,
                    minimal_cone=minimal_cone,
                    cancel_event=cancel_event,
                )
            else:
                first_logits, cache, pstats = self.prefill_full_tail_compact(
                    token_ids, cancel_event=cancel_event
                )
        else:
            cfg = SelectionConfig() if selection_cfg is None else selection_cfg
            if cfg.method == "full":
                first_logits, cache, pstats = self.prefill_full_native(
                    token_ids, cancel_event=cancel_event
                )
            elif cfg.method == "full_compact" or not documents:
                first_logits, cache, pstats = self.prefill_full_tail_compact(
                    token_ids, cancel_event=cancel_event
                )
            else:
                first_logits, cache, pstats = self.prefill_redknot(
                    token_ids,
                    documents,
                    bank_map,
                    selection_cfg=cfg,
                    question_positions=question_positions,
                    minimal_cone=minimal_cone,
                    cancel_event=cancel_event,
                )

        # Detect if prompt already opens a thinking block
        start_in_thought = bool(
            self.thought_start_ids
            and len(token_ids) >= 1
            and int(token_ids[-1]) in self.thought_start_ids
        )
        out_ids, decode_s, stop_reason, rum_ev = self.decode(
            first_logits,
            cache,
            max_tokens=max_tokens,
            temperature=temperature,
            anti_rumination=anti_rumination,
            start_in_thought=start_in_thought,
            on_token=on_token,
            cancel_event=cancel_event,
        )

        if keep_prefix_cache:
            self._warm_prefix_cache = cache
            self.router.update_warm_prefix(list(token_ids) + out_ids)
        else:
            del cache
            mx.clear_cache()

        text = self.tokenizer.decode(out_ids, skip_special_tokens=True) if self.tokenizer else ""
        # TTFT is prefill time (first token is already sampled from first_logits)
        ttft_s = pstats.prefill_s
        total_s = ttft_s + decode_s
        decode_tok_s = (max(0, len(out_ids) - 1) / decode_s) if decode_s > 0 else 0.0

        return GenerationResult(
            text=text,
            token_ids=out_ids,
            ttft_s=ttft_s,
            decode_s=decode_s,
            total_s=total_s,
            decode_tok_s=decode_tok_s,
            stop_reason=stop_reason,
            prefill_stats=pstats,
            rumination_event=rum_ev,
            route_decision=decision,
        )
