"""Qwen3.8-27B / Qwen3.5 (Gated DeltaNet + Full Attention) non-prefix KV + Affine State engine.

Exploits the exact right-linear affine structure of Gated DeltaNet recurrence:
    S_t = S_{t-1} @ (g_t * (I - beta_t * k_t k_t^T)) + beta_t * v_t k_t^T
        = S_{t-1} @ M_t + B_t

Composing across any chunk d of length L gives a fixed-size affine summary:
    S_end(S_in) = S_in @ M_d + B_d,
where:
  - B_d = S_d(0) is the offline chunk-end recurrent state [Hv, Dv, Dk]
  - M_d = M_1 M_2 ... M_L is computed in ONE native ``gated_delta_update`` kernel call
    by passing ``v = zeros`` and ``state_in = eye(Dk)`` (zero custom GPU shaders!)
  - Fast-decay heads with ``max(|M_d[h]|) < prune_eps`` are pruned (0 bytes stored).

At query time (0% prefix hit):
  1. Dense front ``L0..L_anchor`` (``L0..L3`` = 6.25% of Qwen3.8-27B) computes pure-question
     scores at the first Full-Attention layer.
  2. Unselected distractor chunks skip 100% of QKV, conv1d, DeltaNet scan, and 17408-dim MLP
     via O(1) affine state composition ``S = S @ M_d + B_d`` (48 DeltaNet layers) and
     Pre-pRoPE KV relocation (16 Full-Attention layers).
  3. High-scoring evidence chunks + user question run contiguously through native DeltaNet
     and Full-Attention layers (preserving exact conv1d & recurrence continuity), handing
     off directly to stock mlx-lm decode!
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask, create_ssm_mask, scaled_dot_product_attention
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from .attention import score_queries_causal, sparse_position_attention
from .engine import PrefillStats, get_memory_snapshot
from .quant import QuantPayload, pack_kv, unpack_kv
from .rope import RopeSpec, apply_rope_at_positions, apply_rope_contiguous, extract_rope_spec
from .selector import DocumentSpan, SelectionConfig, default_question_positions, select_active_positions


@dataclass(frozen=True)
class Qwen35Topology:
    """Auto-discovered architectural topology for Qwen3.8 / Qwen3.5 hybrid models."""

    model_type: str
    num_hidden_layers: int
    full_attention_interval: int
    linear_layers: Tuple[int, ...]
    full_attention_layers: Tuple[int, ...]
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    partial_rotary_factor: float
    max_position_embeddings: int
    num_experts: int

    @property
    def default_anchor_layer(self) -> int:
        return self.full_attention_layers[0] if self.full_attention_layers else 0

    @property
    def default_relay_layer(self) -> int:
        if len(self.full_attention_layers) >= 4:
            return self.full_attention_layers[len(self.full_attention_layers) // 3]
        return self.full_attention_layers[-1] if self.full_attention_layers else 0

    @property
    def stored_full_layers(self) -> Tuple[int, ...]:
        return tuple(i for i in self.full_attention_layers if i > self.default_anchor_layer)

    @property
    def stored_linear_layers(self) -> Tuple[int, ...]:
        return tuple(i for i in self.linear_layers if i > self.default_anchor_layer)

    def estimate_chunk_bank_mb(
        self, chunk_tokens: int = 4096, *, full_bits: int = 8, state_bits: int = 8, active_m_ratio: float = 0.5
    ) -> float:
        """Estimate compact bank disk size (MB) for one chunk of ``chunk_tokens``."""
        # Full-attention Pre-pRoPE KV (scales linearly with chunk_tokens)
        n_full = len(self.stored_full_layers)
        full_b_per_elem = 2.0 if full_bits == 16 else (1.0625 if full_bits == 8 else 0.5625)
        full_bytes = n_full * 2 * self.num_key_value_heads * self.head_dim * full_b_per_elem * chunk_tokens

        # Gated DeltaNet fixed-size affine summaries (independent of chunk_tokens!)
        n_lin = len(self.stored_linear_layers)
        st_b = 2.0 if state_bits == 16 else 1.0625
        b_bytes = self.linear_num_value_heads * self.linear_value_head_dim * self.linear_key_head_dim * st_b
        m_bytes = self.linear_num_value_heads * self.linear_key_head_dim * self.linear_key_head_dim * st_b * active_m_ratio
        conv_dim = 2 * self.linear_num_key_heads * self.linear_key_head_dim + self.linear_num_value_heads * self.linear_value_head_dim
        conv_bytes = (self.linear_conv_kernel_dim - 1) * conv_dim * 2.0
        lin_bytes = n_lin * (b_bytes + m_bytes + conv_bytes)
        return (full_bytes + lin_bytes) / (1024.0 * 1024.0)

    def summary(self) -> str:
        mb_4k = self.estimate_chunk_bank_mb(4096, full_bits=8, state_bits=8)
        return (
            f"Qwen35Topology({self.model_type}): {self.num_hidden_layers}L "
            f"({len(self.linear_layers)} GatedDeltaNet + {len(self.full_attention_layers)} FullAttn, "
            f"ratio={self.full_attention_interval-1}:1) | anchor=L{self.default_anchor_layer} | "
            f"Full(H={self.num_attention_heads}, KV={self.num_key_value_heads}, D={self.head_dim}, pRoPE={self.partial_rotary_factor}) | "
            f"GDN(Hk={self.linear_num_key_heads}, Hv={self.linear_num_value_heads}, Dk={self.linear_key_head_dim}, Dv={self.linear_value_head_dim}, conv={self.linear_conv_kernel_dim}) | "
            f"Est 4K chunk bank={mb_4k:.1f} MB (INT8)"
        )


def unwrap_qwen35(model: Any) -> Tuple[Any, Any, Any]:
    """Return ``(outer_model, text_lm, text_backbone)`` for Qwen3.5 / Qwen3.8 models."""
    if hasattr(model, "language_model"):
        text_lm = model.language_model
        text_backbone = text_lm.model
        return model, text_lm, text_backbone
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model, model, model.model
    raise TypeError(f"Expected Qwen3_5 model, got {type(model).__name__}")


def inspect_qwen35_topology(model: Any) -> Qwen35Topology:
    _, text_lm, text = unwrap_qwen35(model)
    args = text_lm.args
    lin_layers = tuple(i for i, l in enumerate(text.layers) if getattr(l, "is_linear", False))
    full_layers = tuple(i for i, l in enumerate(text.layers) if not getattr(l, "is_linear", False))
    return Qwen35Topology(
        model_type=str(getattr(args, "model_type", "qwen3_5_text")),
        num_hidden_layers=int(args.num_hidden_layers),
        full_attention_interval=int(args.full_attention_interval),
        linear_layers=lin_layers,
        full_attention_layers=full_layers,
        hidden_size=int(args.hidden_size),
        intermediate_size=int(args.intermediate_size),
        num_attention_heads=int(args.num_attention_heads),
        num_key_value_heads=int(args.num_key_value_heads),
        head_dim=int(args.head_dim),
        linear_num_key_heads=int(args.linear_num_key_heads),
        linear_num_value_heads=int(args.linear_num_value_heads),
        linear_key_head_dim=int(args.linear_key_head_dim),
        linear_value_head_dim=int(args.linear_value_head_dim),
        linear_conv_kernel_dim=int(args.linear_conv_kernel_dim),
        partial_rotary_factor=float(getattr(args, "partial_rotary_factor", 0.25)),
        max_position_embeddings=int(getattr(args, "max_position_embeddings", 262144)),
        num_experts=int(getattr(args, "num_experts", 0)),
    )


@dataclass
class DeltaNetAffineSummary:
    """Compact fixed-size affine state operator ``S_out = S_in @ M + B`` for one chunk."""

    B: QuantPayload  # packed [Hv, Dv, Dk]
    M_active: Optional[QuantPayload]  # packed [Hv_active, Dk, Dk] or None if all pruned
    active_heads: np.ndarray  # sorted int32 indices of heads with non-zero M
    conv_tail: mx.array  # [conv_kernel_size - 1, conv_dim]
    num_v_heads: int
    dk: int
    dv: int

    @property
    def pruned_fraction(self) -> float:
        return 1.0 - (len(self.active_heads) / max(1, self.num_v_heads))


def compute_chunk_affine_operator(
    gdn_layer: Any,
    inputs: mx.array,
    *,
    conv_state_in: Optional[mx.array] = None,
    state_bits: int = 16,
    group_size: int = 64,
    prune_eps: float = 1e-4,
) -> Tuple[mx.array, DeltaNetAffineSummary]:
    """Run one ``GatedDeltaNet`` layer from ``S_in = 0`` and extract exact ``(B_d, M_d, conv_tail)``.

    Computes ``M_d = prod_{t=1}^L g_t (I - beta_t k_t k_t^T)`` using the layer's own native
    ``gated_delta_update`` kernel with ``v = 0`` and ``state_in = eye(Dk)`` (zero custom shaders!).
    """
    B_sz, S, _ = inputs.shape
    assert B_sz == 1, "compute_chunk_affine_operator expects batch size 1"

    qkv = gdn_layer.in_proj_qkv(inputs)
    z = gdn_layer.in_proj_z(inputs).reshape(1, S, gdn_layer.num_v_heads, gdn_layer.head_v_dim)
    b = gdn_layer.in_proj_b(inputs)
    a = gdn_layer.in_proj_a(inputs)

    n_keep = gdn_layer.conv_kernel_size - 1
    if conv_state_in is not None:
        conv_state = conv_state_in
    else:
        conv_state = mx.zeros((1, n_keep, gdn_layer.conv_dim), dtype=inputs.dtype)

    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    conv_tail = mx.contiguous(conv_input[0, -n_keep:, :])  # (n_keep, conv_dim)
    conv_out = nn.silu(gdn_layer.conv1d(conv_input))

    q, k, v = [
        t.reshape(1, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn_layer.key_dim, 2 * gdn_layer.key_dim], -1),
            [gdn_layer.num_k_heads, gdn_layer.num_k_heads, gdn_layer.num_v_heads],
            [gdn_layer.head_k_dim, gdn_layer.head_k_dim, gdn_layer.head_v_dim],
        )
    ]
    q, k = normalize_qk(q, k, inv_scale=gdn_layer.head_k_dim**-0.5, eps=1e-6)

    # 1. Standard offline forward pass from S_in = 0 -> gives output & exact B_d
    out_raw, state_B = gated_delta_update(
        q, k, v, a, b, gdn_layer.A_log, gdn_layer.dt_bias, state=None, mask=None, use_kernel=True
    )
    out = gdn_layer.norm(out_raw, z)
    out = gdn_layer.out_proj(out.reshape(1, S, -1))

    # 2. Exact transition matrix M_d via the SAME native kernel: v=0, state_in=eye(Dk)!
    hv = gdn_layer.num_v_heads
    dk = gdn_layer.head_k_dim
    dv = gdn_layer.head_v_dim
    eye = mx.broadcast_to(mx.eye(dk, dtype=mx.float32)[None, None], (1, hv, dk, dk))
    v_zero = mx.zeros((1, S, hv, dk), dtype=v.dtype)
    _, state_M = gated_delta_update(
        q, k, v_zero, a, b, gdn_layer.A_log, gdn_layer.dt_bias, state=eye, mask=None, use_kernel=True
    )

    # Prune fast-decay heads whose M_d norm is below prune_eps (0 storage cost!)
    m_mat = state_M[0]  # (Hv, Dk, Dk)
    b_mat = state_B[0]  # (Hv, Dv, Dk)
    head_max = mx.max(mx.abs(m_mat), axis=(1, 2))
    mx.eval(out, b_mat, m_mat, head_max, conv_tail)

    hm_np = np.asarray(head_max, dtype=np.float32)
    active_heads = np.flatnonzero(hm_np >= prune_eps).astype(np.int32)

    gs = min(group_size, dk)
    b_pay = pack_kv(b_mat.astype(mx.float32) if state_bits == 16 else b_mat.astype(mx.bfloat16), bits=state_bits, group_size=gs)
    if len(active_heads) > 0:
        ah_mx = mx.array(active_heads, dtype=mx.int32)
        m_sel = m_mat[ah_mx]
        m_pay: Optional[QuantPayload] = pack_kv(
            m_sel.astype(mx.float32) if state_bits == 16 else m_sel.astype(mx.bfloat16),
            bits=state_bits,
            group_size=gs,
        )
    else:
        m_pay = None

    summary = DeltaNetAffineSummary(
        B=b_pay,
        M_active=m_pay,
        active_heads=active_heads,
        conv_tail=conv_tail,
        num_v_heads=hv,
        dk=dk,
        dv=dv,
    )
    return out, summary


def compose_deltanet_state(
    state_in: Optional[mx.array],
    summary: DeltaNetAffineSummary,
    *,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Apply exact O(1) affine state transition ``S_out = S_in @ M_d + B_d``."""
    b_mat = unpack_kv(summary.B, dtype=mx.float32)  # (Hv, Dv, Dk)
    if state_in is None or summary.M_active is None or len(summary.active_heads) == 0:
        return b_mat[None].astype(dtype)

    s_prev = state_in[0].astype(mx.float32)  # (Hv, Dv, Dk)
    m_act = unpack_kv(summary.M_active, dtype=mx.float32)  # (Hv_act, Dk, Dk)
    if len(summary.active_heads) == summary.num_v_heads:
        s_out = mx.matmul(s_prev, m_act) + b_mat
    else:
        ah_mx = mx.array(summary.active_heads, dtype=mx.int32)
        s_out = mx.array(b_mat)
        s_out[ah_mx] = mx.matmul(s_prev[ah_mx], m_act) + b_mat[ah_mx]
    return s_out[None].astype(dtype)


@dataclass
class Qwen35ChunkBank:
    """Offline compact bank for one document chunk on Qwen3.8 / Qwen3.5."""

    num_tokens: int
    full_kv: Dict[Tuple[int, str], QuantPayload]  # (layer_idx, "k"|"v") Pre-pRoPE
    delta_summaries: Dict[int, DeltaNetAffineSummary]  # layer_idx -> (B_d, M_d, conv_tail)
    metadata: Dict[str, Any] = field(default_factory=dict)


def capture_qwen35_bank(
    model: Any,
    token_ids: Sequence[int],
    *,
    full_bits: int = 8,
    state_bits: int = 8,
    group_size: int = 64,
    prune_eps: float = 1e-4,
) -> Tuple[Qwen35ChunkBank, float]:
    """Pre-encode one document chunk offline for Qwen3.8 / Qwen3.5."""
    t0 = time.perf_counter()
    _, text_lm, text = unwrap_qwen35(model)
    topo = inspect_qwen35_topology(model)
    ids = [int(t) for t in token_ids]
    n = len(ids)

    x = mx.array(ids, dtype=mx.int32)[None]
    h = text.embed_tokens(x)
    fa_mask = create_attention_mask(h, None)

    full_kv: Dict[Tuple[int, str], QuantPayload] = {}
    delta_summaries: Dict[int, DeltaNetAffineSummary] = {}
    anchor = topo.default_anchor_layer

    for i, layer in enumerate(text.layers):
        normed = layer.input_layernorm(h)
        if layer.is_linear:
            if i > anchor:
                r, summary = compute_chunk_affine_operator(
                    layer.linear_attn,
                    normed,
                    state_bits=state_bits,
                    group_size=group_size,
                    prune_eps=prune_eps,
                )
                delta_summaries[i] = summary
            else:
                r = layer.linear_attn(normed, mask=None, cache=None)
        else:
            attn = layer.self_attn
            B, L, _ = normed.shape
            q_proj_out = attn.q_proj(normed)
            q_raw, gate = mx.split(
                q_proj_out.reshape(B, L, attn.num_attention_heads, -1), 2, axis=-1
            )
            gate = gate.reshape(B, L, -1)
            k_pre = attn.k_norm(attn.k_proj(normed).reshape(B, L, attn.num_key_value_heads, -1))
            v_pre = attn.v_proj(normed).reshape(B, L, attn.num_key_value_heads, -1)

            if i > anchor:
                gs = min(group_size, attn.head_dim)
                full_kv[(i, "k")] = pack_kv(k_pre[0], bits=full_bits, group_size=gs)
                full_kv[(i, "v")] = pack_kv(v_pre[0], bits=full_bits, group_size=gs)

            q_rot = attn.rope(attn.q_norm(q_raw).transpose(0, 2, 1, 3))
            k_rot = attn.rope(k_pre.transpose(0, 2, 1, 3))
            v_t = v_pre.transpose(0, 2, 1, 3)
            out_a = scaled_dot_product_attention(q_rot, k_rot, v_t, cache=None, scale=attn.scale, mask=fa_mask)
            r = attn.o_proj(out_a.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate))

        h = h + r
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        mx.eval(h)

    dt = time.perf_counter() - t0
    bank = Qwen35ChunkBank(
        num_tokens=n,
        full_kv=full_kv,
        delta_summaries=delta_summaries,
        metadata={
            "schema": "redknot_qwen35_v1",
            "num_tokens": n,
            "full_bits": full_bits,
            "state_bits": state_bits,
            "group_size": group_size,
            "anchor_layer": anchor,
        },
    )
    return bank, dt


def save_qwen35_bank(bank: Qwen35ChunkBank, path: Path) -> int:
    """Persist a :class:`Qwen35ChunkBank` atomically to ``.safetensors``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, mx.array] = {}
    full_specs: Dict[str, Any] = {}
    delta_specs: Dict[str, Any] = {}

    for (layer_idx, kind), pay in bank.full_kv.items():
        prefix = f"f{layer_idx}.{kind}"
        full_specs[prefix] = {
            "layer": layer_idx,
            "kind": kind,
            "bits": pay.bits,
            "group_size": pay.group_size,
            "n_parts": len(pay.parts),
        }
        for p_idx, arr in enumerate(pay.parts):
            arrays[f"{prefix}.p{p_idx}"] = arr

    for layer_idx, summ in bank.delta_summaries.items():
        prefix = f"d{layer_idx}"
        delta_specs[prefix] = {
            "layer": layer_idx,
            "num_v_heads": summ.num_v_heads,
            "dk": summ.dk,
            "dv": summ.dv,
            "b_bits": summ.B.bits,
            "b_gs": summ.B.group_size,
            "b_parts": len(summ.B.parts),
            "has_m": summ.M_active is not None,
            "m_bits": summ.M_active.bits if summ.M_active is not None else 0,
            "m_gs": summ.M_active.group_size if summ.M_active is not None else 0,
            "m_parts": len(summ.M_active.parts) if summ.M_active is not None else 0,
            "active_heads": summ.active_heads.tolist(),
        }
        for p_idx, arr in enumerate(summ.B.parts):
            arrays[f"{prefix}.B.p{p_idx}"] = arr
        if summ.M_active is not None:
            for p_idx, arr in enumerate(summ.M_active.parts):
                arrays[f"{prefix}.M.p{p_idx}"] = arr
        arrays[f"{prefix}.conv"] = summ.conv_tail

    meta = {
        "redknot_qwen35_meta": json.dumps(
            {
                "metadata": bank.metadata,
                "full_specs": full_specs,
                "delta_specs": delta_specs,
            },
            separators=(",", ":"),
        )
    }
    tmp = path.with_suffix(f".tmp.{os.getpid()}.safetensors")
    mx.save_safetensors(str(tmp), arrays, metadata=meta)
    os.replace(tmp, path)
    return path.stat().st_size


def load_qwen35_bank(path: Path) -> Tuple[Qwen35ChunkBank, float]:
    """Load a :class:`Qwen35ChunkBank` from ``.safetensors`` via zero-copy mmap."""
    t0 = time.perf_counter()
    arrays, meta = mx.load(str(path), return_metadata=True)
    header = json.loads(meta["redknot_qwen35_meta"])

    full_kv: Dict[Tuple[int, str], QuantPayload] = {}
    for prefix, sp in header["full_specs"].items():
        parts = tuple(arrays[f"{prefix}.p{j}"] for j in range(sp["n_parts"]))
        full_kv[(int(sp["layer"]), str(sp["kind"]))] = QuantPayload(
            parts=parts,
            bits=int(sp["bits"]),
            group_size=int(sp["group_size"]),
        )

    delta_summaries: Dict[int, DeltaNetAffineSummary] = {}
    for prefix, sp in header["delta_specs"].items():
        b_parts = tuple(arrays[f"{prefix}.B.p{j}"] for j in range(sp["b_parts"]))
        b_pay = QuantPayload(
            parts=b_parts,
            bits=int(sp["b_bits"]),
            group_size=int(sp["b_gs"]),
        )
        m_pay: Optional[QuantPayload] = None
        if sp["has_m"]:
            m_parts = tuple(arrays[f"{prefix}.M.p{j}"] for j in range(sp["m_parts"]))
            m_pay = QuantPayload(
                parts=m_parts,
                bits=int(sp["m_bits"]),
                group_size=int(sp["m_gs"]),
            )
        delta_summaries[int(sp["layer"])] = DeltaNetAffineSummary(
            B=b_pay,
            M_active=m_pay,
            active_heads=np.asarray(sp["active_heads"], dtype=np.int32),
            conv_tail=arrays[f"{prefix}.conv"],
            num_v_heads=int(sp["num_v_heads"]),
            dk=int(sp["dk"]),
            dv=int(sp["dv"]),
        )

    bank = Qwen35ChunkBank(
        num_tokens=int(header["metadata"]["num_tokens"]),
        full_kv=full_kv,
        delta_summaries=delta_summaries,
        metadata=header["metadata"],
    )
    return bank, time.perf_counter() - t0


class Qwen35RedKnotEngine:
    """Adaptive non-prefix engine for Qwen3.8-27B / Qwen3.5 Gated DeltaNet hybrids."""

    def __init__(self, model: Any, tokenizer: Any, *, model_id: str = "qwen3.8-27b", chunk_size: int = 1024):
        self.outer_model, self.text_lm, self.text = unwrap_qwen35(model)
        mx.eval(self.outer_model.parameters())
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.topology = inspect_qwen35_topology(model)
        self.chunk_size = int(chunk_size)
        self._rope_specs: Dict[int, RopeSpec] = {
            i: extract_rope_spec(self.text.layers[i].self_attn.rope)
            for i in self.topology.full_attention_layers
        }

    def _lm_head_last(self, h_last: mx.array) -> mx.array:
        out = self.text.norm(h_last)
        if self.text_lm.args.tie_word_embeddings:
            logits = self.text.embed_tokens.as_linear(out)
        else:
            logits = self.text_lm.lm_head(out)
        return logits[0, -1, :]

    def prefill_full_native(self, token_ids: Sequence[int]) -> Tuple[mx.array, List[Any], PrefillStats]:
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        ids = [int(t) for t in token_ids]
        n = len(ids)
        cache = self.text_lm.make_cache()
        logits = None
        for s in range(0, n, self.chunk_size):
            e = min(n, s + self.chunk_size)
            logits = self.outer_model(mx.array(ids[s:e], dtype=mx.int32)[None], cache=cache)
            mx.eval(logits)
        last_logits = logits[0, -1, :]
        mx.eval(last_logits)
        dt = time.perf_counter() - t0
        mem = get_memory_snapshot()
        return (
            last_logits,
            cache,
            PrefillStats(
                method="full",
                prompt_tokens=n,
                body_tokens=n,
                prefill_s=dt,
                final_body_rows=n,
                total_layer_rows=n * self.topology.num_hidden_layers,
                peak_metal_gb=mem["metal_peak_gb"],
                active_metal_gb=mem["metal_active_gb"],
                swap_used_mb=mem["swap_used_mb"],
                route="full",
            ),
        )

    def _rebuild_full_kv(
        self,
        layer_idx: int,
        total_len: int,
        documents: Sequence[DocumentSpan],
        bank_map: Dict[str, Qwen35ChunkBank],
        dtype: mx.Dtype,
    ) -> Tuple[mx.array, mx.array]:
        attn = self.text.layers[layer_idx].self_attn
        n_kv = attn.num_key_value_heads
        d = attn.head_dim
        k_segs: List[mx.array] = []
        v_segs: List[mx.array] = []
        cursor = 0
        for doc in documents:
            if doc.start > cursor:
                gap = doc.start - cursor
                k_segs.append(mx.zeros((1, n_kv, gap, d), dtype=dtype))
                v_segs.append(mx.zeros((1, n_kv, gap, d), dtype=dtype))
            bank = bank_map[doc.doc_id]
            k_pre = unpack_kv(bank.full_kv[(layer_idx, "k")], dtype=dtype).transpose(1, 0, 2)[None]
            v_t = unpack_kv(bank.full_kv[(layer_idx, "v")], dtype=dtype).transpose(1, 0, 2)[None]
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

    def prefill_redknot(
        self,
        token_ids: Sequence[int],
        documents: Sequence[DocumentSpan],
        bank_map: Dict[str, Qwen35ChunkBank],
        *,
        selection_cfg: Optional[SelectionConfig] = None,
        question_positions: Optional[Sequence[int]] = None,
    ) -> Tuple[mx.array, List[Any], PrefillStats]:
        """Run chunk-adaptive non-prefix prefill on Qwen3.8 / Qwen3.5.

        Unselected document chunks skip all DeltaNet scans & MLPs via O(1) affine
        composition ``S = S @ M_d + B_d`` while selected chunks and non-doc spans
        execute contiguously and hand off cleanly to stock mlx-lm decode.
        """
        cfg = (
            SelectionConfig(
                method="onestage12",
                final_fraction=0.20,
                head_width=0,
                tail_width=0,
                last_tail_width=0,
                granularity="chunk",
            )
            if selection_cfg is None
            else selection_cfg
        )
        if cfg.method in ("full", "full_compact"):
            return self.prefill_full_native(token_ids)

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        topo = self.topology
        anchor = topo.default_anchor_layer
        ids_np = np.asarray(token_ids, dtype=np.int32)
        n = len(ids_np)
        q_pos_np = (
            default_question_positions(n, documents)
            if question_positions is None
            else np.asarray(question_positions, dtype=np.int32)
        )
        q_set = set(int(p) for p in q_pos_np)

        # ---- Stage 0: Dense Front L0 .. anchor (only 6.25% of 64L Qwen3.8-27B!) ----
        cache = self.text_lm.make_cache()
        h_chunks: List[mx.array] = []
        q_anchor_vecs: List[mx.array] = []
        q_anchor_pos: List[np.ndarray] = []

        for s in range(0, n, self.chunk_size):
            e = min(n, s + self.chunk_size)
            h = self.text.embed_tokens(mx.array(ids_np[s:e], dtype=mx.int32)[None])
            fa_mask = create_attention_mask(h, cache[anchor])
            ssm_mask = create_ssm_mask(h, cache[0]) if topo.linear_layers else None

            for i in range(anchor + 1):
                layer = self.text.layers[i]
                if i == anchor and not layer.is_linear:
                    local_q = [p - s for p in range(s, e) if p in q_set]
                    if local_q:
                        attn = layer.self_attn
                        lq_mx = mx.array(local_q, dtype=mx.int32)
                        x_q = layer.input_layernorm(h[:, lq_mx, :])
                        q_raw, _ = mx.split(
                            attn.q_proj(x_q).reshape(1, len(local_q), attn.num_attention_heads, -1),
                            2,
                            axis=-1,
                        )
                        p_glob = np.array([s + idx for idx in local_q], dtype=np.int32)
                        q_rot = apply_rope_at_positions(
                            attn.q_norm(q_raw).transpose(0, 2, 1, 3),
                            mx.array(p_glob, dtype=mx.int32),
                            attn.rope,
                            self._rope_specs[i],
                        )
                        q_anchor_vecs.append(q_rot)
                        q_anchor_pos.append(p_glob)
                mask = ssm_mask if layer.is_linear else fa_mask
                h = layer(h, mask=mask, cache=cache[i])
            mx.eval(h)
            h_chunks.append(h)

        h_anchor = h_chunks[0] if len(h_chunks) == 1 else mx.concatenate(h_chunks, axis=1)
        dtype = h_anchor.dtype

        score_np: Optional[np.ndarray] = None
        if q_anchor_vecs:
            q_cat = q_anchor_vecs[0] if len(q_anchor_vecs) == 1 else mx.concatenate(q_anchor_vecs, axis=2)
            qp_cat = np.concatenate(q_anchor_pos)
            k_anchor = cache[anchor].keys[:, :, : cache[anchor].offset, :]
            sc_mx = score_queries_causal(
                q_cat, mx.array(qp_cat, dtype=mx.int32), k_anchor, scale=self.text.layers[anchor].self_attn.scale
            )
            mx.eval(sc_mx)
            score_np = np.asarray(sc_mx, dtype=np.float32)

        t_front = time.perf_counter()

        # ---- Partition prompt into ordered contiguous segments (active vs affine-skipped) ----
        frac = cfg.resolved_fractions()[-1]
        active_pos, _ = select_active_positions(
            seq_len=n,
            documents=documents,
            scores=score_np,
            fraction=frac,
            cfg=cfg,
            target_body_rows=cfg.target_body_rows,
        )
        active_set_mask = np.zeros(n, dtype=bool)
        active_set_mask[active_pos] = True

        # Build ordered segments: ("online", start, end, None) or ("affine", start, end, doc_id)
        segments: List[Tuple[str, int, int, Optional[str]]] = []
        cursor = 0
        for doc in documents:
            if doc.start > cursor:
                segments.append(("online", cursor, doc.start, None))
            # If any interior token of this chunk was selected, run the whole chunk online
            # (guarantees 100% contiguous conv1d & DeltaNet recurrence!)
            if cfg.method == "all" or bool(np.any(active_set_mask[doc.start : doc.end])):
                segments.append(("online", doc.start, doc.end, doc.doc_id))
            else:
                segments.append(("affine", doc.start, doc.end, doc.doc_id))
            cursor = doc.end
        if cursor < n:
            segments.append(("online", cursor, n, None))

        # Keep hidden states strictly for online segments
        seg_h: List[Optional[mx.array]] = [
            h_anchor[:, s:e, :] if kind == "online" else None
            for kind, s, e, _ in segments
        ]
        online_pos_list = [np.arange(s, e, dtype=np.int32) for kind, s, e, _ in segments if kind == "online"]
        online_pos_np = np.concatenate(online_pos_list) if online_pos_list else np.array([n - 1], dtype=np.int32)
        online_pos_mx = mx.array(online_pos_np, dtype=mx.int32)
        online_body_rows = sum(e - s for kind, s, e, did in segments if kind == "online" and did is not None)
        body_total = sum(d.length for d in documents)

        # ---- Layers L_anchor+1 .. L_last ----
        mid_rows = 0
        for i in range(anchor + 1, topo.num_hidden_layers):
            layer = self.text.layers[i]
            slot = cache[i]
            mid_rows += len(online_pos_np)

            if layer.is_linear:
                # Walk prompt segments in causal order:
                # - "affine": O(1) S = S @ M_d + B_d (skips DeltaNet + MLP completely!)
                # - "online": exact native contiguous GatedDeltaNet + MLP
                assert isinstance(slot, ArraysCache)
                for s_idx, (kind, st, ed, did) in enumerate(segments):
                    if kind == "affine":
                        assert did is not None
                        summ = bank_map[did].delta_summaries[i]
                        slot[1] = compose_deltanet_state(slot[1], summ, dtype=mx.float32)
                        slot[0] = summ.conv_tail[None].astype(dtype)
                        slot.advance(ed - st)
                    else:
                        hx = seg_h[s_idx]
                        assert hx is not None
                        seg_h[s_idx] = layer(hx, mask=None, cache=slot)
                mx.eval([x for x in seg_h if x is not None])
            else:
                # Full-Attention layer: Pre-pRoPE bank splice + gated sparse attention on online spans
                assert isinstance(slot, KVCache)
                attn = layer.self_attn
                k_full, v_full = self._rebuild_full_kv(i, n, documents, bank_map, dtype)
                h_cat = mx.concatenate([x for x in seg_h if x is not None], axis=1)
                M = int(h_cat.shape[1])
                normed = layer.input_layernorm(h_cat)

                q_proj_out = attn.q_proj(normed)
                q_raw, gate = mx.split(
                    q_proj_out.reshape(1, M, attn.num_attention_heads, -1), 2, axis=-1
                )
                gate = gate.reshape(1, M, -1)
                q_rot = apply_rope_at_positions(
                    attn.q_norm(q_raw).transpose(0, 2, 1, 3), online_pos_mx, attn.rope, self._rope_specs[i]
                )
                k_pre = attn.k_norm(attn.k_proj(normed).reshape(1, M, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
                k_rot = apply_rope_at_positions(k_pre, online_pos_mx, attn.rope, self._rope_specs[i])
                v_pos = attn.v_proj(normed).reshape(1, M, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)

                k_full[:, :, online_pos_mx, :] = k_rot
                v_full[:, :, online_pos_mx, :] = v_pos
                slot.keys = k_full
                slot.values = v_full
                slot.offset = n

                attn_out = sparse_position_attention(
                    q_rot, k_full, v_full, online_pos_mx, window_size=0, scale=attn.scale, backend="sdpa"
                )
                r = attn.o_proj(attn_out.transpose(0, 2, 1, 3).reshape(1, M, -1) * mx.sigmoid(gate))
                h_out = h_cat + r
                h_out = h_out + layer.mlp(layer.post_attention_layernorm(h_out))
                mx.eval(h_out, slot.keys, slot.values)

                # Split h_out back into online segments
                off = 0
                for s_idx, (kind, st, ed, _) in enumerate(segments):
                    if kind == "online":
                        seg_len = ed - st
                        seg_h[s_idx] = h_out[:, off : off + seg_len, :]
                        off += seg_len

        last_seg = next(x for x in reversed(seg_h) if x is not None)
        last_logits = self._lm_head_last(last_seg[:, -1:, :])
        mx.eval(last_logits)
        t_end = time.perf_counter()
        mem = get_memory_snapshot()

        return (
            last_logits,
            cache,
            PrefillStats(
                method=cfg.method,
                prompt_tokens=n,
                body_tokens=body_total,
                prefill_s=t_end - t0,
                front_s=t_front - t0,
                middle_s=t_end - t_front,
                minimal_cone=False,
                anchor_layer=anchor,
                relay_layer=topo.default_relay_layer,
                final_body_rows=online_body_rows,
                total_layer_rows=n * (anchor + 1) + mid_rows,
                middle_layer_rows=mid_rows,
                peak_metal_gb=mem["metal_peak_gb"],
                active_metal_gb=mem["metal_active_gb"],
                swap_used_mb=mem["swap_used_mb"],
                route="redknot_qwen35",
            ),
        )
