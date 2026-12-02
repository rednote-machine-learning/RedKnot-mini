"""Position-indexed causal & sliding-window GQA attention and streaming query scoring in MLX.

Provides:
1. ``sparse_position_attention``: exact causal GQA attention for arbitrary sorted
   non-contiguous query positions ``positions`` (shape ``(M,)``) attending over
   full ``(K, V)`` of length ``N``, supporting both global (``window_size == 0``)
   and local sliding-window (``window_size > 0``) layers.
   - Includes a span-clustered native ``mx.fast.scaled_dot_product_attention``
     engine (uses Apple's fused FlashAttention matmul path and works on both
     Metal GPU and CPU).
   - Includes a custom Apple Silicon Metal SIMD kernel (``mx.fast.metal_kernel``)
     with O(1) auxiliary memory and zero gap scanning for highly fragmented
     sliding-window selections.
2. ``score_queries_causal``: exact two-pass streaming FP32 logsumexp query-to-key
   attention probability scorer with bounded memory at 64K-128K context.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import mlx.core as mx
import numpy as np


_METAL_SPARSE_ATTN_SOURCE = r"""
    // One SIMD group (32 threads) computes one (head h, query row m) output vector.
    // Grid: (M * 32, H, 1), Threadgroup: (32, 1, 1).
    uint lane = thread_position_in_threadgroup.x;
    uint m = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;

    uint M = params[0];
    uint N = params[1];
    uint H = params[2];
    uint KV = params[3];
    uint D = params[4];
    uint W = params[5];
    float scale = as_type<float>(params[6]);

    if (m >= M || h >= H) return;

    uint gqa = H / KV;
    uint kvh = h / gqa;
    int p = P[m];
    int start = 0;
    if (W > 0) {
        int cand = p - int(W) + 1;
        start = cand > 0 ? cand : 0;
    }
    int end = p < int(N) ? p : int(N) - 1;
    if (end < start) {
        for (uint d = lane; d < D; d += 32) {
            O[(h * M + m) * D + d] = T(0.0f);
        }
        return;
    }

    // D <= 512 => at most 16 floats per SIMD lane (held strictly in registers).
    float q_reg[16];
    float acc[16];
    uint n_elems = 0;
    uint q_base = (h * M + m) * D;
    for (uint d = lane; d < D; d += 32) {
        q_reg[n_elems] = float(Q[q_base + d]);
        acc[n_elems] = 0.0f;
        n_elems++;
    }

    float max_s = -1.0e30f;
    float sum_e = 0.0f;
    uint kv_head_base = kvh * N * D;

    for (int s = start; s <= end; ++s) {
        uint k_off = kv_head_base + uint(s) * D;
        float dot = 0.0f;
        uint idx = 0;
        for (uint d = lane; d < D; d += 32) {
            dot += q_reg[idx] * float(K[k_off + d]);
            idx++;
        }
        dot = simd_sum(dot) * scale;

        float new_max = max(max_s, dot);
        float alpha = exp(max_s - new_max);
        float weight = exp(dot - new_max);

        idx = 0;
        for (uint d = lane; d < D; d += 32) {
            acc[idx] = acc[idx] * alpha + weight * float(V[k_off + d]);
            idx++;
        }
        sum_e = sum_e * alpha + weight;
        max_s = new_max;
    }

    float inv_sum = 1.0f / max(sum_e, 1.0e-12f);
    uint idx = 0;
    for (uint d = lane; d < D; d += 32) {
        O[q_base + d] = T(acc[idx] * inv_sum);
        idx++;
    }
"""


@lru_cache(maxsize=4)
def _get_metal_sparse_attn_kernel():
    return mx.fast.metal_kernel(
        name="redknot_sparse_pos_attn",
        input_names=["Q", "K", "V", "P", "params"],
        output_names=["O"],
        source=_METAL_SPARSE_ATTN_SOURCE,
    )


def _float_to_u32(val: float) -> int:
    return int(np.frombuffer(np.float32(val).tobytes(), dtype=np.uint32)[0])


def _attend_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    positions: mx.array,
    window_size: int,
    scale: float,
) -> mx.array:
    """Invoke the custom Metal SIMD position-indexed causal+SWA GQA kernel."""
    B, H, M, D = q.shape
    assert B == 1, "Metal sparse kernel expects B=1"
    assert D <= 512, f"Metal sparse kernel supports D<=512, got {D}"
    _, KV, N, _ = k.shape

    q_c = mx.contiguous(q[0])  # (H, M, D)
    k_c = mx.contiguous(k[0])  # (KV, N, D)
    v_c = mx.contiguous(v[0])  # (KV, N, D)
    p_c = mx.contiguous(positions.astype(mx.int32))
    params = mx.array(
        [M, N, H, KV, D, window_size, _float_to_u32(scale)], dtype=mx.uint32
    )

    kernel = _get_metal_sparse_attn_kernel()
    (out,) = kernel(
        inputs=[q_c, k_c, v_c, p_c, params],
        template=[("T", q.dtype)],
        grid=(M * 32, H, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(H, M, D)],
        output_dtypes=[q.dtype],
    )
    return out[None]


def _cluster_swa_spans(
    pos_np: np.ndarray, *, max_q: int = 256, max_pos_span: int = 1024
) -> List[Tuple[int, int]]:
    """Partition sorted query positions into compact clusters for tight SWA slicing."""
    m = len(pos_np)
    if m == 0:
        return []
    clusters: List[Tuple[int, int]] = []
    start = 0
    while start < m:
        p0 = int(pos_np[start])
        end = start + 1
        limit = min(m, start + max_q)
        while end < limit and (int(pos_np[end]) - p0) <= max_pos_span:
            end += 1
        clusters.append((start, end))
        start = end
    return clusters


def _attend_tiled_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    positions: mx.array,
    window_size: int,
    scale: float,
    *,
    global_tile_q: int = 256,
    swa_tile_q: int = 256,
) -> mx.array:
    """Exact position-indexed causal GQA using tiled native MLX SDPA."""
    B, H, M, D = q.shape
    _, KV, N, _ = k.shape
    if M == 0:
        return mx.zeros((B, H, 0, D), dtype=q.dtype)

    pos_i32 = positions.astype(mx.int32)
    pos_np = np.asarray(pos_i32, dtype=np.int32)

    if M == 1:
        p = int(pos_np[0])
        lo = max(0, p - window_size + 1) if window_size > 0 else 0
        hi = min(N, p + 1)
        return mx.fast.scaled_dot_product_attention(
            q, k[:, :, lo:hi, :], v[:, :, lo:hi, :], scale=scale, mask=None
        )

    outputs: List[mx.array] = []
    if window_size > 0:
        clusters = _cluster_swa_spans(pos_np, max_q=swa_tile_q, max_pos_span=max(window_size * 2, 1024))
        for s_idx, e_idx in clusters:
            lo = max(0, int(pos_np[s_idx]) - window_size + 1)
            hi = min(N, int(pos_np[e_idx - 1]) + 1)
            q_tile = q[:, :, s_idx:e_idx, :]
            k_loc = k[:, :, lo:hi, :]
            v_loc = v[:, :, lo:hi, :]
            p_tile = pos_i32[s_idx:e_idx]
            k_idx = mx.arange(lo, hi, dtype=mx.int32)
            # Boolean causal + SWA mask: (1, 1, q_len, k_len)
            mask = (k_idx[None, :] <= p_tile[:, None]) & (
                k_idx[None, :] > (p_tile[:, None] - window_size)
            )
            out_tile = mx.fast.scaled_dot_product_attention(
                q_tile, k_loc, v_loc, scale=scale, mask=mask[None, None, :, :]
            )
            outputs.append(out_tile)
    else:
        # Adapt tile size so boolean mask stays bounded (~16 MB max even at 128K)
        tile_q = global_tile_q if N <= 65536 else min(global_tile_q, 128)
        for s_idx in range(0, M, tile_q):
            e_idx = min(M, s_idx + tile_q)
            hi = min(N, int(pos_np[e_idx - 1]) + 1)
            q_tile = q[:, :, s_idx:e_idx, :]
            k_loc = k[:, :, :hi, :]
            v_loc = v[:, :, :hi, :]
            p_tile = pos_i32[s_idx:e_idx]
            k_idx = mx.arange(0, hi, dtype=mx.int32)
            mask = k_idx[None, :] <= p_tile[:, None]
            out_tile = mx.fast.scaled_dot_product_attention(
                q_tile, k_loc, v_loc, scale=scale, mask=mask[None, None, :, :]
            )
            outputs.append(out_tile)

    if len(outputs) == 1:
        return outputs[0]
    return mx.concatenate(outputs, axis=2)


def sparse_position_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    positions: mx.array,
    *,
    window_size: int = 0,
    scale: float = 1.0,
    backend: str = "auto",
) -> mx.array:
    """Compute exact causal (and optional SWA) GQA for sorted non-contiguous positions.

    Args:
        q: Shape ``(1, H, M, D)``.
        k: Shape ``(1, KV, N, D)``.
        v: Shape ``(1, KV, N, D)``.
        positions: Sorted 1-D int positions of shape ``(M,)`` in ``[0, N-1]``.
        window_size: ``0`` for global causal attention; ``>0`` for SWA radius ``W``.
        scale: Dot-product scaling factor (``1.0`` for Gemma 4).
        backend: ``"auto"``, ``"sdpa"``, or ``"metal"``.
    """
    M = int(q.shape[2])
    D = int(q.shape[3])
    if M == 0:
        return mx.zeros_like(q)

    # Single row always uses ultra-fast native SDPA with sliced KV (no mask needed)
    if M == 1:
        return _attend_tiled_sdpa(q, k, v, positions, window_size, scale)

    is_gpu = mx.default_device() == mx.gpu
    if backend == "metal":
        if not is_gpu:
            return _attend_tiled_sdpa(q, k, v, positions, window_size, scale)
        return _attend_metal(q, k, v, positions, window_size, scale)

    if backend == "sdpa":
        return _attend_tiled_sdpa(q, k, v, positions, window_size, scale)

    if backend != "auto":
        raise ValueError(f"Unknown attention backend={backend!r}; expected auto/sdpa/metal")

    # Auto policy:
    # - For SWA on Metal GPU with scattered rows where cluster count is high,
    #   our O(1)-memory zero-gap Metal SIMD kernel avoids mask overhead & fragmentation.
    # - For Global or dense contiguous runs, Apple's native tiled FlashAttention
    #   matmul kernel (mx.fast.scaled_dot_product_attention) dominates throughput.
    if is_gpu and window_size > 0 and D <= 512:
        pos_np = np.asarray(positions, dtype=np.int32)
        n_clusters = len(_cluster_swa_spans(pos_np, max_q=256, max_pos_span=max(window_size * 2, 1024)))
        if n_clusters > max(8, M // 32):
            return _attend_metal(q, k, v, positions, window_size, scale)

    return _attend_tiled_sdpa(q, k, v, positions, window_size, scale)


def score_queries_causal(
    q: mx.array,
    q_positions: mx.array,
    k: mx.array,
    *,
    scale: float = 1.0,
    key_block: int = 2048,
) -> mx.array:
    """Exact two-pass streaming FP32 causal softmax importance score per key token.

    Mirrors the audited Gemma-4 scorer: for each query head ``h`` and pure-question
    token ``q_i``, computes exact causal softmax probabilities over all keys ``0..N-1``
    without materializing an ``(H, Q, N)`` matrix, averages across query heads,
    and reduces via ``max`` across question tokens.

    Args:
        q: Shape ``(1, H, Q, D)``.
        q_positions: Shape ``(Q,)`` int32 global positions of query tokens.
        k: Shape ``(1, KV, N, D)`` rotated global keys.
        scale: Attention scale (``1.0`` for Gemma 4).
        key_block: Streaming key tile size (default ``2048``).

    Returns:
        1-D float32 importance score tensor of shape ``(N,)``.
    """
    _, H, Q, D = q.shape
    _, KV, N, _ = k.shape
    assert H % KV == 0
    gqa = H // KV

    # Reshape q to (KV, gqa * Q, D) in float32 for exact FP32 accumulation
    q_f = q[0].astype(mx.float32).reshape(KV, gqa * Q, D)
    qp = q_positions.astype(mx.int32)  # (Q,)
    neg_inf = mx.array(-1.0e30, dtype=mx.float32)

    # Pass 1: exact streaming logsumexp over all keys
    lse = mx.full((H, Q), -1.0e30, dtype=mx.float32)
    for start in range(0, N, key_block):
        end = min(N, start + key_block)
        k_blk = k[0, :, start:end, :].astype(mx.float32)  # (KV, B_k, D)
        # (KV, gqa * Q, B_k) -> (H, Q, B_k)
        dots = mx.matmul(q_f, mx.swapaxes(k_blk, -1, -2))
        if scale != 1.0:
            dots = dots * scale
        dots = dots.reshape(H, Q, end - start)
        k_idx = mx.arange(start, end, dtype=mx.int32)
        causal = k_idx[None, None, :] <= qp[None, :, None]
        logits = mx.where(causal, dots, neg_inf)
        lse = mx.logaddexp(lse, mx.logsumexp(logits, axis=-1))
        mx.eval(lse)

    # Pass 2: exact softmax probability -> head-mean -> query-max per key
    score_chunks: List[mx.array] = []
    for start in range(0, N, key_block):
        end = min(N, start + key_block)
        k_blk = k[0, :, start:end, :].astype(mx.float32)
        dots = mx.matmul(q_f, mx.swapaxes(k_blk, -1, -2))
        if scale != 1.0:
            dots = dots * scale
        dots = dots.reshape(H, Q, end - start)
        k_idx = mx.arange(start, end, dtype=mx.int32)
        causal = k_idx[None, None, :] <= qp[None, :, None]
        logits = mx.where(causal, dots, neg_inf)
        probs = mx.where(causal, mx.exp(logits - lse[:, :, None]), 0.0)
        chunk_score = mx.max(mx.mean(probs, axis=0), axis=0)  # (B_k,)
        mx.eval(chunk_score)
        score_chunks.append(chunk_score)

    return mx.concatenate(score_chunks, axis=0)
