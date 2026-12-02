"""Tests for position-indexed causal+SWA attention (SDPA + Metal kernel) and query scoring."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from redknot_mini.backends.mlx.attention import score_queries_causal, sparse_position_attention


def _reference_attention(q, k, v, positions, window_size=0, scale=1.0):
    """Exact naive float32 reference for causal (+ optional SWA) GQA."""
    _, H, M, D = q.shape
    _, KV, N, _ = k.shape
    gqa = H // KV
    qf = q[0].astype(mx.float32)
    kf = mx.repeat(k[0].astype(mx.float32), gqa, axis=0)
    vf = mx.repeat(v[0].astype(mx.float32), gqa, axis=0)
    scores = mx.matmul(qf, mx.swapaxes(kf, -1, -2)) * scale  # (H, M, N)
    p = positions.astype(mx.int32)
    k_idx = mx.arange(N, dtype=mx.int32)
    mask = k_idx[None, :] <= p[:, None]
    if window_size > 0:
        mask = mask & (k_idx[None, :] > (p[:, None] - window_size))
    scores = mx.where(mask[None, :, :], scores, mx.array(-1.0e30, dtype=mx.float32))
    probs = mx.softmax(scores, axis=-1)
    out = mx.matmul(probs, vf)
    return out[None].astype(q.dtype)


@pytest.mark.parametrize("window_size,D", [(0, 128), (16, 64), (32, 256), (0, 512)])
def test_sparse_position_attention_sdpa_and_metal(window_size, D):
    mx.random.seed(7 + window_size + D)
    H, KV, N = 8, 2, 192
    pos = mx.array([0, 1, 5, 14, 15, 16, 33, 64, 65, 66, 120, 150, 190, 191], dtype=mx.int32)
    M = len(pos)
    q = mx.random.normal((1, H, M, D)).astype(mx.float32) * 0.2
    k = mx.random.normal((1, KV, N, D)).astype(mx.float32) * 0.2
    v = mx.random.normal((1, KV, N, D)).astype(mx.float32) * 0.2

    ref = _reference_attention(q, k, v, pos, window_size=window_size, scale=1.0)
    out_sdpa = sparse_position_attention(q, k, v, pos, window_size=window_size, scale=1.0, backend="sdpa")
    mx.eval(ref, out_sdpa)
    diff_sdpa = float(mx.max(mx.abs(out_sdpa - ref)).item())
    assert diff_sdpa < 1e-4, f"SDPA mismatch (W={window_size}, D={D}): {diff_sdpa}"

    if mx.default_device() == mx.gpu:
        out_metal = sparse_position_attention(q, k, v, pos, window_size=window_size, scale=1.0, backend="metal")
        mx.eval(out_metal)
        diff_metal = float(mx.max(mx.abs(out_metal - ref)).item())
        assert diff_metal < 1e-4, f"Metal kernel mismatch (W={window_size}, D={D}): {diff_metal}"


def test_score_queries_causal_matches_naive():
    mx.random.seed(9)
    H, KV, N, D = 8, 2, 300, 128
    q_pos = mx.array([292, 295, 299], dtype=mx.int32)
    q = mx.random.normal((1, H, len(q_pos), D)).astype(mx.float32) * 0.2
    k = mx.random.normal((1, KV, N, D)).astype(mx.float32) * 0.2

    got = score_queries_causal(q, q_pos, k, scale=1.0, key_block=64)

    gqa = H // KV
    kf = mx.repeat(k[0], gqa, axis=0)
    dots = mx.matmul(q[0], mx.swapaxes(kf, -1, -2))
    causal = mx.arange(N)[None, None, :] <= q_pos[None, :, None]
    probs = mx.softmax(mx.where(causal, dots, -1.0e30), axis=-1)
    ref = mx.max(mx.mean(probs, axis=0), axis=0)
    mx.eval(got, ref)
    diff = float(mx.max(mx.abs(got - ref)).item())
    assert diff < 1e-5, f"Streaming scorer mismatch: {diff}"
