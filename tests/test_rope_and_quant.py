"""Tests for exact arbitrary-position RoPE / p-RoPE and MLX INT4/INT8 quantization."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.rope_utils import ProportionalRoPE

from redknot_mini.backends.mlx.quant import pack_kv, unpack_kv
from redknot_mini.backends.mlx.rope import apply_rope_at_positions, apply_rope_contiguous, extract_rope_spec


def test_rope_default_matches_native_noncontiguous():
    mx.random.seed(0)
    rope = nn.RoPE(dims=256, traditional=False, base=10000.0)
    x = mx.random.normal((1, 4, 96, 256)).astype(mx.float32)
    ref = apply_rope_contiguous(x, rope, offset=0)

    pos = mx.array([0, 3, 7, 15, 31, 48, 63, 95], dtype=mx.int32)
    got = apply_rope_at_positions(x[:, :, pos, :], pos, rope)
    diff = float(mx.max(mx.abs(got - ref[:, :, pos, :])).item())
    assert diff < 5e-5, f"Default RoPE mismatch: {diff}"


def test_proportional_rope_matches_native_noncontiguous():
    mx.random.seed(1)
    rope = ProportionalRoPE(dims=512, rotated_dims=128, traditional=False, base=1_000_000.0)
    x = mx.random.normal((1, 2, 128, 512)).astype(mx.float32)
    ref = apply_rope_contiguous(x, rope, offset=0)

    # Test contiguous relocation at arbitrary offset
    relocated = apply_rope_contiguous(x[:, :, 37:89, :], rope, offset=37)
    diff_contig = float(mx.max(mx.abs(relocated - ref[:, :, 37:89, :])).item())
    assert diff_contig < 5e-5, f"Contiguous p-RoPE relocation mismatch: {diff_contig}"

    # Test arbitrary non-contiguous positions
    pos = mx.array([1, 5, 19, 37, 64, 99, 127], dtype=mx.int32)
    spec = extract_rope_spec(rope)
    got = apply_rope_at_positions(x[:, :, pos, :], pos, rope, spec)
    diff = float(mx.max(mx.abs(got - ref[:, :, pos, :])).item())
    assert diff < 5e-5, f"Non-contiguous p-RoPE mismatch: {diff}"
    # NeoX (traditional=False) ProportionalRoPE(dims=512, rotated_dims=128) rotates
    # pairs (0..63, 256..319) and leaves (64..255) and (320..511) bit-identical.
    unrot1 = float(mx.max(mx.abs(got[..., 64:256] - x[:, :, pos, 64:256])).item())
    unrot2 = float(mx.max(mx.abs(got[..., 320:512] - x[:, :, pos, 320:512])).item())
    assert unrot1 == 0.0 and unrot2 == 0.0


def test_quant_pack_unpack_roundtrip_and_compression():
    mx.random.seed(2)
    x = mx.random.normal((64, 2, 256)).astype(mx.bfloat16)

    p16 = pack_kv(x, bits=16)
    u16 = unpack_kv(p16, dtype=mx.bfloat16)
    assert float(mx.max(mx.abs(u16 - x)).item()) == 0.0

    p8 = pack_kv(x, bits=8, group_size=64)
    u8 = unpack_kv(p8, dtype=mx.bfloat16)
    rel8 = float(mx.linalg.norm(u8.astype(mx.float32) - x.astype(mx.float32)) / mx.linalg.norm(x.astype(mx.float32)))
    assert rel8 < 0.02
    assert p8.nbytes < p16.nbytes * 0.60

    p4 = pack_kv(x, bits=4, group_size=64)
    u4 = unpack_kv(p4, dtype=mx.bfloat16)
    rel4 = float(mx.linalg.norm(u4.astype(mx.float32) - x.astype(mx.float32)) / mx.linalg.norm(x.astype(mx.float32)))
    assert rel4 < 0.16
    assert p4.nbytes < p16.nbytes * 0.32  # >3.1x compression

    # Slice test
    s4 = p4.slice_tokens(10, 26)
    assert s4.num_tokens == 16
    assert float(mx.max(mx.abs(unpack_kv(s4) - u4[10:26])).item()) == 0.0
