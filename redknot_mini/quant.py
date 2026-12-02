"""Native MLX group-wise INT4/INT8 quantization helpers for compact KV banks.

Uses Apple Silicon's native ``mx.quantize`` / ``mx.dequantize`` affine kernels
for zero-overhead Metal packing and unpacking, plus lossless 16-bit pass-through.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import mlx.core as mx


@dataclass(frozen=True)
class QuantPayload:
    """Serialized tensor payload: either lossless ``(data,)`` or quantized ``(w, scales, biases)``."""

    parts: Tuple[mx.array, ...]
    bits: int
    group_size: int

    @property
    def nbytes(self) -> int:
        return sum(int(t.nbytes) for t in self.parts)

    @property
    def num_tokens(self) -> int:
        # Token axis is axis=0 for compact bank layout: (L, n_kv, head_dim)
        return int(self.parts[0].shape[0])

    def slice_tokens(self, start: int, end: int) -> "QuantPayload":
        return QuantPayload(
            parts=tuple(t[start:end] for t in self.parts),
            bits=self.bits,
            group_size=self.group_size,
        )


def pack_kv(x: mx.array, *, bits: int = 4, group_size: int = 64) -> QuantPayload:
    """Pack a Pre-RoPE K or V tensor of shape ``(L, n_kv, head_dim)``.

    Args:
        x: Input tensor, last dim must be divisible by ``group_size`` when ``bits < 16``.
        bits: ``16`` (lossless BF16/FP16), ``8`` (affine INT8), or ``4`` (affine INT4).
        group_size: Quantization group size (default ``64`` for Metal alignment).
    """
    if bits == 16:
        return QuantPayload(parts=(x,), bits=16, group_size=group_size)
    if bits not in (4, 8):
        raise ValueError(f"Unsupported KV quantization bits={bits}; expected 4, 8, or 16.")
    head_dim = int(x.shape[-1])
    eff_group = min(group_size, head_dim)
    if head_dim % eff_group != 0:
        raise ValueError(f"head_dim={head_dim} not divisible by group_size={eff_group}")
    w_q, scales, biases = mx.quantize(x, group_size=eff_group, bits=bits)
    return QuantPayload(parts=(w_q, scales, biases), bits=bits, group_size=eff_group)


def unpack_kv(payload: QuantPayload, *, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """Unpack a :class:`QuantPayload` back to ``(L, n_kv, head_dim)`` in ``dtype``."""
    if payload.bits == 16:
        arr = payload.parts[0]
        return arr if arr.dtype == dtype else arr.astype(dtype)
    w_q, scales, biases = payload.parts
    out = mx.dequantize(w_q, scales, biases, group_size=payload.group_size, bits=payload.bits)
    return out if out.dtype == dtype else out.astype(dtype)
