"""Exact RoPE and Proportional RoPE (p-RoPE) at arbitrary token positions in MLX.

Supports both:
- Contiguous chunk relocation via native ``mx.fast.rope`` (zero overhead when
  relocating pre-computed offline document chunks to ``[start, end)``).
- Arbitrary non-contiguous position vectors ``pos`` (shape ``(M,)``) needed
  during sparse progressive prefill where only selected rows run through
  middle layers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class RopeSpec:
    dims: int
    inv_freq: mx.array  # float32, shape (dims // 2,)
    traditional: bool
    input_scale: float = 1.0


def extract_rope_spec(rope_module: Any) -> RopeSpec:
    """Extract exact inverse frequencies from an MLX RoPE / ProportionalRoPE module."""
    traditional = bool(getattr(rope_module, "traditional", False))
    input_scale = float(getattr(rope_module, "_scale", 1.0))

    if hasattr(rope_module, "_freqs") and rope_module._freqs is not None:
        freqs = rope_module._freqs.astype(mx.float32)
        dims = int(getattr(rope_module, "dims", getattr(rope_module, "dim", freqs.shape[0] * 2)))
        # ProportionalRoPE pads unrotated dimensions with +inf -> 1/inf == 0.0 -> cos=1, sin=0
        inv_freq = mx.where(mx.isinf(freqs), mx.array(0.0, dtype=mx.float32), 1.0 / freqs)
        mx.eval(inv_freq)
        return RopeSpec(dims=dims, inv_freq=inv_freq, traditional=traditional, input_scale=input_scale)

    if isinstance(rope_module, nn.RoPE):
        dims = int(rope_module.dims)
        base = float(rope_module.base)
        scale = float(getattr(rope_module, "scale", 1.0))
        exponents = mx.arange(0, dims, 2, dtype=mx.float32) / float(dims)
        inv_freq = scale * (base ** (-exponents))
        mx.eval(inv_freq)
        return RopeSpec(dims=dims, inv_freq=inv_freq, traditional=traditional, input_scale=1.0)

    raise TypeError(f"Unsupported RoPE module type: {type(rope_module).__name__}")


def apply_rope_contiguous(x: mx.array, rope_module: Any, offset: int) -> mx.array:
    """Apply exact native MLX RoPE to a contiguous sequence starting at ``offset``.

    Args:
        x: Shape ``(B, H, L, D)``.
        rope_module: The attention layer's ``self.rope`` module.
        offset: Starting global token index for ``x[:, :, 0, :]``.
    """
    return rope_module(x, offset=int(offset))


def apply_rope_at_positions(
    x: mx.array,
    positions: mx.array,
    rope_module: Any,
    spec: RopeSpec | None = None,
) -> mx.array:
    """Apply exact RoPE / ProportionalRoPE at arbitrary 1-D integer ``positions``.

    Args:
        x: Tensor of shape ``(B, H, M, D)``.
        positions: 1-D integer positions of shape ``(M,)``.
        rope_module: Layer's RoPE module (used if ``spec`` is not pre-extracted).
        spec: Optional cached :class:`RopeSpec` to avoid re-extracting frequencies.
    """
    if spec is None:
        spec = extract_rope_spec(rope_module)

    orig_dtype = x.dtype
    dims = spec.dims
    full_d = x.shape[-1]

    pos_f = positions.astype(mx.float32)
    angles = pos_f[:, None] * spec.inv_freq[None, :]  # (M, dims // 2)
    cos = mx.cos(angles)[None, None, :, :]  # (1, 1, M, dims // 2)
    sin = mx.sin(angles)[None, None, :, :]

    x_rot = x[..., :dims].astype(mx.float32)
    if spec.input_scale != 1.0:
        x_rot = x_rot * spec.input_scale

    if spec.traditional:
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        rotated = mx.stack([o1, o2], axis=-1).reshape(*x_rot.shape[:-1], dims)
    else:
        half = dims // 2
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        rotated = mx.concatenate([o1, o2], axis=-1)

    rotated = rotated.astype(orig_dtype)
    if dims < full_d:
        return mx.concatenate([rotated, x[..., dims:]], axis=-1)
    return rotated
