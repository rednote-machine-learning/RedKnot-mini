"""Qwen3.8-27B / Qwen3.5 (Gated DeltaNet + Full Attention) model adapter & topology."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple

from ..core.contracts import BankFormatSpec, HardwareProfile, ModelSpec


@dataclass(frozen=True)
class Qwen35Topology:
    """Auto-discovered topology for Qwen3.8 / Qwen3.5 3:1 Gated DeltaNet hybrids."""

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
        self,
        chunk_tokens: int = 4096,
        *,
        full_bits: int = 8,
        state_bits: int = 8,
        active_m_ratio: float = 0.5,
    ) -> float:
        n_full = len(self.stored_full_layers)
        full_b = 2.0 if full_bits == 16 else (1.0625 if full_bits == 8 else 0.5625)
        full_bytes = n_full * 2 * self.num_key_value_heads * self.head_dim * full_b * chunk_tokens

        n_lin = len(self.stored_linear_layers)
        st_b = 2.0 if state_bits == 16 else 1.0625
        b_bytes = self.linear_num_value_heads * self.linear_value_head_dim * self.linear_key_head_dim * st_b
        m_bytes = self.linear_num_value_heads * self.linear_key_head_dim * self.linear_key_head_dim * st_b * active_m_ratio
        conv_dim = 2 * self.linear_num_key_heads * self.linear_key_head_dim + self.linear_num_value_heads * self.linear_value_head_dim
        conv_bytes = (self.linear_conv_kernel_dim - 1) * conv_dim * 2.0
        return (full_bytes + n_lin * (b_bytes + m_bytes + conv_bytes)) / (1024.0 * 1024.0)

    def to_model_spec(self, *, model_id: str = "") -> ModelSpec:
        lin_set = set(self.linear_layers)
        ltypes = tuple("deltanet" if i in lin_set else "global" for i in range(self.num_hidden_layers))
        est_kb = (self.estimate_chunk_bank_mb(4096) * 1024.0) / 4096.0
        return ModelSpec(
            family="qwen3_5",
            model_type=self.model_type,
            model_id=model_id or self.model_type,
            num_layers=self.num_hidden_layers,
            layer_types=ltypes,
            kv_shared_from=tuple(range(self.num_hidden_layers)),
            anchor_layer=self.default_anchor_layer,
            relay_layer=self.default_relay_layer,
            sliding_window=0,
            hidden_size=self.hidden_size,
            max_position_embeddings=self.max_position_embeddings,
            supports_minimal_cone=False,
            supports_affine_deltanet=True,
            estimated_bank_kb_per_tok=round(est_kb, 3),
            extra=asdict(self),
        )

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
    if hasattr(model, "language_model"):
        text_lm = model.language_model
        return model, text_lm, text_lm.model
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


class Qwen35Adapter:
    """ModelAdapter implementation for Qwen3.8-27B / Qwen3.5 hybrid models."""

    family = "qwen3_5"

    def matches(self, model_or_config: Any) -> bool:
        if isinstance(model_or_config, dict) and not hasattr(model_or_config, "parameters"):
            mt = str(model_or_config.get("model_type", model_or_config.get("text_config", {}).get("model_type", "")))
            return mt.startswith("qwen3_5") or mt.startswith("qwen3_next")
        try:
            _, text_lm, text = unwrap_qwen35(model_or_config)
            args = getattr(text_lm, "args", None)
            mt = str(getattr(args, "model_type", ""))
            return (
                mt.startswith("qwen3_5")
                or mt.startswith("qwen3_next")
                or (bool(text.layers) and hasattr(text.layers[0], "is_linear"))
            )
        except Exception:
            return False

    def inspect(self, model: Any, *, model_id: str = "") -> ModelSpec:
        return inspect_qwen35_topology(model).to_model_spec(model_id=model_id)

    def default_bank_format(self, spec: ModelSpec) -> BankFormatSpec:
        return BankFormatSpec(
            schema="rkbank_qwen35_v1",
            global_bits=8,
            local_bits=8,
            state_bits=8,
            group_size=64,
            prune_eps=1e-4,
        )

    def default_granularity(self, hardware: HardwareProfile) -> str:
        return "chunk"
