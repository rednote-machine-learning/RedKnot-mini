"""Gemma-4 model family adapter and topology auto-discovery (E2B / E4B / 26B-A4B / 31B)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

from ..core.contracts import BankFormatSpec, HardwareProfile, ModelSpec


@dataclass(frozen=True)
class Gemma4Topology:
    """Verified structural topology of a Gemma-4 text model."""

    model_type: str
    num_hidden_layers: int
    num_kv_shared_layers: int
    first_kv_shared_layer: int
    layer_types: Tuple[str, ...]
    global_layers: Tuple[int, ...]
    kv_global_layers: Tuple[int, ...]
    kv_sliding_layers: Tuple[int, ...]
    previous_kvs: Tuple[int, ...]
    sliding_window: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_global_key_value_heads: int
    head_dim: int
    global_head_dim: int
    attention_k_eq_v: bool
    hidden_size_per_layer_input: int
    use_double_wide_mlp: bool
    enable_moe_block: bool
    final_logit_softcapping: Optional[float]
    max_position_embeddings: int
    rope_parameters: Dict[str, Any]
    default_anchor_layer: int
    default_relay_layer: int

    @property
    def has_kv_sharing(self) -> bool:
        return self.num_kv_shared_layers > 0

    @property
    def shared_tail_layers(self) -> Tuple[int, ...]:
        return tuple(range(self.first_kv_shared_layer, self.num_hidden_layers))

    @property
    def has_per_layer_inputs(self) -> bool:
        return self.hidden_size_per_layer_input > 0

    def stored_bank_layers(self, anchor_layer: Optional[int] = None) -> Tuple[int, ...]:
        anchor = self.default_anchor_layer if anchor_layer is None else anchor_layer
        return tuple(range(anchor + 1, self.first_kv_shared_layer))

    def is_global(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "full_attention"

    def layer_head_dim(self, layer_idx: int) -> int:
        return self.global_head_dim if self.is_global(layer_idx) else self.head_dim

    def layer_n_kv_heads(self, layer_idx: int) -> int:
        if self.is_global(layer_idx) and self.attention_k_eq_v:
            return self.num_global_key_value_heads
        return self.num_key_value_heads

    def layer_uses_k_eq_v(self, layer_idx: int) -> bool:
        return self.attention_k_eq_v and self.is_global(layer_idx)

    def estimate_kv_bytes_per_token(
        self,
        *,
        anchor_layer: Optional[int] = None,
        swa_bits: int = 4,
        global_bits: int = 16,
        group_size: int = 64,
        all_layers_bf16: bool = False,
    ) -> float:
        def elem_bytes(bits: int) -> float:
            if bits == 16:
                return 2.0
            return bits / 8.0 + 4.0 / group_size

        layers = range(self.num_hidden_layers) if all_layers_bf16 else self.stored_bank_layers(anchor_layer)
        total = 0.0
        for i in layers:
            is_g = self.is_global(i)
            dim = self.layer_head_dim(i)
            n_kv = self.layer_n_kv_heads(i)
            tensors = 1 if (not all_layers_bf16 and self.layer_uses_k_eq_v(i)) else 2
            b = 16 if all_layers_bf16 else (global_bits if is_g else swa_bits)
            total += tensors * n_kv * dim * elem_bytes(b)
        return total

    def mlp_tail_compute_fraction(self) -> float:
        front_units = self.first_kv_shared_layer
        tail_mult = 2 if self.use_double_wide_mlp else 1
        tail_units = self.num_kv_shared_layers * tail_mult
        return tail_units / max(1, front_units + tail_units)

    def to_model_spec(self, *, model_id: str = "") -> ModelSpec:
        norm_types = tuple("global" if t == "full_attention" else "swa" for t in self.layer_types)
        return ModelSpec(
            family="gemma4",
            model_type=self.model_type,
            model_id=model_id or self.model_type,
            num_layers=self.num_hidden_layers,
            layer_types=norm_types,
            kv_shared_from=self.previous_kvs,
            anchor_layer=self.default_anchor_layer,
            relay_layer=self.default_relay_layer,
            sliding_window=self.sliding_window,
            hidden_size=self.hidden_size,
            max_position_embeddings=self.max_position_embeddings,
            supports_minimal_cone=self.has_kv_sharing,
            supports_affine_deltanet=False,
            estimated_bank_kb_per_tok=round(
                self.estimate_kv_bytes_per_token(swa_bits=4, global_bits=16) / 1024.0, 3
            ),
            extra=self.to_dict(),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["stored_bank_layers"] = list(self.stored_bank_layers())
        d["full_42l_bf16_kb_per_tok"] = round(
            self.estimate_kv_bytes_per_token(all_layers_bf16=True) / 1024.0, 3
        )
        d["compact_bank_kb_per_tok"] = round(
            self.estimate_kv_bytes_per_token(swa_bits=4, global_bits=16) / 1024.0, 3
        )
        d["compact_int8g_bank_kb_per_tok"] = round(
            self.estimate_kv_bytes_per_token(swa_bits=4, global_bits=8) / 1024.0, 3
        )
        d["compression_vs_full_bf16"] = round(
            self.estimate_kv_bytes_per_token(all_layers_bf16=True)
            / max(1e-6, self.estimate_kv_bytes_per_token(swa_bits=4, global_bits=16)),
            2,
        )
        d["shared_tail_mlp_fraction"] = round(self.mlp_tail_compute_fraction(), 4)
        return d

    def summary(self) -> str:
        full_kb = self.estimate_kv_bytes_per_token(all_layers_bf16=True) / 1024.0
        comp_kb = self.estimate_kv_bytes_per_token(swa_bits=4, global_bits=16) / 1024.0
        ratio = full_kb / max(1e-6, comp_kb)
        shared_map = {j: self.previous_kvs[j] for j in self.shared_tail_layers}
        shared_str = (
            f"{self.num_kv_shared_layers} shared layers "
            f"(L{self.first_kv_shared_layer}..L{self.num_hidden_layers - 1} -> "
            f"sources {sorted(set(shared_map.values()))}, "
            f"{self.mlp_tail_compute_fraction() * 100:.1f}% of MLP FLOPs)"
            if self.has_kv_sharing
            else "0 shared layers"
        )
        return (
            f"Gemma4Topology({self.model_type}): "
            f"{self.num_hidden_layers}L ({shared_str}) | "
            f"KV globals={list(self.kv_global_layers)} | "
            f"anchor=L{self.default_anchor_layer}, relay=L{self.default_relay_layer} | "
            f"SWA-W={self.sliding_window} (D={self.head_dim}), "
            f"Global(D={self.global_head_dim}, k_eq_v={self.attention_k_eq_v}) | "
            f"KV heads={self.num_key_value_heads}/{self.num_global_key_value_heads}, "
            f"PLE={self.hidden_size_per_layer_input}, MoE={self.enable_moe_block} | "
            f"Bank={comp_kb:.2f} KB/tok ({ratio:.2f}x vs {full_kb:.2f} KB/tok full BF16)"
        )


def unwrap_gemma4(model: Any) -> Tuple[Any, Any, Any]:
    if hasattr(model, "language_model"):
        text_lm = model.language_model
        return model, text_lm, text_lm.model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model, model, model.model
    raise TypeError(
        f"Unsupported model type {type(model).__name__}; expected Gemma-4 text/VLM model."
    )


def _choose_anchor_and_relay(kv_global_layers: Tuple[int, ...]) -> Tuple[int, int]:
    if not kv_global_layers:
        raise ValueError("Model has no global attention layers in the KV-producing stack.")
    anchor = kv_global_layers[0]
    n = len(kv_global_layers)
    if n == 1:
        relay = anchor
    elif n in (2, 3):
        relay = kv_global_layers[1]
    elif n == 4:
        relay = kv_global_layers[2]
    else:
        relay = kv_global_layers[(n - 1) // 2]
    return anchor, relay


def inspect_topology(model: Any) -> Gemma4Topology:
    """Inspect a loaded Gemma-4 model and derive its exact topology."""
    _, text_lm, text_backbone = unwrap_gemma4(model)
    cfg = text_backbone.config

    num_layers = int(cfg.num_hidden_layers)
    num_shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
    first_shared = num_layers - num_shared
    layer_types = tuple(cfg.layer_types)
    if len(layer_types) != num_layers:
        raise ValueError(
            f"layer_types length {len(layer_types)} != num_hidden_layers {num_layers}"
        )

    global_layers = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
    kv_global_layers = tuple(i for i in global_layers if i < first_shared)
    kv_sliding_layers = tuple(
        i for i in range(first_shared) if layer_types[i] == "sliding_attention"
    )
    previous_kvs = tuple(getattr(text_backbone, "previous_kvs", list(range(num_layers))))

    n_kv = int(cfg.num_key_value_heads)
    n_global_kv = int(getattr(cfg, "num_global_key_value_heads", None) or n_kv)
    global_head_dim = int(getattr(cfg, "global_head_dim", None) or cfg.head_dim)
    anchor, relay = _choose_anchor_and_relay(kv_global_layers)

    return Gemma4Topology(
        model_type=str(getattr(cfg, "model_type", "gemma4_text")),
        num_hidden_layers=num_layers,
        num_kv_shared_layers=num_shared,
        first_kv_shared_layer=first_shared,
        layer_types=layer_types,
        global_layers=global_layers,
        kv_global_layers=kv_global_layers,
        kv_sliding_layers=kv_sliding_layers,
        previous_kvs=previous_kvs,
        sliding_window=int(cfg.sliding_window),
        hidden_size=int(cfg.hidden_size),
        intermediate_size=int(cfg.intermediate_size),
        num_attention_heads=int(cfg.num_attention_heads),
        num_key_value_heads=n_kv,
        num_global_key_value_heads=n_global_kv,
        head_dim=int(cfg.head_dim),
        global_head_dim=global_head_dim,
        attention_k_eq_v=bool(getattr(cfg, "attention_k_eq_v", False)),
        hidden_size_per_layer_input=int(getattr(cfg, "hidden_size_per_layer_input", 0) or 0),
        use_double_wide_mlp=bool(getattr(cfg, "use_double_wide_mlp", False)),
        enable_moe_block=bool(getattr(cfg, "enable_moe_block", False)),
        final_logit_softcapping=getattr(cfg, "final_logit_softcapping", None),
        max_position_embeddings=int(getattr(cfg, "max_position_embeddings", 131072)),
        rope_parameters=dict(getattr(cfg, "rope_parameters", {}) or {}),
        default_anchor_layer=anchor,
        default_relay_layer=relay,
    )


class Gemma4Adapter:
    """ModelAdapter implementation for the Gemma-4 family."""

    family = "gemma4"

    def matches(self, model_or_config: Any) -> bool:
        if isinstance(model_or_config, dict) and not hasattr(model_or_config, "parameters"):
            mt = str(model_or_config.get("model_type", model_or_config.get("text_config", {}).get("model_type", "")))
            return mt.startswith("gemma4")
        try:
            _, _, tb = unwrap_gemma4(model_or_config)
            cfg = getattr(tb, "config", None)
            mt = str(getattr(cfg, "model_type", ""))
            return mt.startswith("gemma4") or hasattr(cfg, "num_kv_shared_layers")
        except Exception:
            return False

    def inspect(self, model: Any, *, model_id: str = "") -> ModelSpec:
        return inspect_topology(model).to_model_spec(model_id=model_id)

    def default_bank_format(self, spec: ModelSpec) -> BankFormatSpec:
        return BankFormatSpec(
            schema="rkbank_gemma4_v1",
            global_bits=16,
            local_bits=4,
            state_bits=16,
            group_size=64,
        )

    def default_granularity(self, hardware: HardwareProfile) -> str:
        return "block64" if hardware.prefer_contiguous_blocks else "token"
