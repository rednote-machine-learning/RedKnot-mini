"""Synthetic tiny Gemma-4 MLX fixtures covering both E4B (PLE + KV sharing) and 26B (MoE + K=V)."""
from __future__ import annotations

import mlx.core as mx
import pytest
from mlx_lm.models import gemma4_text


class DummyTokenizer:
    """Deterministic lightweight tokenizer for unit testing without HF downloads."""

    bos_token = "<bos>"
    eos_token_ids = {1, 2}
    vocab = {"<bos>": 3, "<|turn>": 4, "<turn|>": 5, "<|thought|>": 6}

    def encode(self, text: str, add_special_tokens: bool = False):
        out = []
        for word in text.split():
            if word in self.vocab:
                out.append(self.vocab[word])
            else:
                out.append(16 + (sum(ord(c) for c in word) % 480))
        return out or [16]

    def decode(self, ids, skip_special_tokens: bool = True):
        skip = {1, 2, 3, 4, 5, 6} if skip_special_tokens else set()
        return " ".join(f"tok{int(i)}" for i in ids if int(i) not in skip)


@pytest.fixture
def tiny_e4b_model():
    """Tiny Gemma-4 E4B-style model: 12 layers, 4 shared KV tail layers, PLE, SWA-16 + Global."""
    mx.random.seed(42)
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=128,
        num_hidden_layers=12,
        intermediate_size=256,
        num_attention_heads=4,
        head_dim=64,
        global_head_dim=128,
        num_key_value_heads=2,
        num_global_key_value_heads=None,
        num_kv_shared_layers=4,  # L0..L7 produce KV (globals L3, L7); L8..L11 share KV!
        vocab_size=512,
        vocab_size_per_layer_input=512,
        hidden_size_per_layer_input=32,
        sliding_window=16,
        sliding_window_pattern=4,
        max_position_embeddings=2048,
        attention_k_eq_v=False,
        final_logit_softcapping=30.0,
        use_double_wide_mlp=True,
        enable_moe_block=False,
        layer_types=[
            "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
        ],
        tie_word_embeddings=True,
    )
    model = gemma4_text.Model(args)
    mx.eval(model.parameters())
    return model, DummyTokenizer()


@pytest.fixture
def tiny_26b_moe_model():
    """Tiny Gemma-4 26B-A4B style model: 9 layers, 0 shared KV, MoE, K=V on global layers."""
    mx.random.seed(123)
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=128,
        num_hidden_layers=9,
        intermediate_size=256,
        num_attention_heads=4,
        head_dim=64,
        global_head_dim=128,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        num_kv_shared_layers=0,
        vocab_size=512,
        vocab_size_per_layer_input=512,
        hidden_size_per_layer_input=0,
        sliding_window=16,
        sliding_window_pattern=3,
        max_position_embeddings=2048,
        attention_k_eq_v=True,
        final_logit_softcapping=30.0,
        use_double_wide_mlp=False,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=128,
        layer_types=[
            "sliding_attention", "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "full_attention",
        ],
        tie_word_embeddings=True,
    )
    model = gemma4_text.Model(args)
    mx.eval(model.parameters())
    return model, DummyTokenizer()
