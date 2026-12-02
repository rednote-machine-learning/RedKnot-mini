"""ExLlamaV3 (EXL3) consumer RTX 4090 / 5090 CUDA backend contract.

Targets single-GPU NVIDIA workstations where EXL3 3.5-4bpw trellis quantization
and native k8v4 KV cache compression unlock 128K-256K context for Qwen3.8-27B
and Gemma-4-26B-A4B inside 24 GB VRAM with Python-level per-layer RedKnot hooks.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ...core.contracts import (
    BankArtifact,
    BankFormatSpec,
    ContextSpan,
    DecodeConfig,
    FrontState,
    ModelSpec,
    PrefillOutput,
)


class ExLlamaV3Backend:
    """Contract-compliant placeholder for the optional RTX 4090 EXL3 backend."""

    name = "exllamav3"

    def __init__(self, model_dir: str | Path, *, spec: Optional[ModelSpec] = None):
        self.model_dir = Path(model_dir)
        self.spec = spec  # type: ignore[assignment]
        self.tokenizer = None

    def _not_ready(self, method: str) -> Any:
        raise NotImplementedError(
            f"ExLlamaV3Backend.{method}() is scheduled for the RTX 4090 EXL3 milestone. "
            "On Linux RTX 4090 you can already run MLXBackend via `pip install 'mlx[cuda]'`."
        )

    def encode_chunk_bank(self, token_ids: Sequence[int], output_path: Path, *, bank_key: str, fmt: Optional[BankFormatSpec] = None, left_trim: int = 0, cancel_event: Optional[threading.Event] = None) -> BankArtifact:
        return self._not_ready("encode_chunk_bank")

    def load_bank(self, path: Path) -> Any:
        return self._not_ready("load_bank")

    def prefill_prefix_cache(self, token_ids: Sequence[int], prefix_len: int, *, cancel_event: Optional[threading.Event] = None) -> PrefillOutput:
        return self._not_ready("prefill_prefix_cache")

    def prefill_lossless(self, token_ids: Sequence[int], *, cancel_event: Optional[threading.Event] = None) -> PrefillOutput:
        return self._not_ready("prefill_lossless")

    def prefill_front_and_score(self, token_ids: Sequence[int], question_positions: Sequence[int], *, need_scores: bool = True, cancel_event: Optional[threading.Event] = None) -> FrontState:
        return self._not_ready("prefill_front_and_score")

    def prefill_hybrid_tail(self, front: FrontState, token_ids: Sequence[int], spans: Sequence[ContextSpan], bank_map: Dict[str, Any], selection_cfg: Any, *, question_positions: Optional[Sequence[int]] = None, minimal_cone: bool = True, cancel_event: Optional[threading.Event] = None) -> PrefillOutput:
        return self._not_ready("prefill_hybrid_tail")

    def decode(self, prefill_out: PrefillOutput, cfg: DecodeConfig, *, prompt_tokens: Sequence[int] = (), keep_prefix_cache: bool = False, cancel_event: Optional[threading.Event] = None) -> Any:
        return self._not_ready("decode")
