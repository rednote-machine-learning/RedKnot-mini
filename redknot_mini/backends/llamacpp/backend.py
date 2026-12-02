"""Unified llama.cpp light-patch backend contract (v0.3 target: Mac Metal + RTX 4090 CUDA + Vulkan).

See ``docs/LLAMACPP_DESIGN.md`` for the ~600-800 LOC C++ patch blueprint:
  - Patch 1 (~30 LOC in src/models/gemma4.cpp): lossless 1-row MinimalCone (2.0x-2.7x)
  - Patch 2 (~600 LOC): Early-Exit .rkbank export (incl. DeltaNet v=0, state=I -> M_d)
    and contiguous block64/chunk split-graph hybrid hot/warm prefill.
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


class LlamaCppBackend:
    """Contract-compliant placeholder for the upcoming ``redknot-llama`` C++ backend."""

    name = "llamacpp"

    def __init__(self, gguf_path: str | Path, *, spec: Optional[ModelSpec] = None):
        self.gguf_path = Path(gguf_path)
        self.spec = spec  # type: ignore[assignment]
        self.tokenizer = None

    def _not_ready(self, method: str) -> Any:
        raise NotImplementedError(
            f"LlamaCppBackend.{method}() requires the redknot-llama C++ light patch (v0.3). "
            "See docs/LLAMACPP_DESIGN.md or use MLXBackend (macOS Apple Silicon / Linux mlx[cuda])."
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
