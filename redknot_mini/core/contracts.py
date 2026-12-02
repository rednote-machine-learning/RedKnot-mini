"""Minimal core protocols and data contracts for RedKnot-mini.

Strictly pure Python + NumPy (zero MLX / PyTorch / llama.cpp imports).
"""
from __future__ import annotations

import platform
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np


class CancelledError(RuntimeError):
    """Raised when a cooperative ``cancel_event`` aborts prefill or decode."""


def check_cancelled(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("RedKnot execution cancelled by caller.")


@dataclass(frozen=True)
class ContextSpan:
    """Contiguous span ``[start, end)`` inside a prompt with hot/warm temperature metadata.

    - ``temperature == "warm"``: backed by a verified, non-stale ``.rkbank`` entry;
      eligible for sparse non-prefix reuse or O(1) DeltaNet affine state composition.
    - ``temperature == "hot"`` (or ``pinned_online == True``): dirty/edited file, cold
      first-miss, tool output, or schema; executed 100% online with zero bank build wait.
    """

    doc_id: str
    start: int
    end: int
    temperature: str = "warm"  # "warm" | "hot"
    pinned_online: bool = False
    content_sha256: str = ""
    bank_key: str = ""

    @property
    def span_id(self) -> str:
        return self.doc_id

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def is_warm_reusable(self) -> bool:
        return self.temperature == "warm" and not self.pinned_online


@dataclass(frozen=True)
class BankFormatSpec:
    """Backend-neutral compact bank quantization & schema specification."""

    schema: str  # "rkbank_gemma4_v1" | "rkbank_qwen35_v1"
    global_bits: int = 16
    local_bits: int = 4
    state_bits: int = 8
    group_size: int = 64
    prune_eps: float = 1e-4


@dataclass(frozen=True)
class ModelSpec:
    """Unified, backend-agnostic architectural topology descriptor."""

    family: str  # "gemma4" | "qwen3_5"
    model_type: str
    model_id: str
    num_layers: int
    layer_types: Tuple[str, ...]  # "swa" | "global" | "deltanet"
    kv_shared_from: Tuple[int, ...]  # previous_kvs mapping; identity if no sharing
    anchor_layer: int
    relay_layer: int
    sliding_window: int
    hidden_size: int
    max_position_embeddings: int
    supports_minimal_cone: bool
    supports_affine_deltanet: bool
    estimated_bank_kb_per_tok: float
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_kv_sharing(self) -> bool:
        return self.supports_minimal_cone


@dataclass(frozen=True)
class HardwareProfile:
    """Auto-detected local consumer hardware capabilities (zero GPU allocation)."""

    device_family: str  # "apple_silicon" | "cuda" | "cpu"
    device_name: str
    total_memory_gb: float
    transport_mode: str  # "unified_mmap" | "pinned_async_h2d" | "host_ram"
    recommended_chunk_size: int
    cache_limit_gb: float
    prefer_contiguous_blocks: bool = True

    @classmethod
    def detect(cls, *, prefer_contiguous_blocks: bool = True) -> "HardwareProfile":
        sys_name = platform.system()
        if sys_name == "Darwin" and platform.machine() == "arm64":
            mem_gb = 16.0
            dev_name = "Apple Silicon"
            try:
                mem_b = int(
                    subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
                )
                mem_gb = round(mem_b / (1024**3), 2)
            except Exception:
                pass
            try:
                dev_name = subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                ).strip()
            except Exception:
                pass
            cache_lim = 1.5 if mem_gb <= 24.0 else 4.0
            chunk_sz = 1024 if mem_gb <= 24.0 else 2048
            return cls(
                device_family="apple_silicon",
                device_name=dev_name,
                total_memory_gb=mem_gb,
                transport_mode="unified_mmap",
                recommended_chunk_size=chunk_sz,
                cache_limit_gb=cache_lim,
                prefer_contiguous_blocks=prefer_contiguous_blocks,
            )

        # Probe NVIDIA GPU via nvidia-smi without importing torch/cuda
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                first = out.splitlines()[0]
                name, mem_mb = [p.strip() for p in first.split(",", 1)]
                vram_gb = round(float(mem_mb) / 1024.0, 2)
                return cls(
                    device_family="cuda",
                    device_name=name,
                    total_memory_gb=vram_gb,
                    transport_mode="pinned_async_h2d",
                    recommended_chunk_size=2048 if vram_gb >= 20.0 else 1024,
                    cache_limit_gb=0.0,
                    prefer_contiguous_blocks=prefer_contiguous_blocks,
                )
        except Exception:
            pass

        return cls(
            device_family="cpu",
            device_name=platform.processor() or "CPU",
            total_memory_gb=16.0,
            transport_mode="host_ram",
            recommended_chunk_size=1024,
            cache_limit_gb=0.0,
            prefer_contiguous_blocks=prefer_contiguous_blocks,
        )


@dataclass
class BankArtifact:
    """Backend-agnostic descriptor for a persisted ``.rkbank`` file."""

    bank_key: str
    path: Path
    num_tokens: int
    disk_bytes: int
    capture_s: float
    schema: str
    handle: Any = None  # Optional in-memory backend handle


@dataclass
class DecodeConfig:
    """Generation parameters shared across backends."""

    max_tokens: int = 256
    temperature: float = 0.0
    anti_rumination: bool = True
    max_thought_tokens: Optional[int] = None
    early_close_answer_tokens: int = 128
    on_token: Optional[Callable[[int], None]] = None


@dataclass
class FrontState:
    """Opaque backend state produced at ``L_anchor`` plus backend-neutral anchor scores."""

    prompt_tokens: int
    anchor_layer: int
    anchor_scores: Optional[np.ndarray]  # shape (prompt_tokens,) float32
    front_s: float
    opaque: Any  # Backend-owned tensors/cache handles


@dataclass
class PrefillOutput:
    """Standardized result handed from prefill into native decode."""

    first_logits: Any
    cache: Any
    stats: Any


@runtime_checkable
class ModelAdapter(Protocol):
    """Protocol implemented by each model-family plugin (Gemma 4, Qwen 3.8, ...)."""

    family: str

    def matches(self, model_or_config: Any) -> bool: ...

    def inspect(self, model: Any, *, model_id: str = "") -> ModelSpec: ...

    def default_bank_format(self, spec: ModelSpec) -> BankFormatSpec: ...

    def default_granularity(self, hardware: HardwareProfile) -> str: ...


@runtime_checkable
class InferenceBackend(Protocol):
    """Minimal unified protocol implemented by MLX, llama.cpp, and ExLlamaV3 backends."""

    name: str
    spec: ModelSpec
    tokenizer: Any

    def encode_chunk_bank(
        self,
        token_ids: Sequence[int],
        output_path: Path,
        *,
        bank_key: str,
        fmt: Optional[BankFormatSpec] = None,
        left_trim: int = 0,
        cancel_event: Optional[threading.Event] = None,
    ) -> BankArtifact: ...

    def load_bank(self, path: Path) -> Any: ...

    def prefill_prefix_cache(
        self,
        token_ids: Sequence[int],
        prefix_len: int,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> PrefillOutput: ...

    def prefill_lossless(
        self,
        token_ids: Sequence[int],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> PrefillOutput: ...

    def prefill_front_and_score(
        self,
        token_ids: Sequence[int],
        question_positions: Sequence[int],
        *,
        need_scores: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> FrontState: ...

    def prefill_hybrid_tail(
        self,
        front: FrontState,
        token_ids: Sequence[int],
        spans: Sequence[ContextSpan],
        bank_map: Dict[str, Any],
        selection_cfg: Any,
        *,
        question_positions: Optional[Sequence[int]] = None,
        minimal_cone: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> PrefillOutput: ...

    def decode(
        self,
        prefill_out: PrefillOutput,
        cfg: DecodeConfig,
        *,
        prompt_tokens: Sequence[int] = (),
        keep_prefix_cache: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Any: ...
