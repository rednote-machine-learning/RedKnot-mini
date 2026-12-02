"""Backend-agnostic core contracts, adaptive planning, selection, and tiered hot/cold storage.

ARCHITECTURAL INVARIANT (enforced by tests/test_architecture_boundaries.py):
No module inside ``redknot_mini.core`` may ever import MLX, PyTorch, Triton,
llama_cpp, ExLlamaV3, or ``redknot_mini.backends``.
"""
from .contracts import (
    BankArtifact,
    BankFormatSpec,
    CancelledError,
    ContextSpan,
    DecodeConfig,
    FrontState,
    HardwareProfile,
    InferenceBackend,
    ModelAdapter,
    ModelSpec,
    PrefillOutput,
    check_cancelled,
)
from .planner import AdaptivePlan, AdaptivePlanner
from .router import PrefixFirstRouter, RouteDecision, RouterStats, longest_common_prefix
from .selector import (
    METHODS,
    DocumentSpan,
    SelectionConfig,
    build_region_masks,
    compute_score_concentration,
    default_question_positions,
    extract_contiguous_spans,
    make_random_scores,
    resolve_boundary_widths,
    select_active_positions,
)
from .thinking import (
    OnlineRuminationGuard,
    RuminationEvent,
    TrajectoryReport,
    classify_trajectory,
)
from .tiered_store import (
    AsyncBankBuilder,
    ColdChunkRecord,
    ScanReport,
    TieredStore,
    chunk_token_ids,
    encode_no_bos,
    format_prompt_with_documents,
    sha256_tokens,
)

__all__ = [
    "METHODS",
    "AdaptivePlan",
    "AdaptivePlanner",
    "AsyncBankBuilder",
    "BankArtifact",
    "BankFormatSpec",
    "CancelledError",
    "ColdChunkRecord",
    "ContextSpan",
    "DecodeConfig",
    "DocumentSpan",
    "FrontState",
    "HardwareProfile",
    "InferenceBackend",
    "ModelAdapter",
    "ModelSpec",
    "OnlineRuminationGuard",
    "PrefixFirstRouter",
    "PrefillOutput",
    "RouteDecision",
    "RouterStats",
    "RuminationEvent",
    "ScanReport",
    "SelectionConfig",
    "TieredStore",
    "TrajectoryReport",
    "build_region_masks",
    "check_cancelled",
    "chunk_token_ids",
    "classify_trajectory",
    "compute_score_concentration",
    "default_question_positions",
    "encode_no_bos",
    "extract_contiguous_spans",
    "format_prompt_with_documents",
    "longest_common_prefix",
    "make_random_scores",
    "resolve_boundary_widths",
    "select_active_positions",
    "sha256_tokens",
]
