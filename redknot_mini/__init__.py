"""RedKnot-mini: Consumer-hardware non-prefix KV cache reuse on Apple Silicon (MLX)."""

from .arch import Gemma4Topology, inspect_topology, unwrap_gemma4
from .attention import score_queries_causal, sparse_position_attention
from .bank import BankStore, DocumentBank, capture_document_bank, load_bank, save_bank
from .engine import GenerationResult, PrefillStats, RedKnotEngine, get_memory_snapshot
from .planner import AdaptivePlan, AdaptivePlanner, HardwareProfile
from .qwen3_5 import (
    DeltaNetAffineSummary,
    Qwen35ChunkBank,
    Qwen35RedKnotEngine,
    Qwen35Topology,
    capture_qwen35_bank,
    compose_deltanet_state,
    compute_chunk_affine_operator,
    inspect_qwen35_topology,
    load_qwen35_bank,
    save_qwen35_bank,
)
from .router import PrefixFirstRouter, RouteDecision, RouterStats
from .selector import (
    DocumentSpan,
    SelectionConfig,
    compute_score_concentration,
    extract_contiguous_spans,
)
from .store import IndexedChunk, LocalKnowledgeStore
from .thinking import OnlineRuminationGuard, RuminationEvent, TrajectoryReport, classify_trajectory

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AdaptivePlan",
    "AdaptivePlanner",
    "BankStore",
    "DeltaNetAffineSummary",
    "DocumentBank",
    "DocumentSpan",
    "Gemma4Topology",
    "GenerationResult",
    "HardwareProfile",
    "IndexedChunk",
    "LocalKnowledgeStore",
    "OnlineRuminationGuard",
    "PrefixFirstRouter",
    "PrefillStats",
    "Qwen35ChunkBank",
    "Qwen35RedKnotEngine",
    "Qwen35Topology",
    "RedKnotEngine",
    "RouteDecision",
    "RouterStats",
    "RuminationEvent",
    "SelectionConfig",
    "TrajectoryReport",
    "capture_document_bank",
    "capture_qwen35_bank",
    "classify_trajectory",
    "compose_deltanet_state",
    "compute_chunk_affine_operator",
    "compute_score_concentration",
    "extract_contiguous_spans",
    "get_memory_snapshot",
    "inspect_qwen35_topology",
    "inspect_topology",
    "load_bank",
    "load_qwen35_bank",
    "save_bank",
    "save_qwen35_bank",
    "score_queries_causal",
    "sparse_position_attention",
    "unwrap_gemma4",
]
