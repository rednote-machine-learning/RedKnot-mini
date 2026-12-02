"""RedKnot-mini: Consumer-hardware non-prefix KV cache reuse on Apple Silicon (MLX)."""

from .arch import Gemma4Topology, inspect_topology, unwrap_gemma4
from .attention import score_queries_causal, sparse_position_attention
from .bank import BankStore, DocumentBank, capture_document_bank, load_bank, save_bank
from .engine import GenerationResult, PrefillStats, RedKnotEngine, get_memory_snapshot
from .router import PrefixFirstRouter, RouteDecision, RouterStats
from .selector import DocumentSpan, SelectionConfig
from .store import IndexedChunk, LocalKnowledgeStore
from .thinking import OnlineRuminationGuard, RuminationEvent, TrajectoryReport, classify_trajectory

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BankStore",
    "DocumentBank",
    "DocumentSpan",
    "Gemma4Topology",
    "GenerationResult",
    "IndexedChunk",
    "LocalKnowledgeStore",
    "OnlineRuminationGuard",
    "PrefixFirstRouter",
    "PrefillStats",
    "RedKnotEngine",
    "RouteDecision",
    "RouterStats",
    "RuminationEvent",
    "SelectionConfig",
    "TrajectoryReport",
    "capture_document_bank",
    "classify_trajectory",
    "get_memory_snapshot",
    "inspect_topology",
    "load_bank",
    "save_bank",
    "score_queries_causal",
    "sparse_position_attention",
    "unwrap_gemma4",
]
