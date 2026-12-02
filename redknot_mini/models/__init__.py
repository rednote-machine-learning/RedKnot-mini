"""Model-family topology adapters and auto-discovery registry."""
from .gemma4 import Gemma4Adapter, Gemma4Topology, inspect_topology, unwrap_gemma4
from .qwen3_5 import Qwen35Adapter, Qwen35Topology, inspect_qwen35_topology, unwrap_qwen35
from .registry import detect_model_adapter, inspect_any_model

__all__ = [
    "Gemma4Adapter",
    "Gemma4Topology",
    "Qwen35Adapter",
    "Qwen35Topology",
    "detect_model_adapter",
    "inspect_any_model",
    "inspect_qwen35_topology",
    "inspect_topology",
    "unwrap_gemma4",
    "unwrap_qwen35",
]
