"""Automatic model-family detection and registry."""
from __future__ import annotations

from typing import Any, List

from ..core.contracts import ModelAdapter, ModelSpec
from .gemma4 import Gemma4Adapter
from .qwen3_5 import Qwen35Adapter

_ADAPTERS: List[ModelAdapter] = [
    Gemma4Adapter(),
    Qwen35Adapter(),
]


def detect_model_adapter(model_or_config: Any) -> ModelAdapter:
    for adapter in _ADAPTERS:
        if adapter.matches(model_or_config):
            return adapter
    raise TypeError(
        f"No RedKnot ModelAdapter registered for {type(model_or_config).__name__}. "
        f"Supported families: {[a.family for a in _ADAPTERS]}"
    )


def inspect_any_model(model: Any, *, model_id: str = "") -> ModelSpec:
    adapter = detect_model_adapter(model)
    return adapter.inspect(model, model_id=model_id)
