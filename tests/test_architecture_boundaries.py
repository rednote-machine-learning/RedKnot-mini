"""AST architectural boundary guardrails & Protocol conformance tests.

Enforces the anti-spaghetti redline:
  - ``redknot_mini/core/`` MUST NEVER import ``mlx``, ``mlx_lm``, ``torch``,
    ``triton``, ``llama_cpp``, ``exllamav3``, or ``redknot_mini.backends``.
  - ``redknot_mini/models/`` MUST NEVER import ``redknot_mini.backends``.
  - All backends satisfy ``InferenceBackend``; all model adapters satisfy ``ModelAdapter``.
"""
from __future__ import annotations

import ast
from pathlib import Path

from redknot_mini.backends import ExLlamaV3Backend, LlamaCppBackend, MLXBackend
from redknot_mini.core.contracts import InferenceBackend, ModelAdapter
from redknot_mini.models import Gemma4Adapter, Qwen35Adapter, detect_model_adapter

FORBIDDEN_IN_CORE = {
    "mlx",
    "mlx_lm",
    "torch",
    "triton",
    "llama_cpp",
    "exllamav3",
    "vllm",
    "sglang",
}


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                found.add(mod.split(".")[0])
                found.add(mod)
    return found


def test_core_layer_has_zero_framework_or_backend_imports():
    core_dir = Path(__file__).resolve().parent.parent / "redknot_mini" / "core"
    py_files = sorted(core_dir.glob("*.py"))
    assert len(py_files) >= 6

    violations = []
    for f in py_files:
        imps = _collect_imports(f)
        bad = imps & FORBIDDEN_IN_CORE
        if bad or any("backends" in x for x in imps):
            violations.append(f"{f.name}: {sorted(bad | {x for x in imps if 'backends' in x})}")
    assert not violations, f"Architecture boundary violated in core/: {violations}"


def test_models_layer_has_zero_backend_imports():
    models_dir = Path(__file__).resolve().parent.parent / "redknot_mini" / "models"
    py_files = sorted(models_dir.glob("*.py"))
    assert len(py_files) >= 3

    violations = []
    for f in py_files:
        imps = _collect_imports(f)
        bad = imps & FORBIDDEN_IN_CORE
        if bad or any("backends" in x for x in imps):
            violations.append(f"{f.name}: {sorted(bad | {x for x in imps if 'backends' in x})}")
    assert not violations, f"Architecture boundary violated in models/: {violations}"


def test_protocol_conformance_and_registry(tiny_e4b_model):
    model, tok = tiny_e4b_model

    # ModelAdapter protocol conformance & auto-detection
    assert isinstance(Gemma4Adapter(), ModelAdapter)
    assert isinstance(Qwen35Adapter(), ModelAdapter)
    assert detect_model_adapter(model).family == "gemma4"
    assert detect_model_adapter({"model_type": "qwen3_5_text"}).family == "qwen3_5"

    # InferenceBackend protocol conformance across MLX, llama.cpp, and ExLlamaV3
    mlx_be = MLXBackend(model, tok, model_id="tiny-e4b", chunk_size=32)
    assert isinstance(mlx_be, InferenceBackend)
    assert isinstance(LlamaCppBackend("dummy.gguf"), InferenceBackend)
    assert isinstance(ExLlamaV3Backend("dummy_dir"), InferenceBackend)
