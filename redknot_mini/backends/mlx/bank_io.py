"""Early-Exit compact offline KV bank capture, atomic safetensors storage, and mmap loading.

Key edge optimizations for Apple Silicon + Gemma 4:
1. Early-Exit Capture: stops forward pass at ``first_kv_shared_layer - 1``
   (layer 23 on Gemma-4-E4B, layer 14 on E2B), skipping 43%-57% of model layers
   (and up to 73% of MLP FLOPs on E2B) during offline indexing.
2. Asymmetric Mixed Precision: stores Global layers in Pre-pRoPE BF16/FP16
   (or optional INT8; single tensor for K=V models) and SWA layers in native
   MLX group-64 INT4 (``~20.4 KB/tok`` on E4B, ``~6.25 KB/tok`` on E2B).
3. Zero-Byte Overlap Stripping: optional ``left_overlap`` warmup provides real
   continuous left SWA context while stripping the overlap before serialization.
4. Zero-Copy Unified Memory Load: ``mx.load`` memory-maps ``.safetensors`` files
   directly into Apple Silicon Unified Memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...models.gemma4 import Gemma4Topology, inspect_topology, unwrap_gemma4
from .quant import QuantPayload, pack_kv, unpack_kv


BANK_FORMAT_VERSION = "redknot-mini-bank-v1"


@dataclass
class DocumentBank:
    """In-memory or mmap-backed compact offline KV bank for one document chunk."""

    doc_id: str
    num_tokens: int
    anchor_layer: int
    first_kv_shared_layer: int
    swa_bits: int
    global_bits: int
    group_size: int
    dtype_name: str
    left_trim: int
    # Keyed by (layer_idx, kind) where kind in {"k", "v", "raw_k"}
    tensors: Dict[Tuple[int, str], QuantPayload]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return sum(p.nbytes for p in self.tensors.values())

    @property
    def kb_per_token(self) -> float:
        return (self.nbytes / max(1, self.num_tokens)) / 1024.0


def compute_bank_key(
    *,
    model_id: str,
    token_ids: Sequence[int],
    anchor_layer: int,
    first_kv_shared_layer: int,
    swa_bits: int,
    global_bits: int,
    group_size: int,
    left_trim: int = 0,
) -> str:
    """Deterministic SHA-256 content address for an offline KV bank."""
    h = hashlib.sha256()
    header = (
        f"{BANK_FORMAT_VERSION}|{model_id}|a={anchor_layer}|s={first_kv_shared_layer}|"
        f"swa={swa_bits}|glb={global_bits}|gs={group_size}|trim={left_trim}|len={len(token_ids)}|"
    )
    h.update(header.encode("utf-8"))
    arr = np.asarray(token_ids, dtype=np.int32)
    h.update(arr.tobytes())
    return h.hexdigest()


def _dtype_to_name(dtype: mx.Dtype) -> str:
    if dtype == mx.bfloat16:
        return "bfloat16"
    if dtype == mx.float16:
        return "float16"
    if dtype == mx.float32:
        return "float32"
    return str(dtype)


def _name_to_dtype(name: str) -> mx.Dtype:
    return {
        "bfloat16": mx.bfloat16,
        "float16": mx.float16,
        "float32": mx.float32,
    }.get(name, mx.bfloat16)


def _compute_chunk_ple(text_backbone: Any, chunk_ids: mx.array, h_scaled: mx.array) -> Optional[mx.array]:
    """Compute per-layer inputs strictly for one chunk (bounds memory on 16GB Macs)."""
    if not getattr(text_backbone, "hidden_size_per_layer_input", 0):
        return None
    pli = text_backbone._get_per_layer_inputs(chunk_ids, None)
    return text_backbone._project_per_layer_inputs(h_scaled, pli)


def _finish_decoder_layer_dense(
    layer: Any,
    residual: mx.array,
    attn_out: mx.array,
    per_layer_input: Optional[mx.array],
) -> mx.array:
    """Exact mirror of mlx-lm Gemma4 DecoderLayer post-attention + FFN/MoE + PLE + scalar."""
    h = residual + layer.post_attention_layernorm(attn_out)
    res2 = h
    if layer.enable_moe:
        h1 = layer.post_feedforward_layernorm_1(layer.mlp(layer.pre_feedforward_layernorm(h)))
        top_k_indices, top_k_weights = layer.router(h)
        h2 = layer.post_feedforward_layernorm_2(
            layer.experts(layer.pre_feedforward_layernorm_2(h), top_k_indices, top_k_weights)
        )
        h = h1 + h2
    else:
        h = layer.mlp(layer.pre_feedforward_layernorm(h))
    h = res2 + layer.post_feedforward_layernorm(h)

    if (
        layer.per_layer_input_gate is not None
        and layer.per_layer_projection is not None
        and layer.post_per_layer_input_norm is not None
        and per_layer_input is not None
    ):
        res3 = h
        gate = nn.gelu_approx(layer.per_layer_input_gate(h))
        gate = mx.multiply(gate, per_layer_input)
        gate = layer.post_per_layer_input_norm(layer.per_layer_projection(gate))
        h = res3 + gate

    if layer.layer_scalar is not None:
        h = h * layer.layer_scalar
    return h


def capture_document_bank(
    model: Any,
    token_ids: Sequence[int],
    *,
    doc_id: str,
    topology: Optional[Gemma4Topology] = None,
    anchor_layer: Optional[int] = None,
    swa_bits: int = 4,
    global_bits: int = 16,
    group_size: int = 64,
    chunk_size: int = 1024,
    left_trim: int = 0,
) -> Tuple[DocumentBank, float]:
    """Run Early-Exit offline capture for one document chunk and return ``(DocumentBank, elapsed_s)``.

    Executes strictly layers ``0 .. first_kv_shared_layer - 1`` in bounded chunks,
    skipping all KV-shared tail layers (43% of E4B layers / 57% of E2B layers).
    Only layers ``anchor_layer + 1 .. first_kv_shared_layer - 1`` are packed into
    the returned :class:`DocumentBank`.
    """
    t0 = time.perf_counter()
    _, text_lm, text_backbone = unwrap_gemma4(model)
    topo = inspect_topology(model) if topology is None else topology
    anchor = topo.default_anchor_layer if anchor_layer is None else int(anchor_layer)

    ids_list = [int(t) for t in token_ids]
    total_len = len(ids_list)
    if left_trim < 0 or left_trim >= total_len:
        raise ValueError(f"Invalid left_trim={left_trim} for total_len={total_len}")
    kept_len = total_len - left_trim

    cache = text_lm.make_cache()  # length == first_kv_shared_layer
    store_layers = set(topo.stored_bank_layers(anchor))
    chunk_parts: Dict[Tuple[int, str], List[QuantPayload]] = {}

    embed_dtype = mx.bfloat16
    from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention

    for start in range(0, total_len, chunk_size):
        end = min(total_len, start + chunk_size)
        chunk_ids = mx.array(ids_list[start:end], dtype=mx.int32)[None]  # (1, C)
        h = text_backbone.embed_tokens(chunk_ids) * text_backbone.embed_scale
        embed_dtype = h.dtype
        pli = _compute_chunk_ple(text_backbone, chunk_ids, h)

        # Build masks once per attention type for this chunk
        mask_by_type: Dict[str, Any] = {}
        for i in range(topo.first_kv_shared_layer):
            layer = text_backbone.layers[i]
            attn = layer.self_attn
            c = cache[i]
            ltype = layer.layer_type
            if ltype not in mask_by_type:
                if ltype == "full_attention":
                    mask_by_type[ltype] = create_attention_mask(h, c)
                else:
                    mask_by_type[ltype] = create_attention_mask(
                        h, c, window_size=topo.sliding_window
                    )
            mask = mask_by_type[ltype]

            residual = h
            normed = layer.input_layernorm(h)
            B, C_len, _ = normed.shape

            q = attn.q_norm(attn.q_proj(normed).reshape(B, C_len, attn.n_heads, attn.head_dim))
            raw_k = attn.k_proj(normed).reshape(B, C_len, attn.n_kv_heads, attn.head_dim)
            raw_v = raw_k if attn.use_k_eq_v else attn.v_proj(normed).reshape(
                B, C_len, attn.n_kv_heads, attn.head_dim
            )

            k_pre = attn.k_norm(raw_k)
            v_pre = attn.v_norm(raw_v)

            # Capture Pre-RoPE tensors for stored layers (dropping any left_trim prefix)
            if i in store_layers and end > left_trim:
                lo = max(0, left_trim - start)
                is_g = topo.is_global(i)
                bits = global_bits if is_g else swa_bits
                if attn.use_k_eq_v:
                    # K=V global layer: store raw pre-norm K only (2x storage savings)
                    payload = pack_kv(raw_k[0, lo:], bits=bits, group_size=group_size)
                    chunk_parts.setdefault((i, "raw_k"), []).append(payload)
                else:
                    k_pay = pack_kv(k_pre[0, lo:], bits=bits, group_size=group_size)
                    v_pay = pack_kv(v_pre[0, lo:], bits=bits, group_size=group_size)
                    chunk_parts.setdefault((i, "k"), []).append(k_pay)
                    chunk_parts.setdefault((i, "v"), []).append(v_pay)

            offset = mx.array(c.offset)
            q_rot = attn.rope(q.transpose(0, 2, 1, 3), offset=offset)
            k_rot = attn.rope(k_pre.transpose(0, 2, 1, 3), offset=offset)
            v_t = v_pre.transpose(0, 2, 1, 3)

            k_cat, v_cat = c.update_and_fetch(k_rot, v_t)
            attn_out = scaled_dot_product_attention(
                q_rot, k_cat, v_cat, cache=c, scale=attn.scale, mask=mask
            )
            attn_out = attn.o_proj(attn_out.transpose(0, 2, 1, 3).reshape(B, C_len, -1))

            pli_i = pli[:, :, i, :] if pli is not None else None
            h = _finish_decoder_layer_dense(layer, residual, attn_out, pli_i)

        # Materialize this chunk so peak memory stays strictly bounded
        mx.eval(h)
        for vals in chunk_parts.values():
            mx.eval(*vals[-1].parts)

    # Concatenate chunked payloads per (layer_idx, kind)
    tensors: Dict[Tuple[int, str], QuantPayload] = {}
    for key, payloads in chunk_parts.items():
        if len(payloads) == 1:
            tensors[key] = payloads[0]
        else:
            n_parts = len(payloads[0].parts)
            merged = tuple(
                mx.concatenate([p.parts[j] for p in payloads], axis=0)
                for j in range(n_parts)
            )
            tensors[key] = QuantPayload(
                parts=merged,
                bits=payloads[0].bits,
                group_size=payloads[0].group_size,
            )
            mx.eval(*merged)

    # Explicitly release temporary capture cache
    del cache
    mx.clear_cache()

    elapsed = time.perf_counter() - t0
    bank = DocumentBank(
        doc_id=doc_id,
        num_tokens=kept_len,
        anchor_layer=anchor,
        first_kv_shared_layer=topo.first_kv_shared_layer,
        swa_bits=swa_bits,
        global_bits=global_bits,
        group_size=group_size,
        dtype_name=_dtype_to_name(embed_dtype),
        left_trim=left_trim,
        tensors=tensors,
        metadata={
            "format": BANK_FORMAT_VERSION,
            "capture_s": round(elapsed, 4),
            "early_exit_layer": topo.first_kv_shared_layer - 1,
            "skipped_shared_layers": topo.num_kv_shared_layers,
        },
    )
    return bank, elapsed


def save_bank(path: Path, bank: DocumentBank) -> int:
    """Atomically save a :class:`DocumentBank` to a single ``.safetensors`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays: Dict[str, mx.array] = {}
    layer_manifest: Dict[str, Dict[str, Any]] = {}
    for (layer_idx, kind), payload in sorted(bank.tensors.items()):
        prefix = f"L{layer_idx}.{kind}"
        layer_manifest[prefix] = {
            "layer": layer_idx,
            "kind": kind,
            "bits": payload.bits,
            "group_size": payload.group_size,
            "n_parts": len(payload.parts),
        }
        if len(payload.parts) == 1:
            arrays[f"{prefix}.data"] = payload.parts[0]
        else:
            arrays[f"{prefix}.w"] = payload.parts[0]
            arrays[f"{prefix}.scales"] = payload.parts[1]
            arrays[f"{prefix}.biases"] = payload.parts[2]

    meta = {
        "format": BANK_FORMAT_VERSION,
        "doc_id": bank.doc_id,
        "num_tokens": str(bank.num_tokens),
        "anchor_layer": str(bank.anchor_layer),
        "first_kv_shared_layer": str(bank.first_kv_shared_layer),
        "swa_bits": str(bank.swa_bits),
        "global_bits": str(bank.global_bits),
        "group_size": str(bank.group_size),
        "dtype_name": bank.dtype_name,
        "left_trim": str(bank.left_trim),
        "manifest": json.dumps(layer_manifest, separators=(",", ":")),
        "extra": json.dumps(bank.metadata, separators=(",", ":")),
    }

    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".safetensors", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        mx.save_safetensors(str(tmp_path), arrays, metadata=meta)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return path.stat().st_size


def load_bank(path: Path) -> Tuple[DocumentBank, float]:
    """Load a ``.safetensors`` :class:`DocumentBank` via MLX's zero-copy mmap loader."""
    t0 = time.perf_counter()
    arrays, meta = mx.load(str(path), return_metadata=True)
    if meta.get("format") != BANK_FORMAT_VERSION:
        raise ValueError(f"Unsupported bank format {meta.get('format')!r} in {path}")

    manifest = json.loads(meta["manifest"])
    tensors: Dict[Tuple[int, str], QuantPayload] = {}
    for prefix, info in manifest.items():
        layer_idx = int(info["layer"])
        kind = str(info["kind"])
        bits = int(info["bits"])
        group_size = int(info["group_size"])
        n_parts = int(info["n_parts"])
        if n_parts == 1:
            parts = (arrays[f"{prefix}.data"],)
        else:
            parts = (
                arrays[f"{prefix}.w"],
                arrays[f"{prefix}.scales"],
                arrays[f"{prefix}.biases"],
            )
        tensors[(layer_idx, kind)] = QuantPayload(parts=parts, bits=bits, group_size=group_size)

    elapsed = time.perf_counter() - t0
    bank = DocumentBank(
        doc_id=str(meta["doc_id"]),
        num_tokens=int(meta["num_tokens"]),
        anchor_layer=int(meta["anchor_layer"]),
        first_kv_shared_layer=int(meta["first_kv_shared_layer"]),
        swa_bits=int(meta["swa_bits"]),
        global_bits=int(meta["global_bits"]),
        group_size=int(meta["group_size"]),
        dtype_name=str(meta["dtype_name"]),
        left_trim=int(meta["left_trim"]),
        tensors=tensors,
        metadata=json.loads(meta.get("extra", "{}")),
    )
    return bank, elapsed


class BankStore:
    """Content-addressed local SSD store for compact offline KV banks."""

    def __init__(
        self,
        root_dir: Path | str,
        *,
        model_id: str,
        topology: Gemma4Topology,
        anchor_layer: Optional[int] = None,
        swa_bits: int = 4,
        global_bits: int = 16,
        group_size: int = 64,
    ):
        self.root = Path(root_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id
        self.topology = topology
        self.anchor_layer = (
            topology.default_anchor_layer if anchor_layer is None else int(anchor_layer)
        )
        self.swa_bits = swa_bits
        self.global_bits = global_bits
        self.group_size = group_size
        self._mem_cache: Dict[str, DocumentBank] = {}

    def key_for(self, token_ids: Sequence[int], *, left_trim: int = 0) -> str:
        return compute_bank_key(
            model_id=self.model_id,
            token_ids=token_ids,
            anchor_layer=self.anchor_layer,
            first_kv_shared_layer=self.topology.first_kv_shared_layer,
            swa_bits=self.swa_bits,
            global_bits=self.global_bits,
            group_size=self.group_size,
            left_trim=left_trim,
        )

    def path_for(self, bank_key: str) -> Path:
        return self.root / f"{bank_key[:24]}.safetensors"

    def has(self, bank_key: str) -> bool:
        return bank_key in self._mem_cache or self.path_for(bank_key).is_file()

    def get(self, bank_key: str, *, keep_in_memory: bool = False) -> Tuple[DocumentBank, float, bool]:
        """Return ``(bank, load_s, was_in_ram)``."""
        if bank_key in self._mem_cache:
            return self._mem_cache[bank_key], 0.0, True
        path = self.path_for(bank_key)
        if not path.is_file():
            raise FileNotFoundError(f"Bank not found on disk: {path}")
        bank, load_s = load_bank(path)
        if keep_in_memory:
            self._mem_cache[bank_key] = bank
        return bank, load_s, False

    def get_or_build(
        self,
        model: Any,
        token_ids: Sequence[int],
        *,
        left_trim: int = 0,
        chunk_size: int = 1024,
        keep_in_memory: bool = False,
    ) -> Tuple[DocumentBank, Dict[str, Any]]:
        """Load cached bank from SSD/RAM or build it via Early-Exit capture."""
        key = self.key_for(token_ids, left_trim=left_trim)
        path = self.path_for(key)
        if self.has(key):
            bank, load_s, in_ram = self.get(key, keep_in_memory=keep_in_memory)
            disk_bytes = path.stat().st_size if path.is_file() else bank.nbytes
            return bank, {
                "bank_key": key,
                "hit": True,
                "in_ram": in_ram,
                "capture_s": 0.0,
                "load_s": load_s,
                "disk_bytes": disk_bytes,
                "kb_per_token": bank.kb_per_token,
            }

        bank, capture_s = capture_document_bank(
            model,
            token_ids,
            doc_id=key,
            topology=self.topology,
            anchor_layer=self.anchor_layer,
            swa_bits=self.swa_bits,
            global_bits=self.global_bits,
            group_size=self.group_size,
            chunk_size=chunk_size,
            left_trim=left_trim,
        )
        disk_bytes = save_bank(path, bank)
        if keep_in_memory:
            self._mem_cache[key] = bank
        return bank, {
            "bank_key": key,
            "hit": False,
            "in_ram": False,
            "capture_s": capture_s,
            "load_s": 0.0,
            "disk_bytes": disk_bytes,
            "kb_per_token": disk_bytes / max(1, bank.num_tokens) / 1024.0,
        }

    def clear_ram_cache(self) -> None:
        self._mem_cache.clear()
        mx.clear_cache()

    def disk_usage_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.glob("*.safetensors"))
