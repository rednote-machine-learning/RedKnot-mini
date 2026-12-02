#!/usr/bin/env python3
"""E2: Early-Exit compact KV bank capture, disk compression, and zero-copy mmap load (64K)."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from redknot_mini.backends.mlx.bank_io import BankStore, load_bank
from redknot_mini.backends.mlx.gemma4_exec import RedKnotEngine, get_memory_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/gemma-4-e4b-it-4bit")
    parser.add_argument("--total-tokens", type=int, default=65536)
    parser.add_argument("--doc-chunk-tokens", type=int, default=4096)
    parser.add_argument("--prefill-chunk-size", type=int, default=1024)
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["bf16_global_int4_swa"],
        choices=["bf16_global_int4_swa", "int8_global_int4_swa", "bf16_lossless_nonshared", "all"],
    )
    parser.add_argument("--metal-cache-limit-gb", type=float, default=1.5)
    parser.add_argument("--cooldown", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/e2_bank.json"))
    args = parser.parse_args()

    if args.metal_cache_limit_gb > 0 and hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(int(args.metal_cache_limit_gb * 1e9))

    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.prefill_chunk_size)
    topo = engine.topology
    n_docs = args.total_tokens // args.doc_chunk_tokens
    docs = [
        [800 + ((d * 997 + i * 31) % 20000) for i in range(args.doc_chunk_tokens)]
        for d in range(n_docs)
    ]

    # Warmup 1 small capture
    with tempfile.TemporaryDirectory() as wdir:
        wstore = BankStore(wdir, model_id=args.model, topology=topo, swa_bits=4, global_bits=16)
        wstore.get_or_build(engine.outer_model, docs[0][:512], chunk_size=args.prefill_chunk_size)
    mx.clear_cache()

    all_configs = [
        ("bf16_global_int4_swa", 16, 4),
        ("int8_global_int4_swa", 8, 4),
        ("bf16_lossless_nonshared", 16, 16),
    ]
    selected_names = set(args.formats)
    configs = (
        all_configs
        if "all" in selected_names
        else [c for c in all_configs if c[0] in selected_names]
    )

    results = {}
    for label, g_bits, s_bits in configs:
        with tempfile.TemporaryDirectory(prefix=f"redknot_e2_{label}_") as td:
            store = BankStore(
                td,
                model_id=args.model,
                topology=topo,
                swa_bits=s_bits,
                global_bits=g_bits,
                group_size=64,
            )
            mx.reset_peak_memory()
            per_chunk_s = []
            keys = []
            total_disk_bytes = 0
            for d_idx, toks in enumerate(docs):
                bank, info = store.get_or_build(
                    engine.outer_model, toks, chunk_size=args.prefill_chunk_size, keep_in_memory=False
                )
                per_chunk_s.append(info["capture_s"])
                keys.append(info["bank_key"])
                total_disk_bytes += info["disk_bytes"]
                del bank
            mx.clear_cache()
            capture_mem = get_memory_snapshot()

            # Measure zero-copy mmap load time for ALL 16 chunks (64K total)
            store.clear_ram_cache()
            mx.reset_peak_memory()
            t_mmap0 = time.perf_counter()
            loaded_banks = []
            for key in keys:
                b, _, _ = store.get(key, keep_in_memory=False)
                loaded_banks.append(b)
            mmap_open_s = time.perf_counter() - t_mmap0

            # Also measure materializing all layer tensors from mmap into Metal unified memory
            t_mat0 = time.perf_counter()
            for b in loaded_banks:
                for pay in b.tensors.values():
                    mx.eval(*pay.parts)
            mmap_materialize_s = time.perf_counter() - t_mat0
            load_mem = get_memory_snapshot()
            del loaded_banks
            mx.clear_cache()

            full_42l_bf16_bytes = int(
                topo.estimate_kv_bytes_per_token(all_layers_bf16=True) * args.total_tokens
            )
            kb_per_tok = (total_disk_bytes / args.total_tokens) / 1024.0
            comp_vs_full = full_42l_bf16_bytes / max(1, total_disk_bytes)

            entry = {
                "global_bits": g_bits,
                "swa_bits": s_bits,
                "num_chunks": n_docs,
                "chunk_tokens": args.doc_chunk_tokens,
                "total_tokens": args.total_tokens,
                "early_exit_layer": topo.first_kv_shared_layer - 1,
                "skipped_shared_layers": topo.num_kv_shared_layers,
                "disk_bytes": total_disk_bytes,
                "disk_mb": round(total_disk_bytes / (1024**2), 2),
                "disk_gb": round(total_disk_bytes / (1024**3), 3),
                "kb_per_token": round(kb_per_tok, 3),
                "compression_vs_all_layers_bf16": round(comp_vs_full, 2),
                "mean_chunk_capture_s": round(sum(per_chunk_s) / len(per_chunk_s), 4),
                "total_capture_s": round(sum(per_chunk_s), 3),
                "mmap_open_all_chunks_ms": round(mmap_open_s * 1000.0, 2),
                "mmap_materialize_all_chunks_ms": round(mmap_materialize_s * 1000.0, 2),
                "capture_peak_metal_gb": capture_mem["metal_peak_gb"],
                "load_peak_metal_gb": load_mem["metal_peak_gb"],
                "swap_used_mb": load_mem["swap_used_mb"],
            }
            results[label] = entry
            print(
                f"[{label:<24}] {args.total_tokens//1024}K disk={entry['disk_gb']:.3f} GiB "
                f"({entry['kb_per_token']:.2f} KB/tok, {entry['compression_vs_all_layers_bf16']:.2f}x) | "
                f"chunk_build={entry['mean_chunk_capture_s']:.2f}s (total={entry['total_capture_s']:.1f}s) | "
                f"mmap_open={entry['mmap_open_all_chunks_ms']:.1f}ms, mat={entry['mmap_materialize_all_chunks_ms']:.1f}ms | "
                f"peak={entry['capture_peak_metal_gb']:.2f}GB"
            )

    report = {
        "experiment": "E2_early_exit_compact_bank",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_id": args.model,
        "topology": topo.to_dict(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E2 report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
