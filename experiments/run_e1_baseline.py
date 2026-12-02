#!/usr/bin/env python3
"""E1: Environment topology dump & Native Full vs Bit-Exact TailCompact baseline (8K-64K)."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

from redknot_mini.backends.mlx.gemma4_exec import (
    RedKnotEngine,
    get_memory_snapshot,
    query_macos_swap_used_mb,
)
from redknot_mini.core.selector import SelectionConfig


def _machine_info() -> dict:
    dev = mx.device_info()
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        cpu = platform.processor()
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except Exception:
        mem_bytes = int(dev.get("memory_size", 0))
    return {
        "device_name": dev.get("device_name", cpu),
        "architecture": dev.get("architecture", ""),
        "unified_memory_gb": round(mem_bytes / (1024**3), 2),
        "max_recommended_working_set_gb": round(dev.get("max_recommended_working_set_size", 0) / (1024**3), 2),
        "macos_version": platform.mac_ver()[0],
        "mlx_version": mx.__version__,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/gemma-4-e4b-it-4bit")
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 16384, 32768, 65536])
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--metal-limit-gb", type=float, default=11.0)
    parser.add_argument("--metal-cache-limit-gb", type=float, default=1.5)
    parser.add_argument("--cooldown", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/e1_baseline.json"))
    args = parser.parse_args()

    if args.metal_cache_limit_gb > 0 and hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(int(args.metal_cache_limit_gb * 1e9))

    t_load = time.perf_counter()
    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.chunk_size)
    load_s = time.perf_counter() - t_load
    loaded_mem = get_memory_snapshot()

    print("=" * 72)
    print(engine.topology.summary())
    print(f"Model loaded in {load_s:.2f}s | Metal active={loaded_mem['metal_active_gb']:.2f} GB | Swap={loaded_mem['swap_used_mb']:.1f} MB")
    print("=" * 72)

    # Warmup 512 tokens so Metal JIT shaders compile before timed runs
    warm_ids = [2, 105] + [500 + (i % 2000) for i in range(510)]
    w_logits, w_cache, _ = engine.prefill_full_native(warm_ids)
    engine.decode(w_logits, w_cache, max_tokens=4, anti_rumination=False)
    del w_logits, w_cache
    mx.clear_cache()

    rows = []
    for length in args.lengths:
        swap_before = query_macos_swap_used_mb()
        prompt_ids = [2, 105] + [600 + ((i * 37) % 16000) for i in range(length - 2)]

        # 1. Stock Full Native
        l_full, c_full, st_full = engine.prefill_full_native(prompt_ids)
        out_full, dec_s_full, _, _ = engine.decode(
            l_full, c_full, max_tokens=args.decode_tokens, anti_rumination=False
        )
        tok_s_full = max(0, len(out_full) - 1) / max(1e-6, dec_s_full)
        l_full_copy = mx.array(l_full)
        mx.eval(l_full_copy)
        del c_full, l_full
        mx.clear_cache()

        # 2. Bit-Exact Full + TailCompact (1-row MinimalCone on KV-shared layers)
        l_cmp, c_cmp, st_cmp = engine.prefill_full_tail_compact(prompt_ids)
        max_logit_diff = float(mx.max(mx.abs(l_full_copy - l_cmp)).item())
        out_cmp, dec_s_cmp, _, _ = engine.decode(
            l_cmp, c_cmp, max_tokens=args.decode_tokens, anti_rumination=False
        )
        tok_s_cmp = max(0, len(out_cmp) - 1) / max(1e-6, dec_s_cmp)
        del c_cmp, l_cmp, l_full_copy
        mx.clear_cache()

        swap_after = query_macos_swap_used_mb()
        swap_delta = max(0.0, swap_after - swap_before)
        exact_tokens = out_full == out_cmp
        exact_speedup = st_full.prefill_s / max(1e-6, st_cmp.prefill_s)

        row = {
            "length": length,
            "full_native": {
                "ttft_s": round(st_full.prefill_s, 4),
                "decode_tok_s": round(tok_s_full, 2),
                "peak_metal_gb": st_full.peak_metal_gb,
                "active_metal_gb": st_full.active_metal_gb,
                "total_layer_rows": st_full.total_layer_rows,
            },
            "full_tail_compact": {
                "ttft_s": round(st_cmp.prefill_s, 4),
                "decode_tok_s": round(tok_s_cmp, 2),
                "peak_metal_gb": st_cmp.peak_metal_gb,
                "active_metal_gb": st_cmp.active_metal_gb,
                "total_layer_rows": st_cmp.total_layer_rows,
                "speedup_vs_full_native": round(exact_speedup, 3),
            },
            "parity": {
                "max_logit_abs_diff": round(max_logit_diff, 6),
                "greedy_tokens_identical": exact_tokens,
                "decode_tokens_checked": len(out_full),
            },
            "swap_delta_mb": round(swap_delta, 2),
            "within_11gb_redline": max(st_full.peak_metal_gb, st_cmp.peak_metal_gb) <= args.metal_limit_gb,
        }
        rows.append(row)
        print(
            f"[L={length:6d}] Full={st_full.prefill_s:6.2f}s ({tok_s_full:5.1f} tok/s, peak={st_full.peak_metal_gb:4.2f}GB) | "
            f"TailCompact={st_cmp.prefill_s:6.2f}s ({exact_speedup:.2f}x, peak={st_cmp.peak_metal_gb:4.2f}GB) | "
            f"logit_diff={max_logit_diff:.5f}, tokens_eq={exact_tokens}, swap_delta={swap_delta:.1f}MB"
        )

    report = {
        "experiment": "E1_native_baseline",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "machine": _machine_info(),
        "model_id": args.model,
        "load_s": round(load_s, 3),
        "loaded_memory": loaded_mem,
        "topology": engine.topology.to_dict(),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E1 report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
