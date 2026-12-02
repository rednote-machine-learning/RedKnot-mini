"""Command-line interface for RedKnot-mini (info, index, ask, bench, serve)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .bench import (
    generate_multihop_qa_cases,
    generate_ruler_cases,
    load_longbench_multihop_cases,
    score_prediction,
)
from .backends.mlx.gemma4_exec import RedKnotEngine, get_memory_snapshot
from .core.selector import SelectionConfig
from .server import run_server
from .store import LocalKnowledgeStore, format_prompt_with_documents


DEFAULT_MODEL = "mlx-community/gemma-4-e4b-it-4bit"


def _cmd_info(args: argparse.Namespace) -> int:
    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.chunk_size)
    info = {
        "model_id": args.model,
        "topology": engine.topology.to_dict(),
        "memory": get_memory_snapshot(),
        "thought_start_ids": list(engine.thought_start_ids),
        "thought_end_ids": list(engine.thought_end_ids),
        "eos_ids": sorted(engine.eos_ids),
    }
    print(engine.topology.summary())
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.chunk_size)
    store = LocalKnowledgeStore(
        engine,
        bank_dir=args.bank_dir,
        swa_bits=args.swa_bits,
        global_bits=args.global_bits,
        chunk_tokens=args.doc_chunk_tokens,
        left_overlap=args.left_overlap,
    )
    res = store.index_paths(args.paths)
    print(
        f"Indexed {res['files_indexed']} file(s) -> {res['total_chunks']} chunk(s), "
        f"{res['total_tokens']:,} tokens ({res['rebuilt_chunks']} rebuilt, "
        f"{res['cached_chunks']} cached) | "
        f"Bank={res['disk_bytes'] / 1e6:.2f} MB ({res['kb_per_token']:.2f} KB/tok) | "
        f"Wall={res['wall_s']:.2f}s"
    )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.chunk_size)
    store = LocalKnowledgeStore(
        engine,
        bank_dir=args.bank_dir,
        swa_bits=args.swa_bits,
        global_bits=args.global_bits,
        chunk_tokens=args.doc_chunk_tokens,
        left_overlap=args.left_overlap,
    )
    if args.paths:
        idx_res = store.index_paths(args.paths)
        print(
            f"[Index] {idx_res['total_chunks']} chunks ({idx_res['total_tokens']:,} tok), "
            f"{idx_res['cached_chunks']} cached / {idx_res['rebuilt_chunks']} rebuilt "
            f"({idx_res['disk_bytes'] / 1e6:.1f} MB)",
            file=sys.stderr,
        )

    chunks = list(store.chunks.values())
    if not chunks:
        print("No indexed documents found. Pass files/directories or run `redknot index` first.", file=sys.stderr)
        return 1

    bank_map, load_s = store.load_banks_for_chunks(chunks)
    doc_entries = [(c.chunk_id, c.token_ids) for c in chunks]
    prompt_ids, spans, q_pos = format_prompt_with_documents(
        engine.tokenizer,
        doc_entries,
        args.question,
        enable_thinking=args.thinking,
    )
    sel_cfg = SelectionConfig(method=args.method)

    res = engine.generate(
        prompt_ids,
        documents=spans,
        bank_map=bank_map,
        selection_cfg=sel_cfg,
        question_positions=q_pos,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        anti_rumination=not args.no_anti_rumination,
    )
    print(f"\n=== RedKnot-mini ({args.method}) ===")
    print(res.text.strip())
    print(
        f"\n[Stats] prompt={len(prompt_ids):,} tok | bank_mmap={load_s * 1000:.1f} ms | "
        f"TTFT={res.ttft_s:.2f}s | decode={res.decode_tok_s:.1f} tok/s | "
        f"body_rows={res.prefill_stats.final_body_rows:,}/{res.prefill_stats.body_tokens:,} | "
        f"peak_metal={res.prefill_stats.peak_metal_gb:.2f} GB | swap={res.prefill_stats.swap_used_mb:.1f} MB",
        file=sys.stderr,
    )

    if args.compare_full:
        full_res = engine.generate(
            prompt_ids,
            selection_cfg=SelectionConfig(method="full"),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            anti_rumination=not args.no_anti_rumination,
        )
        speedup = full_res.ttft_s / max(1e-6, res.ttft_s)
        print("\n=== Stock Full Native ===")
        print(full_res.text.strip())
        print(
            f"\n[Compare] Full Native TTFT={full_res.ttft_s:.2f}s vs RedKnot TTFT={res.ttft_s:.2f}s "
            f"-> {speedup:.2f}x TTFT speedup!",
            file=sys.stderr,
        )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.chunk_size)
    store = LocalKnowledgeStore(
        engine,
        bank_dir=args.bank_dir,
        swa_bits=args.swa_bits,
        global_bits=args.global_bits,
    )
    cases = []
    if "ruler" in args.tasks:
        cases.extend(
            generate_ruler_cases(
                engine.tokenizer,
                target_tokens=args.length,
                num_chunks=args.num_chunks,
                per_task=args.per_task,
                seed=args.seed,
            )
        )
    if "multihop" in args.tasks:
        cases.extend(
            generate_multihop_qa_cases(
                engine.tokenizer,
                target_tokens=args.length,
                num_chunks=args.num_chunks,
                num_cases=args.per_task,
                seed=args.seed,
            )
        )
    if args.longbench_dir:
        cases.extend(
            load_longbench_multihop_cases(
                args.longbench_dir,
                engine.tokenizer,
                per_dataset=args.per_task,
                max_tokens=args.length,
                seed=args.seed,
            )
        )

    methods = args.methods
    results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    # Build/load compact banks for all unique document chunks first
    t_cold = 0.0
    bank_cache: Dict[str, Any] = {}
    for case in cases:
        for doc_id, toks in case.doc_tokens.items():
            if doc_id not in bank_cache:
                bank, info = store.bank_store.get_or_build(
                    engine.outer_model, toks, chunk_size=engine.chunk_size
                )
                bank_cache[doc_id] = bank
                t_cold += float(info["capture_s"])

    for case in cases:
        case_banks = {d.doc_id: bank_cache[d.doc_id] for d in case.documents}
        for m in methods:
            res = engine.generate(
                case.prompt_ids,
                documents=case.documents,
                bank_map=case_banks,
                selection_cfg=SelectionConfig(method=m),
                question_positions=case.question_positions,
                max_tokens=args.max_tokens,
                temperature=0.0,
            )
            sc = score_prediction(res.text, case.references, case.score_type)
            results[m].append(
                {
                    "case_id": case.case_id,
                    "task": case.task,
                    "prompt_tokens": len(case.prompt_ids),
                    "score": round(sc, 2),
                    "ttft_s": round(res.ttft_s, 4),
                    "decode_tok_s": round(res.decode_tok_s, 2),
                    "final_body_rows": res.prefill_stats.final_body_rows,
                    "total_layer_rows": res.prefill_stats.total_layer_rows,
                    "peak_metal_gb": res.prefill_stats.peak_metal_gb,
                    "swap_used_mb": res.prefill_stats.swap_used_mb,
                    "prediction": res.text.strip()[:200],
                }
            )

    summary: Dict[str, Any] = {"model": args.model, "length": args.length, "cold_bank_s": round(t_cold, 2), "methods": {}}
    full_ttft = None
    if "full" in results and results["full"]:
        full_ttft = sum(r["ttft_s"] for r in results["full"]) / len(results["full"])

    print(f"\n{'Method':<16} {'Score':>8} {'TTFT (s)':>10} {'Speedup':>9} {'Peak GB':>9} {'Swap MB':>9}")
    print("-" * 66)
    for m in methods:
        rows = results[m]
        if not rows:
            continue
        mean_sc = sum(r["score"] for r in rows) / len(rows)
        mean_ttft = sum(r["ttft_s"] for r in rows) / len(rows)
        peak_gb = max(r["peak_metal_gb"] for r in rows)
        swap_mb = max(r["swap_used_mb"] for r in rows)
        sp = (full_ttft / mean_ttft) if (full_ttft and mean_ttft > 0) else 1.0
        summary["methods"][m] = {
            "n": len(rows),
            "mean_score": round(mean_sc, 2),
            "mean_ttft_s": round(mean_ttft, 4),
            "ttft_speedup": round(sp, 2),
            "peak_metal_gb": round(peak_gb, 3),
            "max_swap_mb": round(swap_mb, 2),
            "rows": rows,
        }
        print(f"{m:<16} {mean_sc:8.2f} {mean_ttft:10.3f} {sp:8.2f}x {peak_gb:9.2f} {swap_mb:9.1f}")

    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved benchmark report to {args.output}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.chunk_size)
    print(engine.topology.summary())
    srv = run_server(
        engine,
        bank_dir=args.bank_dir,
        host=args.host,
        port=args.port,
        swa_bits=args.swa_bits,
        global_bits=args.global_bits,
    )
    print(f"RedKnot-mini OpenAI-compatible server listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="redknot",
        description="RedKnot-mini: Consumer Apple Silicon (MLX) non-prefix KV reuse for Gemma 4.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace MLX model ID or local path")
        sp.add_argument("--chunk-size", type=int, default=1024, help="Prefill chunk size (bounds Metal RAM)")
        sp.add_argument("--bank-dir", default=".redknot_banks", help="Directory for compact .safetensors KV banks")
        sp.add_argument("--swa-bits", type=int, default=4, choices=(4, 8, 16), help="SWA offline bank precision")
        sp.add_argument("--global-bits", type=int, default=16, choices=(8, 16), help="Global Pre-pRoPE precision")

    p_info = sub.add_parser("info", help="Inspect Gemma-4 topology and memory budget")
    add_common(p_info)
    p_info.add_argument("--json", action="store_true")
    p_info.set_defaults(func=_cmd_info)

    p_idx = sub.add_parser("index", help="Incrementally build compact KV banks for local files/folders")
    add_common(p_idx)
    p_idx.add_argument("paths", nargs="+", help="Files or directories to index")
    p_idx.add_argument("--doc-chunk-tokens", type=int, default=4096)
    p_idx.add_argument("--left-overlap", type=int, default=0)
    p_idx.set_defaults(func=_cmd_index)

    p_ask = sub.add_parser("ask", help="Query indexed local documents with non-prefix KV reuse")
    add_common(p_ask)
    p_ask.add_argument("paths", nargs="*", help="Optional files/directories to index before asking")
    p_ask.add_argument("-q", "--question", required=True)
    p_ask.add_argument("--method", default="progressive12")
    p_ask.add_argument("--max-tokens", type=int, default=256)
    p_ask.add_argument("--temperature", type=float, default=0.0)
    p_ask.add_argument("--doc-chunk-tokens", type=int, default=4096)
    p_ask.add_argument("--left-overlap", type=int, default=0)
    p_ask.add_argument("--thinking", action="store_true")
    p_ask.add_argument("--no-anti-rumination", action="store_true")
    p_ask.add_argument("--compare-full", action="store_true", help="Also run Stock Full Native side-by-side")
    p_ask.set_defaults(func=_cmd_ask)

    p_bench = sub.add_parser("bench", help="Run reproducible non-prefix benchmarks")
    add_common(p_bench)
    p_bench.add_argument("--length", type=int, default=16384)
    p_bench.add_argument("--num-chunks", type=int, default=8)
    p_bench.add_argument("--per-task", type=int, default=4)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--max-tokens", type=int, default=64)
    p_bench.add_argument("--tasks", nargs="+", default=["ruler", "multihop"], choices=("ruler", "multihop"))
    p_bench.add_argument("--longbench-dir", default=None, help="Optional path to LongBench v1 frozen zips")
    p_bench.add_argument(
        "--methods",
        nargs="+",
        default=["full", "full_compact", "offline_only", "hkvd12", "onestage12", "progressive12"],
    )
    p_bench.add_argument("--output", default=None, help="Optional JSON output path")
    p_bench.set_defaults(func=_cmd_bench)

    p_srv = sub.add_parser("serve", help="Start local OpenAI-compatible HTTP server")
    add_common(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.set_defaults(func=_cmd_serve)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
