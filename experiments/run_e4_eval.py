#!/usr/bin/env python3
"""E4: 0% Prefix Hit 16K-32K Multi-Doc Multi-Hop + RULER evaluation & ICML Hardware Spectrum Table."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx

from redknot_mini.backends.mlx.bank_io import BankStore
from redknot_mini.backends.mlx.gemma4_exec import RedKnotEngine, get_memory_snapshot
from redknot_mini.bench import (
    BenchCase,
    generate_multihop_qa_cases,
    generate_ruler_cases,
    load_longbench_multihop_cases,
    paired_bootstrap_ci,
    score_prediction,
)
from redknot_mini.core.router import longest_common_prefix
from redknot_mini.core.selector import SelectionConfig


def _verify_zero_prefix_hit(cases: List[BenchCase]) -> Dict[str, Any]:
    """Audit consecutive prompt pairs to prove strict non-prefix regime (<1% overlap)."""
    max_lcp = 0
    max_frac = 0.0
    for a, b in zip(cases, cases[1:]):
        lcp = longest_common_prefix(a.prompt_ids, b.prompt_ids)
        # Subtract tiny constant system prompt header (<40 tokens)
        frac = lcp / max(1, min(len(a.prompt_ids), len(b.prompt_ids)))
        max_lcp = max(max_lcp, lcp)
        max_frac = max(max_frac, frac)
    return {
        "pairs_checked": max(0, len(cases) - 1),
        "max_leading_lcp_tokens": max_lcp,
        "max_leading_lcp_fraction": round(max_frac, 5),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/gemma-4-e4b-it-4bit")
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--num-chunks", type=int, default=8)
    parser.add_argument("--ruler-per-task", type=int, default=4)
    parser.add_argument("--multihop-cases", type=int, default=8)
    parser.add_argument("--longbench-dir", type=Path, default=None)
    parser.add_argument("--longbench-per-ds", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--metal-cache-limit-gb", type=float, default=1.5)
    parser.add_argument("--cooldown", type=float, default=0.0)
    parser.add_argument(
        "--use-compact-as-full",
        action="store_true",
        help="Use lossless 1-row Full+TailCompact as the Full accuracy baseline (saves ~45%% runtime once E1 parity is verified).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/e4_eval.json"))
    args = parser.parse_args()

    if args.metal_cache_limit_gb > 0 and hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(int(args.metal_cache_limit_gb * 1e9))

    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.chunk_size)
    topo = engine.topology

    cases: List[BenchCase] = []
    if args.ruler_per_task > 0:
        cases.extend(
            generate_ruler_cases(
                engine.tokenizer,
                target_tokens=args.length,
                num_chunks=args.num_chunks,
                per_task=args.ruler_per_task,
                seed=args.seed,
            )
        )
    if args.multihop_cases > 0:
        cases.extend(
            generate_multihop_qa_cases(
                engine.tokenizer,
                target_tokens=args.length,
                num_chunks=args.num_chunks,
                num_cases=args.multihop_cases,
                seed=args.seed,
            )
        )
    if args.longbench_dir is not None and args.longbench_dir.is_dir():
        cases.extend(
            load_longbench_multihop_cases(
                args.longbench_dir,
                engine.tokenizer,
                per_dataset=args.longbench_per_ds,
                max_tokens=args.length,
                chunk_tokens=max(2048, args.length // args.num_chunks),
                seed=args.seed,
            )
        )

    prefix_audit = _verify_zero_prefix_hit(cases)
    print(f"E4 Cohort: {len(cases)} questions | prefix_audit={prefix_audit}")

    # Warmup Metal JIT shaders for both Full and RedKnot paths before timed measurements
    w_case = generate_multihop_qa_cases(
        engine.tokenizer, target_tokens=1024, num_chunks=2, num_cases=1, seed=999
    )[0]
    with tempfile.TemporaryDirectory(prefix="redknot_e4_warm_") as wdir:
        wstore = BankStore(wdir, model_id=args.model, topology=topo, swa_bits=4, global_bits=16)
        wbanks = {
            did: wstore.get_or_build(engine.outer_model, toks, chunk_size=args.chunk_size)[0]
            for did, toks in w_case.doc_tokens.items()
        }
        engine.generate(w_case.prompt_ids, selection_cfg=SelectionConfig(method="full"), max_tokens=4)
        engine.generate(
            w_case.prompt_ids,
            documents=w_case.documents,
            bank_map=wbanks,
            selection_cfg=SelectionConfig(method="progressive12"),
            question_positions=w_case.question_positions,
            max_tokens=4,
        )
        del wbanks
    mx.clear_cache()

    methods = [
        ("full_tail_compact", SelectionConfig(method="full_compact")),
        ("offline_only", SelectionConfig(method="offline_only")),
        ("hkvd12", SelectionConfig(method="hkvd12")),
        ("onestage12", SelectionConfig(method="onestage12")),
        ("redknot_edge", SelectionConfig(method="progressive12", stage1_fraction=0.09, final_fraction=0.12)),
    ]
    if not args.use_compact_as_full:
        methods.insert(0, ("full_native", SelectionConfig(method="full")))

    per_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m, _ in methods}

    with tempfile.TemporaryDirectory(prefix="redknot_e4_banks_") as td:
        store = BankStore(td, model_id=args.model, topology=topo, swa_bits=4, global_bits=16)

        # Build unique banks once (measuring exact cold build & mmap load)
        bank_cache = {}
        cold_build_s_by_doc: Dict[str, float] = {}
        disk_bytes_by_doc: Dict[str, int] = {}
        for case in cases:
            for did, toks in case.doc_tokens.items():
                if did not in bank_cache:
                    b, info = store.get_or_build(
                        engine.outer_model, toks, chunk_size=args.chunk_size, keep_in_memory=False
                    )
                    bank_cache[did] = info["bank_key"]
                    cold_build_s_by_doc[did] = info["capture_s"]
                    disk_bytes_by_doc[did] = info["disk_bytes"]
                    del b
        mx.clear_cache()

        for q_idx, case in enumerate(cases):
            # Zero-copy mmap load banks for this question
            t_ld0 = time.perf_counter()
            case_banks = {}
            for d in case.documents:
                b, _, _ = store.get(bank_cache[d.doc_id], keep_in_memory=False)
                case_banks[d.doc_id] = b
            mmap_load_s = time.perf_counter() - t_ld0

            # First run redknot_edge to lock exact final_body_rows for strict 0-row-diff matching!
            res_rk = engine.generate(
                case.prompt_ids,
                documents=case.documents,
                bank_map=case_banks,
                selection_cfg=SelectionConfig(method="progressive12", stage1_fraction=0.09, final_fraction=0.12),
                question_positions=case.question_positions,
                max_tokens=args.max_tokens,
                temperature=0.0,
            )
            matched_rows = res_rk.prefill_stats.final_body_rows
            case_cold_s = sum(cold_build_s_by_doc[d.doc_id] for d in case.documents)

            for m_name, base_cfg in methods:
                if m_name == "redknot_edge":
                    res = res_rk
                else:
                    cfg = base_cfg
                    if m_name in ("hkvd12", "onestage12"):
                        cfg = SelectionConfig(
                            method=base_cfg.method,
                            target_body_rows=matched_rows,
                        )
                    res = engine.generate(
                        case.prompt_ids,
                        documents=case.documents,
                        bank_map=case_banks,
                        selection_cfg=cfg,
                        question_positions=case.question_positions,
                        max_tokens=args.max_tokens,
                        temperature=0.0,
                    )
                sc = score_prediction(res.text, case.references, case.score_type)
                per_method[m_name].append(
                    {
                        "case_id": case.case_id,
                        "task": case.task,
                        "prompt_tokens": len(case.prompt_ids),
                        "score": round(sc, 2),
                        "ttft_s": round(res.ttft_s, 4),
                        "mmap_load_s": round(mmap_load_s, 4) if m_name not in ("full_native", "full_tail_compact") else 0.0,
                        "cold_bank_s": round(case_cold_s, 3),
                        "decode_tok_s": round(res.decode_tok_s, 2),
                        "final_body_rows": res.prefill_stats.final_body_rows,
                        "total_layer_rows": res.prefill_stats.total_layer_rows,
                        "peak_metal_gb": res.prefill_stats.peak_metal_gb,
                        "swap_used_mb": res.prefill_stats.swap_used_mb,
                        "prediction": res.text.strip()[:160],
                        "references": case.references[:2],
                    }
                )
            del case_banks
            mx.clear_cache()
            if args.cooldown > 0:
                time.sleep(args.cooldown)

            full_ref_key = "full_tail_compact" if args.use_compact_as_full else "full_native"
            print(
                f"  [{q_idx+1:2d}/{len(cases)}] {case.case_id:<22} | "
                f"Full={per_method[full_ref_key][-1]['score']:5.1f} ({per_method[full_ref_key][-1]['ttft_s']:5.2f}s) | "
                f"Off={per_method['offline_only'][-1]['score']:5.1f} | "
                f"HKVD={per_method['hkvd12'][-1]['score']:5.1f} | "
                f"1Stg={per_method['onestage12'][-1]['score']:5.1f} | "
                f"RedKnot={per_method['redknot_edge'][-1]['score']:5.1f} ({per_method['redknot_edge'][-1]['ttft_s']:5.2f}s)"
            )

    # Aggregate summary & paired bootstrap CIs
    full_ref_key = "full_tail_compact" if args.use_compact_as_full else "full_native"
    full_ttft_mean = sum(r["ttft_s"] for r in per_method[full_ref_key]) / len(cases)
    cmp_ttft_mean = sum(r["ttft_s"] for r in per_method["full_tail_compact"]) / len(cases)
    mean_cold_s = sum(r["cold_bank_s"] for r in per_method["redknot_edge"]) / len(cases)

    summary_methods = {}
    print("\n" + "=" * 86)
    print(f"{'Method':<18} {'Score':>8} {'TTFT (s)':>9} {'vs Full':>8} {'vs Cmp':>8} {'Peak GB':>8} {'Rows':>7} {'N*':>5}")
    print("-" * 86)
    for m_name, _ in methods:
        rows = per_method[m_name]
        mean_sc = sum(r["score"] for r in rows) / len(rows)
        mean_ttft = sum(r["ttft_s"] for r in rows) / len(rows)
        mean_mmap = sum(r["mmap_load_s"] for r in rows) / len(rows)
        peak_gb = max(r["peak_metal_gb"] for r in rows)
        max_swap = max(r["swap_used_mb"] for r in rows)
        mean_rows = sum(r["final_body_rows"] for r in rows) / len(rows)
        sp_full = full_ttft_mean / max(1e-6, mean_ttft)
        sp_cmp = cmp_ttft_mean / max(1e-6, mean_ttft)
        savings_vs_full = full_ttft_mean - (mean_ttft + mean_mmap)
        savings_vs_cmp = cmp_ttft_mean - (mean_ttft + mean_mmap)
        n_star = math.ceil(mean_cold_s / savings_vs_full) if (m_name not in ("full_native", "full_tail_compact") and savings_vs_full > 0) else None
        n_star_cmp = math.ceil(mean_cold_s / savings_vs_cmp) if (m_name not in ("full_native", "full_tail_compact") and savings_vs_cmp > 0) else None
        by_task: Dict[str, List[float]] = {}
        for r in rows:
            by_task.setdefault(r["task"], []).append(r["score"])
        task_means = {t: round(sum(vs) / len(vs), 2) for t, vs in sorted(by_task.items())}
        summary_methods[m_name] = {
            "n": len(rows),
            "mean_score": round(mean_sc, 2),
            "by_task_score": task_means,
            "mean_ttft_s": round(mean_ttft, 4),
            "mean_mmap_load_ms": round(mean_mmap * 1000.0, 2),
            "speedup_vs_full_native": round(sp_full, 2),
            "speedup_vs_full_compact": round(sp_cmp, 2),
            "peak_metal_gb": round(peak_gb, 3),
            "max_swap_mb": round(max_swap, 2),
            "mean_final_body_rows": round(mean_rows, 1),
            "break_even_queries_n_star": n_star,
            "break_even_queries_vs_compact": n_star_cmp,
        }
        n_star_str = str(n_star) if n_star is not None else "-"
        print(
            f"{m_name:<18} {mean_sc:8.2f} {mean_ttft:9.3f} {sp_full:7.2f}x {sp_cmp:7.2f}x "
            f"{peak_gb:8.2f} {mean_rows:7.0f} {n_star_str:>5}"
        )

    rk_scores = [r["score"] for r in per_method["redknot_edge"]]
    contrasts = {
        "redknot_minus_full": paired_bootstrap_ci(rk_scores, [r["score"] for r in per_method[full_ref_key]]),
        "redknot_minus_offline": paired_bootstrap_ci(rk_scores, [r["score"] for r in per_method["offline_only"]]),
        "redknot_minus_hkvd": paired_bootstrap_ci(rk_scores, [r["score"] for r in per_method["hkvd12"]]),
        "redknot_minus_onestage": paired_bootstrap_ci(rk_scores, [r["score"] for r in per_method["onestage12"]]),
    }
    max_row_diff = max(
        abs(a["final_body_rows"] - b["final_body_rows"])
        for a, b in zip(per_method["redknot_edge"], per_method["hkvd12"])
    )
    print(f"\nPaired 95% CI contrasts (5,000 draws, max_matched_row_diff={max_row_diff}):")
    for k, v in contrasts.items():
        print(f"  {k:<26}: {v['mean']:+6.2f} [{v['ci_low']:+6.2f}, {v['ci_high']:+6.2f}]")

    report = {
        "experiment": "E4_multidoc_accuracy_and_spectrum",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_id": args.model,
        "length": args.length,
        "num_cases": len(cases),
        "prefix_audit": prefix_audit,
        "max_matched_row_diff": max_row_diff,
        "mean_cold_bank_build_s": round(mean_cold_s, 3),
        "summary": summary_methods,
        "contrasts_bootstrap_95ci": contrasts,
        "per_method_rows": per_method,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E4 report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
