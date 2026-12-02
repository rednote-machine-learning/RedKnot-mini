#!/usr/bin/env python3
"""E3: Parity gates + MinimalCone / Online_Head / 4-arm ablation across 16K, 32K, 64K."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from redknot_mini.backends.mlx.bank_io import BankStore
from redknot_mini.backends.mlx.gemma4_exec import RedKnotEngine
from redknot_mini.bench import generate_multihop_qa_cases, score_prediction
from redknot_mini.core.selector import SelectionConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/gemma-4-e4b-it-4bit")
    parser.add_argument("--lengths", type=int, nargs="+", default=[16384, 32768, 65536])
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--metal-cache-limit-gb", type=float, default=1.5)
    parser.add_argument("--e1-json", type=Path, default=None, help="Optional E1 baseline JSON to reuse Full Native TTFT at >=32K")
    parser.add_argument("--skip-full-native-above", type=int, default=32768, help="Skip re-running slow Full Native above this token length when --e1-json supplies it")
    parser.add_argument("--cooldown", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/e3_ablation.json"))
    args = parser.parse_args()

    if args.metal_cache_limit_gb > 0 and hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(int(args.metal_cache_limit_gb * 1e9))

    e1_full_ttft: dict[int, float] = {}
    if args.e1_json is not None and args.e1_json.is_file():
        e1_data = json.loads(args.e1_json.read_text(encoding="utf-8"))
        for r in e1_data.get("results", []):
            e1_full_ttft[int(r["length"])] = float(r["full_native"]["ttft_s"])

    engine = RedKnotEngine.from_pretrained(args.model, chunk_size=args.chunk_size)
    topo = engine.topology

    # ---- Hard Parity Gate on 2K real prompt ----
    print("=== E3 Parity Gate (Real Gemma-4-E4B Weights) ===")
    p_case = generate_multihop_qa_cases(
        engine.tokenizer, target_tokens=2048, num_chunks=4, num_cases=1, seed=101
    )[0]
    with tempfile.TemporaryDirectory() as td:
        pstore = BankStore(td, model_id=args.model, topology=topo, swa_bits=16, global_bits=16)
        pbanks = {
            did: pstore.get_or_build(engine.outer_model, toks, chunk_size=args.chunk_size)[0]
            for did, toks in p_case.doc_tokens.items()
        }
        l_full, c_full, _ = engine.prefill_full_native(p_case.prompt_ids)
        l_cmp, c_cmp, _ = engine.prefill_full_tail_compact(p_case.prompt_ids)
        l_all, c_all, _ = engine.prefill_redknot(
            p_case.prompt_ids, p_case.documents, pbanks,
            selection_cfg=SelectionConfig(method="all"), minimal_cone=True
        )
        l_mc_on, _, st_mc_on = engine.prefill_redknot(
            p_case.prompt_ids, p_case.documents, pbanks,
            selection_cfg=SelectionConfig(method="progressive12"), minimal_cone=True
        )
        l_mc_off, _, st_mc_off = engine.prefill_redknot(
            p_case.prompt_ids, p_case.documents, pbanks,
            selection_cfg=SelectionConfig(method="progressive12"), minimal_cone=False
        )
        mx.eval(l_full, l_cmp, l_all, l_mc_on, l_mc_off)
        parity = {
            "full_vs_tail_compact_max_diff": round(float(mx.max(mx.abs(l_full - l_cmp)).item()), 6),
            "full_vs_redknot_all_max_diff": round(float(mx.max(mx.abs(l_full - l_all)).item()), 6),
            "minimal_cone_on_vs_off_max_diff": round(float(mx.max(mx.abs(l_mc_on - l_mc_off)).item()), 6),
            "minimal_cone_on_tail_rows": st_mc_on.tail_layer_rows,
            "minimal_cone_off_tail_rows": st_mc_off.tail_layer_rows,
        }
        print("Parity gate:", json.dumps(parity, indent=2))
        del l_full, l_cmp, l_all, l_mc_on, l_mc_off, c_full, c_cmp, c_all
        mx.clear_cache()

    # ---- Scaling & Component Ablation across 16K / 32K / 64K ----
    scaling = {}
    for length in args.lengths:
        n_chunks = max(4, length // 4096)
        case = generate_multihop_qa_cases(
            engine.tokenizer, target_tokens=length, num_chunks=n_chunks, num_cases=1, seed=42
        )[0]
        print(f"\n=== Length {length} ({len(case.prompt_ids)} exact tok, {n_chunks} chunks) ===")
        with tempfile.TemporaryDirectory() as td:
            store = BankStore(td, model_id=args.model, topology=topo, swa_bits=4, global_bits=16)
            bank_map = {}
            cold_build_s = 0.0
            total_disk = 0
            for did, toks in case.doc_tokens.items():
                b, info = store.get_or_build(engine.outer_model, toks, chunk_size=args.chunk_size)
                bank_map[did] = b
                cold_build_s += info["capture_s"]
                total_disk += info["disk_bytes"]

            arms = [
                ("full_native", SelectionConfig(method="full"), True),
                ("full_tail_compact", SelectionConfig(method="full_compact"), True),
                ("offline_only", SelectionConfig(method="offline_only"), True),
                ("head_only_64", SelectionConfig(method="head_only", head_width=64, tail_width=128), True),
                ("hkvd12", SelectionConfig(method="hkvd12"), True),
                ("onestage12", SelectionConfig(method="onestage12"), True),
                ("redknot_prog12_no_mc", SelectionConfig(method="progressive12"), False),
                ("redknot_prog12_h0", SelectionConfig(method="progressive12", head_width=0), True),
                ("redknot_prog12_4_8", SelectionConfig(method="progressive12", stage1_fraction=0.04, final_fraction=0.12), True),
                ("redknot_prog12_9_3", SelectionConfig(method="progressive12", stage1_fraction=0.09, final_fraction=0.12), True),
            ]
            # At 64K skip non-MinimalCone slow arm if desired? Actually keep all on 16K/32K,
            # and keep core 6 arms on 64K to finish fast and stay well within thermal steady state.
            if length >= 65536:
                arms = [a for a in arms if a[0] not in ("head_only_64", "redknot_prog12_h0", "redknot_prog12_no_mc")]
            if length > args.skip_full_native_above and length in e1_full_ttft:
                arms = [a for a in arms if a[0] != "full_native"]

            arm_results = {}
            full_ttft = e1_full_ttft.get(length)
            for name, cfg, mc in arms:
                res = engine.generate(
                    case.prompt_ids,
                    documents=case.documents,
                    bank_map=bank_map,
                    selection_cfg=cfg,
                    question_positions=case.question_positions,
                    max_tokens=32,
                    temperature=0.0,
                    minimal_cone=mc,
                )
                if name == "full_native":
                    full_ttft = res.ttft_s
                sp = (full_ttft / res.ttft_s) if (full_ttft and res.ttft_s > 0) else 1.0
                sc = score_prediction(res.text, case.references, case.score_type)
                entry = {
                    "ttft_s": round(res.ttft_s, 4),
                    "speedup_vs_full": round(sp, 3),
                    "front_s": round(res.prefill_stats.front_s, 4),
                    "middle_s": round(res.prefill_stats.middle_s, 4),
                    "backfill_s": round(res.prefill_stats.backfill_s, 4),
                    "bank_rebuild_s": round(res.prefill_stats.bank_rebuild_s, 4),
                    "tail_s": round(res.prefill_stats.tail_s, 4),
                    "decode_tok_s": round(res.decode_tok_s, 2),
                    "final_body_rows": res.prefill_stats.final_body_rows,
                    "total_layer_rows": res.prefill_stats.total_layer_rows,
                    "peak_metal_gb": res.prefill_stats.peak_metal_gb,
                    "swap_used_mb": res.prefill_stats.swap_used_mb,
                    "score": round(sc, 2),
                    "prediction": res.text.strip()[:120],
                }
                arm_results[name] = entry
                print(
                    f"  {name:<22} | TTFT={entry['ttft_s']:6.2f}s ({sp:4.2f}x) | "
                    f"front={entry['front_s']:5.2f}s mid={entry['middle_s']:5.2f}s (rb={entry['bank_rebuild_s']:4.2f}s) bf={entry['backfill_s']:4.2f}s tail={entry['tail_s']:4.2f}s | "
                    f"rows={entry['final_body_rows']:5d} | peak={entry['peak_metal_gb']:4.2f}GB | sc={sc:5.1f}"
                )
                mx.clear_cache()
                if args.cooldown > 0:
                    time.sleep(args.cooldown)

            scaling[str(length)] = {
                "prompt_tokens": len(case.prompt_ids),
                "cold_bank_build_s": round(cold_build_s, 3),
                "bank_disk_mb": round(total_disk / (1024**2), 2),
                "arms": arm_results,
            }

    report = {
        "experiment": "E3_parity_and_ablation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_id": args.model,
        "topology": topo.to_dict(),
        "parity_gate": parity,
        "scaling": scaling,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E3 report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
