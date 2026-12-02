# RedKnot-mini Benchmarks & Hardware-Spectrum Evaluation

This document records verified real-silicon measurements for `RedKnot-mini` alongside our datacenter hardware-spectrum reference numbers (8×H200 SM90 and 8×B300 SM10.3) and provides exact commands to reproduce the full E1–E4 suite.

---

## 1. Audited E1 Real-Silicon Results (`Gemma-4-E4B-it-4bit`, Apple M3 Pro)

- **Receipt**: [`experiments/results/e1_baseline.json`](../experiments/results/e1_baseline.json)
- **Hardware**: Apple M3 Pro (`applegpu_g15s`), `18.0 GiB` unified memory (`13.32 GiB` max recommended working set), macOS `26.4.1`, MLX `0.32.5`
- **Model**: `mlx-community/gemma-4-e4b-it-4bit` (`4.202 GB` active Metal memory after load in `3.90 s`)
- **Auto-Discovered Topology**: `42` layers (`L24..L41` = `18` shared-KV tail layers reading `L22/L23`, `42.9%` of MLP FLOPs), KV Globals `[5, 11, 17, 23]`, `SWA-512 (D=256)`, `Global (D=512, ProportionalRoPE 25%)`, `PLE=256`, Compact Bank = `20.44 KB/tok` (`4.80×` vs `98.00 KB/tok` 42L BF16).

| Length | `Full Native` TTFT | `Full + TailCompact` (1-Row, 0-Approx) | Exact Speedup | Decode (`Full → Compact`) | Peak Metal (`Full → Compact`) | Layer-Rows (`Full → Compact`) | Greedy Parity (`32 tok`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`8,192`** | `25.96 s` | **`12.71 s`** | **`2.04×`** | `18.38 → 21.81 tok/s` | `5.71 → 5.21 GB` | `344,064 → 196,626` | **`32/32` exact** |
| **`16,384`** | `53.78 s` | **`27.29 s`** | **`1.97×`** | `18.00 → 20.31 tok/s` | `5.88 → 5.34 GB` | `688,128 → 393,234` | **`32/32` exact** |
| **`32,768`**\* | `288.18 s`\* *(host swap spike)* | **`72.93 s`** | *(pending clean re-run)* | `1.23* → 2.36* tok/s` | `6.22 → 5.66 GB` | `1,376,256 → 786,450` | **`32/32` exact** |
| **`65,536`** | `487.23 s` | **`181.20 s`** | **`2.69×`** | `10.82 → 11.49 tok/s` | `6.89 → 6.39 GB` | `2,752,512 → 1,572,882` | **`32/32` exact** (`0.0 MB` swap Δ) |

*\*Audit Transparency Note*: During the `32,768` run on a shared developer workstation, macOS paged unrelated background desktop applications (`+6.4 GB` system swap delta), inflating `Full Native` to `288.18 s`. We therefore exclude `32K` from headline speedup claims and added `--metal-cache-limit-gb 1.5` across all E1–E4 scripts for clean idle off-hours reproduction. Even at **`65,536` tokens**, peak Wired Metal memory stayed strictly at **`6.39–6.89 GB`** (more than `4.1 GB` below the `11.0 GB` budget for 16 GB Mac Mini) with `0.0 MB` swap delta.

---

## 2. Full Hardware-Spectrum Comparison (Consumer Edge → Datacenter)

RedKnot's unified non-prefix KV reuse principle spans three orders of magnitude in hardware cost and memory bandwidth:

| Tier & Hardware | Target Model & Topology | Context | Bank Storage (`KB/tok`) | Storage Transport | Full Prefill TTFT | RedKnot TTFT (Speedup) | Peak Memory | Break-Even $N^*$ | Status |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **Consumer Edge** — Apple M3 Pro (`18 GB` UMA, `≤11 GB` Mac Mini budget) | `Gemma-4-E4B-it-4bit` (`42L`, `18` shared, `4` KV globals) | `64K` | `20.44` (`1.28 GiB`) | Unified-Memory `mmap` | `487.23 s` (`Full`) / `181.20 s` (`TailCompact`) | *Run `run_all_edge.sh` (E2–E4 pending off-hours)* | **`6.39–6.89 GB`** | *E2–E4* | E1 verified; E2–E4 scripts ready |
| **Consumer Workstation** — 1×RTX 4090 (`24 GB` VRAM + `64 GB` DDR5) | `Gemma-4-E4B (FP8)` / `Gemma-4-26B-A4B (W4A16)` | `64K–128K` | `18–20.4` (`~1.3 GiB`) | Pinned DDR5 → Async PCIe 4.0 H2D (`~53 ms` hidden) | *See Roadmap* | *Target `3–5×` vs Full* | `≤20 GB` VRAM | *Target `3–6`* | Roadmap ([CUDA_4090_ROADMAP.md](CUDA_4090_ROADMAP.md)) |
| **Datacenter Hopper** — 8×NVIDIA H200 (`SM90`, `141 GiB/GPU`) | `DeepSeek-V4.1-Flash` (`40L`, `20` shared, `4` KV globals) | `128K–512K` | `9.80` (`973.6 MB` @ 99K) | Pinned Host RAM + `tmpfs` (`1.2%` I/O) | `69.67–379.77 s` | **`24.32–133.26 s` (`2.85×–2.99×`)** | `94.1–122.8 GiB` | **`2–6`** | Verified (RedKnot-V4.1) |
| **Datacenter Blackwell** — 8×NVIDIA B300 (`SM10.3`, `268.6 GiB/GPU`) | `DeepSeek-V4.1-Flash` (`40L`, `20` shared, `4` KV globals) | `64K–440K` (res) / `512K` (pool) | `9.80` | Resident HBM / `PinnedHostPool` (`3.85×` H2D) | `1.09–8.78 s` | **`0.46–4.69 s` (`2.38×–2.86×` res / `1.87×` @ 512K)** | `184.7–266.2 GiB` | **`5–6`** (`≥256K`) | Verified (RedKnot-V4.1) |

---

## 3. Reproducing E1–E4 Cleanly (Off-Hours / Idle Machine)

To avoid desktop memory pressure on a 16–18 GB daily-driver Mac, run the suite while the machine is idle with `--metal-cache-limit-gb 1.5`:

```bash
# Full E1 -> E4 off-hours sweep
bash experiments/run_all_edge.sh

# Or run individual stages:
python experiments/run_e1_baseline.py --lengths 8192 16384 32768 65536 --metal-cache-limit-gb 1.5
python experiments/run_e2_bank.py --total-tokens 65536 --formats all --metal-cache-limit-gb 1.5
python experiments/run_e3_ablation.py --lengths 16384 32768 65536 --e1-json experiments/results/e1_baseline.json --metal-cache-limit-gb 1.5
python experiments/run_e4_eval.py --length 16384 --ruler-per-task 4 --multihop-cases 8 --use-compact-as-full --metal-cache-limit-gb 1.5
```
