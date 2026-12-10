# RedKnot-mini

**Consumer-hardware one-click KV bank indexing and zero-config adaptive non-prefix inference for hybrid-attention LLMs — supporting Gemma 4 (`E2B / E4B / 26B-A4B / 31B`) and Qwen 3.8 (`Qwen3.8-27B` Gated DeltaNet + Full Attention), with a unified `llama.cpp` consumer backend roadmap for Apple Silicon + RTX 4090.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Platform: Apple Silicon MLX](https://img.shields.io/badge/Platform-Apple%20Silicon%20MLX-black.svg)](#quick-start)

> Created and maintained by **[@HuayiJin](https://github.com/HuayiJin)** as the consumer-hardware companion to [RedKnot](https://github.com/rednote-machine-learning/RedKnot).

`RedKnot-mini` hides all systems complexity behind two steps built on **strict Hot/Cold separation** (never synchronous full-workspace sync!):
1. **Millisecond Cold indexing + Lazy Warm promotion** (`redknot index` / `RedKnotRuntime.index`): scans files into lightweight Cold metadata in `< 0.5 s` (`0` GPU); edited/new files run immediately as **Hot online** (`0 ms` build wait); stable hot chunks promote asynchronously into `.rkbank` under strict Disk + RAM LRU caps.
2. **Zero-config four-axis adaptive inference** (`redknot ask` / `redknot serve` / `RedKnotRuntime.ask`): `AdaptivePlanner` automatically routes Prefix Cache vs. Hybrid Hot/Warm RedKnot vs. Lossless `Full + TailCompact`, adapts sparse budget (`12% → 20% → 30% → lossless`) from anchor attention concentration/entropy, supports cooperative `cancel_event`, and guards local memory.

---

## Why RedKnot-mini?

Prefix caching (RadixAttention, vLLM/LMCache, `mlx-lm` prompt cache) only helps when consecutive prompts share an identical leading token prefix. In personal RAG, local coding assistants, and multi-document Q&A, retrieved files change order or subset on every turn — collapsing prefix cache reuse to **`1.00×`**.

`RedKnot-mini` exploits the exact structural invariants of modern **hybrid SWA + Global + KV-Shared** models (**Gemma 4: `E2B / E4B / 26B-A4B / 31B`**):

1. **Bit-Exact 1-Row `MinimalCone` Tail Compaction (`Full + TailCompact`)**
   - On `Gemma-4-E4B` (`42` layers, `L24..L41` share `L22/L23` KV) and `Gemma-4-E2B` (`35` layers, `L15..L34` share `L13/L14` KV, `72.7%` of MLP FLOPs), tail layers produce **zero new KV caches**.
   - Executing all 18/20 shared tail layers strictly on the single final token (`pos = n - 1`) is **100% lossless** (`32/32` identical greedy decode tokens vs. stock `mlx-lm`), cutting cold prompt prefill **`1.97×–2.69×` for free** even at `0%` bank hit!
2. **Offline Early-Exit Compact KV Bank + Unified-Memory Zero-Copy `mmap`**
   - Pre-encodes each document chunk **once** stopping at the last KV-producing layer (`L23` on E4B, skipping `18/42` layers offline), and drops front layers (`L0..L5`) that run densely online.
   - Stores **`Pre-pRoPE Global (BF16 or INT8)` + `MLX group-64 INT4 SWA-512`** in atomic `.safetensors` files: **`20.44 KB/token`** on E4B (**`4.80×` smaller** than 42L BF16; **`~1.28 GiB` for 64K tokens**), mapped directly into Apple Silicon unified memory via `mx.load()`.
3. **Pure-Question Decoupled Two-Stage Progressive Refinement (`L5 → L17`)**
   - Runs `L0..L5` densely in bounded `1024`-token chunks (keeping Per-Layer Embedding memory bounded).
   - Scores document bodies strictly from **pure question tokens** (never contaminated by chunk boundaries) using an exact 2-pass FP32 streaming scorer.
   - Refreshes `Online_Head` / `Online_Tail` boundaries (with an automatic short-chunk guard) to suppress offline chunk-head pseudo-attention sinks, runs `9%` body rows through `L6..L17`, promotes `+3%` Hop-2 bridge evidence at mid-global relay `L17` with exact causal backfill, and executes sparse middle layers via **span-clustered native SDPA** or a **custom Apple Silicon Metal SIMD kernel** (`mx.fast.metal_kernel`).
4. **Honest Prefix-First Routing & Anti-Rumination Guard**
   - `PrefixFirstRouter` automatically delegates exact prefix continuations (`≥50%` overlap) to native prefix caching, non-prefix multi-document requests (`≥50%` bank coverage) to `RedKnot-Anchor`, and cold prompts to lossless `Full + TailCompact`.
   - `OnlineRuminationGuard` detects Thinking-mode repetition loops online with zero fine-tuning and cleanly closes `<|thought|>`.

---

## Verified v0.2 Real-Silicon Results (Apple M3 Pro, 18 GB Unified Memory)

> **v0.2 Verification Status**: All **29/29 unit, Metal parity, Qwen3.8 DeltaNet affine, hot/cold separation, and AST boundary tests** pass (`pytest -v`, `2.41 s`), and **E1 (`8K / 16K / 64K`)** real-weight baselines on `mlx-community/gemma-4-e4b-it-4bit` (`4.20 GB` Metal resident) are verified in [experiments/results/e1_baseline.json](experiments/results/e1_baseline.json). Full off-hours `E2 / E3 / E4` sweeps can be reproduced with one command (`bash experiments/run_all_edge.sh`); see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for details and the ICML hardware-spectrum table.

| Context Length | Stock `mlx-lm` Full Native TTFT | Lossless 1-Row `Full + TailCompact` TTFT | Speedup (0-Approx!) | Decode (`Full → Compact`) | Peak Metal (`Full → Compact`) | Greedy Parity (32 tok) |
|---:|---:|---:|---:|---:|---:|---:|
| **`8K`** (`8,192`) | `25.96 s` | **`12.71 s`** | **`2.04×`** | `18.4 → 21.8 tok/s` | `5.71 → 5.21 GB` | **`32/32` exact** |
| **`16K`** (`16,384`) | `53.78 s` | **`27.29 s`** | **`1.97×`** | `18.0 → 20.3 tok/s` | `5.88 → 5.34 GB` | **`32/32` exact** |
| **`64K`** (`65,536`) | `487.23 s` (`8.1 min`) | **`181.20 s`** | **`2.69×`** | `10.8 → 11.5 tok/s` | `6.89 → 6.39 GB` | **`32/32` exact** |

*Every length stays strictly under **`6.89 GB`** peak Metal memory (over `4.1 GB` below the `11.0 GB` budget for 16 GB Mac Mini). Note: an initial `32K` point experienced unrelated host desktop OS swap pressure during `Full Native` (`288 s` vs `72.93 s` `TailCompact`) and is intentionally withheld from headline speedup claims pending a clean idle re-run.*

---

## Supported Model Families (Auto-Discovered)

`RedKnot-mini` auto-discovers model topology directly from loaded weights — supporting **both** SWA+Global+KV-Shared models (**Gemma 4**) and 3:1 Gated-DeltaNet + Full-Attention models (**Qwen 3.8 / 3.5**):

| Model Family & Checkpoint | Target Consumer Hardware | Attention Topology | Offline Bank Format | Non-Prefix Strategy |
|---|---|---|---|---|
| **`Gemma-4-E2B-it-4bit`** | 16 GB Mac Mini / Air | `35L` (`20` KV-shared tail, `72.7%` MLP) | Early-Exit `L14`, `Pre-pRoPE + INT4 SWA` (`~9.1 KB/tok`) | `MinimalCone` + `L4 → L9` (`block64`/`token`) |
| **`Gemma-4-E4B-it-4bit`** | **16–18 GB Mac Mini / Pro** | **`42L` (`18` KV-shared tail, `42.9%` MLP)** | **Early-Exit `L23`, `Pre-pRoPE + INT4 SWA` (`20.44 KB/tok`)** | **`MinimalCone` + `L5 → L17` (`block64`/`token`)** |
| **`Gemma-4-26B-A4B`** | 32–64 GB Mac / **RTX 4090 (24 GB)** | `30L` MoE (`K=V` Global, SWA-1024) | `Pre-pRoPE raw_K (2× smaller) + INT4 SWA` (`~18 KB/tok`) | `L5 → L17` progressive sparse prefill |
| **`Qwen3.8-27B` (`qwen3_5`)** | 32–64 GB Mac / **RTX 4090 (24 GB)** | **`64L` (`48` Gated DeltaNet + `16` Full Attn)** | **16L `Pre-pRoPE KV` + 48L exact affine `(B_d, M_d, conv3)`** | **`O(1)` affine state chain `S @ M_d + B_d` + contiguous chunk refresh** |

> **Unified `llama.cpp` Consumer Backend Roadmap**: Instead of heavy datacenter stacks (SGLang/vLLM) or separate PyTorch+Triton CUDA maintenance, `RedKnot-mini` validates contiguous `block64`/`chunk` recipes and exact DeltaNet `(B_d, M_d)` composition in Python/MLX first, then targets a single ~600–800-line `llama.cpp` patch (`redknot-llama`) covering **Mac Metal + RTX 4090 CUDA + Vulkan + GGUF** with zero custom GPU shaders. See [docs/LLAMACPP_DESIGN.md](docs/LLAMACPP_DESIGN.md).

---

## Quick Start

### 1. Install (Apple Silicon, Python ≥ 3.10)

```bash
git clone https://github.com/rednote-machine-learning/RedKnot-mini.git
cd RedKnot-mini
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Parity & Metal Kernel Tests

```bash
pytest -v tests
```

Verifies RoPE / `ProportionalRoPE` at arbitrary positions, MLX group-64 INT4/INT8 quantization, span-clustered SDPA + custom Apple Silicon Metal SIMD kernel parity, bit-exact 1-row `Full + TailCompact == Full`, `RedKnot(all) == Full`, `MinimalCone` toggle equivalence, `26B MoE + K=V`, incremental indexing, and the local OpenAI-compatible HTTP server.

### 3. CLI Workflow (`info → index → ask → serve`)

```bash
# Inspect auto-discovered Gemma-4 topology & bank memory math
redknot info --model mlx-community/gemma-4-e4b-it-4bit

# Incrementally pre-encode local notes / repo into compact Early-Exit KV banks
redknot index ./docs ./src --bank-dir .redknot_banks

# Ask a question across indexed files with non-prefix progressive 12% prefill
redknot ask "How does two-stage causal backfill work?" --bank-dir .redknot_banks --compare-full

# Start local OpenAI-compatible server (GET /health, POST /v1/redknot/index, POST /v1/chat/completions)
redknot serve --host 127.0.0.1 --port 8080 --bank-dir .redknot_banks
```

### 4. Reproduce E1–E4 Edge Experiments

```bash
# Run full off-hours suite (E1 baseline -> E2 compact bank -> E3 ablations -> E4 0%-prefix multi-hop)
bash experiments/run_all_edge.sh
```

---

## Repository Layout (Strict 4-Layer Architecture)

```text
RedKnot-mini/
├── redknot_mini/
│   ├── runtime.py               # Unified RedKnotRuntime facade (Cold/Hot index + Adaptive ask)
│   ├── core/                    # Pure Python + NumPy (AST-tested: ZERO framework imports!)
│   │   ├── contracts.py         # ContextSpan / ModelSpec / HardwareProfile / InferenceBackend
│   │   ├── planner.py           # Four-axis AdaptivePlanner (route / family / entropy / memory)
│   │   ├── selector.py          # token / block64 / chunk + Hot forced-online masking
│   │   ├── router.py            # PrefixFirstRouter
│   │   ├── thinking.py          # OnlineRuminationGuard + Agent step thought budget
│   │   └── tiered_store.py      # Strict Hot/Cold TieredStore + AsyncBankBuilder + Dual LRU
│   ├── models/                  # Model-family topology & bank-schema adapters
│   │   ├── registry.py          # Auto-detection registry (Gemma 4 / Qwen 3.8)
│   │   ├── gemma4.py            # Gemma4Adapter (E2B / E4B / 26B-A4B / 31B)
│   │   └── qwen3_5.py           # Qwen35Adapter (Qwen3.8-27B / Qwen3.5 DeltaNet + Full)
│   ├── backends/                # Pluggable thin execution backends
│   │   ├── mlx/                 # Apple Silicon Metal + Linux mlx[cuda] (ready today!)
│   │   │   ├── backend.py       # MLXBackend implementing InferenceBackend
│   │   │   ├── gemma4_exec.py   # Gemma-4 Hybrid Hot/Warm sparse + 1-row MinimalCone
│   │   │   ├── qwen35_exec.py   # Qwen3.8 Hybrid Hot/Warm DeltaNet affine (B_d, M_d)
│   │   │   ├── attention.py     # Span-clustered SDPA + Metal SIMD kernel + FP32 scorer
│   │   │   ├── rope.py          # Contiguous & arbitrary-position RoPE / ProportionalRoPE
│   │   │   ├── quant.py         # Native MLX group-64 INT4/INT8/BF16 KV pack/unpack/slice
│   │   │   └── bank_io.py       # Early-Exit capture + atomic .safetensors mmap BankStore
│   │   ├── llamacpp/backend.py  # Unified llama.cpp light-patch backend contract (v0.3)
│   │   └── exllamav3/backend.py # Optional RTX 4090 EXL3 backend contract
│   ├── store.py / bench.py / server.py / cli.py
├── experiments/                 # E1-E4 reproducible benchmark runners + run_all_edge.sh
├── tests/                       # 29 unit, parity, hot/cold, and AST boundary tests
└── docs/
    ├── ARCHITECTURE.md          # Full v0.2 architecture (5 Mermaid diagrams + math)
    ├── BENCHMARKS.md            # Audited E1 results & ICML Hardware-Spectrum Table
    ├── LLAMACPP_DESIGN.md       # Unified llama.cpp light patch (~600-800 LOC, Mac + 4090 + Vulkan)
    └── CUDA_4090_ROADMAP.md     # Discrete 24 GB RTX 4090 PCIe / PinnedHostPool analysis
```

---

## Honest Scope & Boundaries

- **When to use Prefix Cache instead**: If consecutive prompts share ≥50% leading tokens in identical order (multi-turn chat over a static prompt), native prefix caching is strictly faster and lossless — `PrefixFirstRouter` routes those automatically.
- **When `RedKnot-mini` shines**: Dynamic multi-document RAG, local codebases, and agent tool outputs where blocks are reused in changing orders (`0%` prefix hit) and evidence is sparse relative to total context (`16K–128K`).
- **Task scope**: Sparse `12%` prefill excels at retrieval, multi-hop QA, and code localization; dense whole-document summarization over every sentence should use `method="full_compact"` (still `2.0×–2.7×` faster than stock `mlx-lm` with zero approximation!).

## Author & Maintainer

Created and maintained by **[@HuayiJin](https://github.com/HuayiJin)** (`RedNote Machine Learning Team`), as a standalone lightweight companion to [rednote-machine-learning/RedKnot](https://github.com/rednote-machine-learning/RedKnot).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
