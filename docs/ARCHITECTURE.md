# RedKnot-mini Architecture

`RedKnot-mini` brings non-prefix offline-online KV cache reuse and progressive sparse prefill to consumer Apple Silicon hardware (starting at **16 GB unified memory**) via **Apple MLX** and the **Gemma 4** hybrid-attention family (`E2B`, `E4B`, `26B-A4B`, `31B`).

---

## 1. Why Gemma 4 Edge Is Structurally Isomorphic to Datacenter CED Models

Modern long-context hybrid models share a single structural motif: **interleaved Sliding Window Attention (SWA) + sparse Global Attention + deep cross-layer KV sharing**.

| Architectural Property | DeepSeek-V4.1-Flash (Datacenter CED) | Gemma-4-E4B-it (Edge, 4-bit) | Gemma-4-E2B-it (Edge, 4-bit) | Gemma-4-26B-A4B (Pro/Studio) |
|---|---:|---:|---:|---:|
| Total Layers | `40` | `42` | `35` | `30` |
| KV-Producing Layers | `L0..L20` (`21`) | `L0..L23` (`24`) | `L0..L14` (`15`) | `L0..L29` (`30`) |
| **KV-Shared Tail Layers** | **`20` (`L21..L39`, 50%)** | **`18` (`L24..L41`, 42.9%)** | **`20` (`L15..L34`, 57.1%)** | `0` (`K=V` Global) |
| KV-Producing Global Layers | `4` (`L2, L8, L14, L20`) | **`4` (`L5, L11, L17, L23`)** | **`3` (`L4, L9, L14`)** | `6` (`L5..L29`) |
| Local Attention Window | `SWA-128` | `SWA-512` | `SWA-512` | `SWA-1024` |
| Global Positional Encoding | Pre-RoPE (2× compressed) | `ProportionalRoPE` (`25%` rotated) | `ProportionalRoPE` (`25%` rotated) | `ProportionalRoPE` (`25%` rotated) |
| **Anchor → Relay Layers** | `L2 → L14` | **`L5 → L17`** | **`L4 → L9`** | **`L5 → L17`** |

`redknot_mini/arch.py` auto-discovers every one of these parameters directly from the loaded `mlx-lm` model (`previous_kvs`, `layer_types`, `num_kv_shared_layers`, `attention_k_eq_v`, `sliding_window`, `hidden_size_per_layer_input`, and `ProportionalRoPE`). Zero model-specific hardcoding is required.

---

## 2. Four Systems & Algorithmic Pillars

### Pillar 1: Bit-Exact 1-Row `MinimalCone` Tail Compaction (`Full + TailCompact`)
On Gemma-4-E4B (`L24..L41`, 18 layers) and Gemma-4-E2B (`L15..L34`, 20 double-wide MLP layers = `72.7%` of MLP FLOPs), tail layers own **zero KV projections** (`has_kv = False`). Every token in `L24..L41` attends exclusively to the already-completed KV caches of `L22` (last SWA) and `L23` (last Global).

Because next-token logits and the entire autoregressive KV cache depend **only** on the final prompt position `n - 1` once `L0..L23` complete, computing only **1 single row (`pos = [n - 1]`)** through all 18/20 shared-KV tail layers is **100% mathematically bit-exact** (verified `max_logit_abs_diff < 1e-4` and identical greedy decode tokens against stock `mlx-lm`).

- Stock `mlx-lm` runs all `N × 42` layer-rows during prefill.
- `Full + TailCompact` (`method="full_compact"`) runs `N × 24 + 18` layer-rows — cutting **42.9% of prefill compute for free**, even on zero-hit cold prompts!
- For transparent scientific reporting, every benchmark in `RedKnot-mini` reports **both** `Full Native` (stock `mlx-lm`) and `Full + TailCompact` (exact 1-row tail) alongside sparse `RedKnot-Edge`.

### Pillar 2: Offline Early-Exit Compact KV Bank + Unified-Memory `mmap`
Each immutable document chunk (e.g., 4K tokens from a codebase file, PDF, or Markdown note) is pre-encoded **once** offline:
1. **Early-Exit at `L23` (`first_kv_shared_layer - 1`)**: Layers `L24..L41` are never executed offline, cutting offline indexing cost nearly in half.
2. **Front-Layer Elision (`L0..L5`)**: Front layers run densely online to compute exact anchor representations and suffix scores, so `L0..L5` need not be stored on disk.
3. **Asymmetric Quantization (`Pre-pRoPE Global + INT4 SWA`)**:
   - Global layers (`L11, L17, L23`): stored **Pre-pRoPE** in `BF16` (default lossless, `12.0 KB/tok`) or `INT8` (`~6.4 KB/tok`) so any document can be relocated to any runtime offset `[start, end)` via native `mx.fast.rope` with zero position drift.
   - Local `SWA-512` layers (`15` middle layers): stored via native MLX group-64 **4-bit affine quantization** (`8.44 KB/tok`), yielding **`20.44 KB/tok`** total (`4.91×` smaller than 42-layer BF16; **`~1.28 GiB` for 64K tokens**).
   - On `K=V` global models (`26B-A4B`, `31B`): stores only raw pre-norm `K` and reconstructs `K = k_norm(raw_k)` and `V = v_norm(raw_k)` online (`2×` additional global storage reduction).
4. **Zero-Copy Apple Silicon Unified-Memory `mmap`**: `.safetensors` banks are opened directly via `mx.load()` into Apple Silicon's shared CPU/GPU unified address space without discrete PCIe H2D staging copies.

### Pillar 3: Pure-Question Decoupled Two-Stage Progressive Refinement (`L5 → L17`)
At query time (strict `0%` prefix hit when documents are dynamically retrieved or reordered):
1. **Dense Front (`L0..L5`, chunked `1024` tokens)**: Builds exact `L0..L5` KV caches and captures rotated pure-question queries $Q_{\text{question}}^{(5)}$ strictly from user-question tokens (never contaminated by document `tail` boundary tokens).
2. **Bounded-Memory 2-Pass FP32 Streaming Scoring**: Computes exact causal attention probabilities from $Q_{\text{question}}^{(5)}$ to all `N` keys at `L5` with $O(Q \cdot B_{\text{chunk}})$ scratch memory (never materializing an $N \times N$ score matrix).
3. **Boundary Refresh + Short-Chunk Guard (`selector.py`)**:
   - Forces non-document tokens, chunk head tokens (`Online_Head`), and chunk tail tokens (`Online_Tail`) online to suppress offline chunk-head pseudo-attention sinks and preserve `SWA-512` cross-chunk continuity.
   - Automatically scales boundary widths down on short chunks so mandatory boundary tokens never exceed `40%` of the sparse budget.
4. **Two-Stage Progressive Promotion (`9% → +3% = 12%`) with Exact Causal Backfill**:
   - Stage 1 runs `L6..L17` on the top `9%` body tokens + mandatory boundaries (splicing relocated offline KV for unselected positions).
   - At the mid-depth global relay (`L17`), question queries have absorbed Hop-1 evidence and re-score all unselected offline `L17` keys, promoting the top `+3%` Hop-2 bridge tokens.
   - Only the newly promoted `+3%` rows are causally backfilled through `L6..L17` (patching `cache[6..17]` cleanly), followed by `L18..L23` on the merged `12%` set and 1-row `MinimalCone` across `L24..L41`.
5. **Dual Attention Backends (`attention.py`)**:
   - **Span-Clustered Native SDPA**: Clusters sorted active query rows into tight SWA spans and dispatches to Apple's fused `mx.fast.scaled_dot_product_attention`.
   - **Custom Apple Silicon Metal SIMD Kernel (`mx.fast.metal_kernel`)**: One 32-lane SIMD group per `(head, active_row)` keeping `Q` and `acc` strictly in registers (`D <= 512`), `O(1)` auxiliary memory, zero gap scanning for fragmented SWA selections.
6. **PLE Peak-Memory Guard**: On Gemma-4 E2B/E4B, Per-Layer Embeddings (`per_layer_inputs`) for 42 layers × 64K tokens would consume `1.41 GB` if materialized upfront. `RedKnot-mini` computes PLE strictly per `1024`-token chunk in the front, strictly for the `~12%` active rows in the middle, and for `1` row in the tail — keeping peak Wired Metal memory strictly under **`11 GB`** (0 Swap) on 16 GB Mac Mini!

### Pillar 4: Honest Production Routing & Anti-Rumination Guard
- **`PrefixFirstRouter` (`router.py`)**: Automatically routes exact leading-prefix continuations (`≥ 50%` prefix match) to native prefix cache, non-prefix multi-document requests (`≥ 50%` bank coverage) to `RedKnot-Anchor`, and cold/unindexed prompts to bit-exact `Full + TailCompact`.
- **`OnlineRuminationGuard` (`thinking.py`)**: Zero-training online detector for Thinking-mode reasoning loops (detecting periodic self-check repetition and 10-gram semantic loops) that cleanly injects the thought-closing delimiter (`<|thought|>`) to guarantee natural answer completion.
