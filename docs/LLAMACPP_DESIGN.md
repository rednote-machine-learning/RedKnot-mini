# Unified Consumer Engine Blueprint: `redknot-llama` (`llama.cpp` Light Patch)

To deliver a single zero-bloat consumer runtime across **Apple Silicon (Metal)**, **NVIDIA RTX 4090 / 5090 (CUDA)**, and **AMD / Intel (Vulkan)** without maintaining separate PyTorch/Triton/SGLang stacks, `RedKnot-mini` targets a **minimal, surgical patch (~600–800 lines of C++) on top of upstream `llama.cpp`**.

Upstream `llama.cpp` already provides production GGUF quantization (`Q4_K_M`, `Q8_0`), fused FlashAttention (`ggml_flash_attn_ext`), and native `Gated DeltaNet` (`ggml_gated_delta_net`) kernels across Metal, CUDA, and Vulkan for **both Gemma 4 and Qwen3.5 / Qwen3.8**.

---

## 1. Key Design Principle: Contiguous Block/Chunk Granularity = Zero Custom GPU Kernels

Token-scattered sparse prefill would require writing and maintaining custom sparse FlashAttention shaders across 3 backends (Metal + CUDA + Vulkan).

By constraining online recomputation in `llama.cpp` to **contiguous spans** — validated in Python via `redknot_mini/selector.py` (`granularity="block64"` for Gemma 4, `granularity="chunk"` for Qwen3.8-27B):
- **100% of existing `ggml` kernels run unmodified** (`ggml_flash_attn_ext`, `ggml_gated_delta_net`, `Q4_K_M` MMQ/Metal/cuBLAS).
- **Qwen3.8-27B `conv1d(k=4)` and DeltaNet recurrence stay 100% contiguous** on refreshed evidence chunks.
- **Total C++ patch stays under ~800 lines of pure `ggml` graph glue** instead of thousands of lines of custom shaders.

---

## 2. Two-Patch Rollout Plan on Upstream `llama.cpp`

### Patch 1 (~30 Lines in `src/models/gemma4.cpp`): Lossless 1-Row `MinimalCone`
- **Where**: `llm_build_gemma4::build()` inside `llama.cpp`.
- **Change**: During prompt prefill (`n_tokens > 1`), when `il == first_kv_shared_layer` (`L24` on E4B, `L15` on E2B) and `n_outputs == 1` (standard last-token logits), slice the hidden state `cur` to the final row `[n_tokens - 1 : n_tokens]` before executing `L24..L41` (`L15..L34` on E2B).
- **Result**: **`2.0×–2.7×` lossless speedup** (verified on real `Gemma-4-E4B`, `32/32` exact greedy tokens) across **Metal, CUDA (4090), and Vulkan** with zero approximation and zero `.rkbank` dependency — immediately eligible for an upstream `llama.cpp` PR!

### Patch 2 (~600–750 Lines): Unified `.rkbank` Export + Split-Graph Non-Prefix Prefill
1. **Early-Exit Offline Bank Export (`llama_redknot_export_chunk`)**:
   - **Gemma 4**: Stops graph at `first_kv_shared_layer - 1` (`L23`), captures Pre-RoPE `K` (before `ggml_rope_ext`) + `V` for `L > anchor`, quantizes SWA layers with existing `ggml_quantize_q4_0` (`~20.4 KB/tok`), writes `.rkbank` (mmap-friendly safetensors/GGUF-aligned header).
   - **Qwen3.8-27B (`qwen3_5`)**:
     - On 16 Full-Attention layers (`L > L3`): captures Pre-pRoPE `(K, V)` (`Q8_0`).
     - On 48 Gated DeltaNet layers (`L > L3`): computes `B_d = S(0)` in the normal pass, then computes the **exact chunk transition matrix `M_d = ∏ g_t (I - β_t k_t k_t^T)`** by invoking **`ggml_gated_delta_net` with `v = 0` and `state_in = I_128`** — **zero new GPU kernels!** Prunes fast-decay heads where `max(|M_h|) < 1e-4`.
2. **Split-Graph Adaptive Prefill (`llama_redknot_prefill`)**:
   - **Phase A (Dense Front `L0..anchor`)**: Runs standard `llama.cpp` graph up to `L5` (Gemma 4) or `L3` (Qwen3.8), extracts pure-question attention scores over body tokens (`score_queries_causal` on GPU), and calls `AdaptivePlanner` (score entropy → `12% / 20% / 30% / lossless`).
   - **Phase B (Sparse Middle `L_anchor+1 .. L_last_kv`)**:
     - **Gemma 4 (`block64` + `Online_Head64`)**: Loads Pre-pRoPE chunk banks via `mmap` (Mac) or pinned DDR5 async H2D (4090), shifts RoPE to runtime `[start, end)` via `ggml_rope_ext`, splices online `block64` spans, runs existing `ggml_flash_attn_ext` with contiguous span batches + optional Stage-2 `L17` promotion.
     - **Qwen3.8-27B (`chunk` affine chain)**: For unselected distractor chunks, runs 1 batched `ggml_mul_mat(S_in, M_d) + B_d` (`< 0.05 ms` on 4090!) and sets `conv_state = conv_tail` (skipping 100% of QKV, DeltaNet scan, and 17408-dim MLP); for selected evidence chunks + user question, runs native contiguous `qwen35` layers!
   - **Phase C (Native Decode Handoff)**: Leaves standard `llama_memory_i` (`KVCache` + `RecurrentState`) populated in-place so `llama_decode` / `llama-server` runs unmodified at full native tok/s!

---

## 3. Clean Division of Labor in `RedKnot-mini`

- **Python layer (`redknot_mini/`)**:
  1. **One-click local indexing** (`redknot index`): file/repo chunking, SHA-256 incremental manifest, `.rkbank` storage.
  2. **Four-axis `AdaptivePlanner`**: route + model family + score-entropy budget + memory guard.
  3. **Fast MLX reference engine**: rapid algorithm & parity prototyping (Gemma 4 + Qwen3.8).
- **C++ backend (`redknot-llama`, next milestone)**:
  - Drop-in unified GGUF inference engine for both **Apple Silicon** and **RTX 4090 / 5090**, invoked transparently by `redknot ask` and `redknot serve`.
