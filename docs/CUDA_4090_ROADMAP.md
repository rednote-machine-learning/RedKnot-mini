# Consumer CUDA / RTX 4090 (24 GB VRAM) Architecture Roadmap

This document specifies how `RedKnot-mini` extends from Apple Silicon Unified Memory (MLX) to discrete consumer NVIDIA GPUs — specifically **single RTX 4090 (`24 GB GDDR6X`, `1008 GB/s`, Ada Lovelace `SM 8.9`, PCIe Gen4 x16)** — while keeping the algorithm layer (`arch.py`, `selector.py`, `router.py`, `thinking.py`, `store.py`, `server.py`) 100% shared.

---

## 1. Fundamental Hardware Shift: Apple Silicon UMA vs. RTX 4090 Discrete VRAM

| Dimension | Apple Silicon (16–18 GB UMA) | NVIDIA RTX 4090 (24 GB VRAM + 64 GB DDR5) | Architectural Implication |
|---|---|---|---|
| Memory Model | Unified CPU/GPU pool (`16–18 GB` total) | Split `24 GB` VRAM + `32–64 GB` DDR5 Host RAM | Banks live in **Pinned DDR5 RAM**, not VRAM |
| Bank Transport | Zero-copy `mmap` (`mx.load`) | PCIe 4.0 x16 (`~24–26 GB/s` pinned H2D) | **Layer-pipelined async double-buffered H2D** hides transfer |
| Compute Throughput | `~14 TFLOPS` FP16 (compute-bound at 64K) | `165 TFLOPS` BF16 / `330 TFLOPS` FP8 (`>10×` faster) | Host Python overhead & scatter stalls become first-order (same Amdahl lesson as Blackwell B300!) |
| Sweet-Spot Models | `Gemma-4-E2B-4bit` (`2.5 GB`), `E4B-4bit` (`4.2 GB`) | **`Gemma-4-E4B (FP8/BF16, ~9 GB)`** & **`Gemma-4-26B-A4B (W4A16 Marlin, ~15.5 GB)`** | Lossless FP8 on E4B up to `128K–256K`, or MoE 26B-A4B flagship on 1 card! |
| Kernel Stack | MLX `mx.fast.sdpa` + `mx.fast.metal_kernel` | **Triton Fused Sparse-Pos FlashAttention** + **Marlin/FP8 GEMM** | Fused on-the-fly INT4 SWA dequant inside Triton attention loop |

---

## 2. Five Concrete Engineering Components for the RTX 4090 Backend

### 2.1 Backend Separation (Zero Duplication of Core Logic)
Keep `selector.py`, `router.py`, `thinking.py`, `store.py`, `server.py`, and `bench.py` completely framework-agnostic, and introduce `redknot_mini/backends/cuda/`:
- `pinned_pool.py` — Double-buffered pinned DDR5 host slab allocator (directly adapted from our B300 `PinnedHostPool` breakthrough that cut pageable `CPU gather + H2D` `3.85×`!).
- `attn_triton.py` — Fused Triton sparse-position causal + SWA FlashAttention kernel.
- `quant_triton.py` — Fused group-64 INT4 SWA pack/unpack & optional on-the-fly dequant in Triton.
- `rope_triton.py` — Fused contiguous & arbitrary-position RoPE / `ProportionalRoPE`.
- `cuda_engine.py` — Layer-pipelined `RedKnotCudaEngine` (standalone PyTorch/Transformers + Marlin/FP8, plus optional vLLM connector hook).

### 2.2 Layer-Pipelined Async H2D Streaming Over PCIe 4.0
For a `64K` compact bank (`~1.28 GiB` on `Gemma-4-E4B`, or `~1.2–1.4 GiB` on `Gemma-4-26B-A4B` with `K=V` globals):
- Total PCIe 4.0 x16 transfer at `24 GB/s` is only **`~53 ms`** across all 18 stored layers (`~3 ms/layer`).
- Using two CUDA streams (`stream_compute`, `stream_h2d`) + 2-slot ring buffer in VRAM (`buf[0]`, `buf[1]`):
  - While `stream_compute` runs layer `i` (sparse `12%` QKV/attn/MLP), `stream_h2d` asynchronously copies layer `i + 1`'s pinned INT4 SWA + BF16 Pre-pRoPE Global bank into `buf[(i + 1) % 2]`.
  - **Result**: ~95%+ of PCIe transfer latency is completely overlapped behind GPU compute, AND transient KV bank VRAM stays strictly **`~140 MB` (2 layers)** instead of `1.3–5.0 GiB` — unlocking **`128K–256K`** contexts on a single 24 GB card!

### 2.3 Fused Triton Sparse-Position FlashAttention + On-the-Fly INT4 SWA Dequant
- On RTX 4090 (`SM 8.9`), naive PyTorch scatter/gather or unpacking full `64K` INT4 SWA layers to BF16 before attention wastes memory bandwidth (`1008 GB/s`) and kernel launch latency.
- A single Triton kernel takes `Q[M, H, D]` + `positions[M]` + `K_packed / V_packed` (with per-group-64 scale/zero) and computes exact causal + SWA-512/1024 attention via Tensor Cores (`tl.dot`), skipping out-of-window blocks in $O(1)$ without materializing an `M × N` mask.
- For Global layers (`L5, L11, L17, L23` on E4B; `L5..L29` on 26B-A4B), `K/V` are already BF16 (or `K=V` raw K reconstructed via fused `k_norm`/`v_norm` kernel) and feed directly into FlashAttention-2 / Triton `tl.dot`.

### 2.4 Double-Buffered `PinnedHostPool` for Ultra-Long (`128K–256K`) `FrontFrames`
- At `128K–256K` on `24 GB` VRAM, keeping full-length `h_anchor` (`256K × 2560 × 2B ≈ 1.31 GB`, or `2.0 GB` on 26B) on GPU is tight alongside `15.5 GB` weights and KV caches.
- Offloading `h_anchor` chunk-by-chunk to pre-allocated pinned DDR5 slabs and gathering Stage-1/Stage-2 active rows via `torch.index_select(..., out=pinned_staging)` + `non_blocking=True` avoids PyTorch's pageable staging trap (the exact trap that cost `+2.365 s` on B300 before `PinnedHostPool`!).

### 2.5 Model-Specific Wins on Single RTX 4090 (24 GB)
1. **`Gemma-4-E4B-it` (`FP8` / `BF16`, `~9 GB` VRAM)**:
   - Zero 4-bit weight quantization degradation!
   - Keeps **both** bit-exact 1-row `TailCompact` (`L24..L41` skipped = `42.9%` layers + 3/7 globals) **and** `12%` progressive sparse middle (`L6..L23`).
   - Fits `128K–256K` cleanly in 24 GB VRAM + 64 GB DDR5.
2. **`Gemma-4-26B-A4B-it` (`W4A16 Marlin`, `~15.5 GB` VRAM)**:
   - Flagship consumer intelligence (26B MoE, only 4B active params/token, `attention_k_eq_v = True` halving global KV bank size).
   - Has `0` KV-shared tail layers (`L0..L29` all produce KV; only `L29` post-attention MoE compacts to 1 row). Because `24 / 30` (`80%`!) of layers are sparse middle layers (`L6..L29`), RedKnot's pure `12%` progressive sparse prefill becomes the dominant accelerator (`~3×+` TTFT speedup at `64K`!), while keeping MoE token-per-expert batch healthy (`~7.7K` active rows at `64K`).
   - Can optionally integrate as a zero-patch **vLLM / SGLang connector** once standalone PyTorch+Triton parity passes `100%`.
