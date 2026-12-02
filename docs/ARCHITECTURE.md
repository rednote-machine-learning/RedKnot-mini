# RedKnot-mini v0.2 Architecture

`RedKnot-mini` is a consumer-hardware non-prefix KV cache reuse and zero-config adaptive long-context engine for hybrid-attention LLMs (**Gemma 4** & **Qwen 3.8-27B / Qwen 3.5**) across **Apple Silicon (MLX / Metal)** and **NVIDIA RTX 4090 / 5090 (`mlx[cuda]`, `ExLlamaV3`, and `llama.cpp` light patch)**.

Three non-negotiable engineering invariants govern the entire codebase:
1. **Strict Hot/Cold Separation — NEVER Synchronous Full-Workspace Sync**: `redknot index` builds lightweight Cold metadata in milliseconds (`0` GPU calls); dirty/edited files, tool outputs, and first-miss chunks execute immediately as **Hot online** (`0 ms` build wait); only stable hot chunks (`hits >= 2` or explicitly `--pin`ned) promote asynchronously in the background into Warm `.rkbank` storage under strict Disk + RAM LRU budgets.
2. **Zero-Config Four-Axis Adaptive Inference**: `AdaptivePlanner` automatically decides Prefix Cache vs. Hybrid Hot/Warm RedKnot vs. Lossless `Full + TailCompact`, adapts sparse budget (`12% → 20% → 30% → lossless`) from anchor-layer attention concentration/entropy, and guards local memory.
3. **Strict Unidirectional Layering (AST-Enforced)**: `redknot_mini/core/` is pure Python + NumPy and is statically forbidden from importing `mlx`, `mlx_lm`, `torch`, `triton`, `llama_cpp`, `exllamav3`, or `redknot_mini.backends` (enforced by `tests/test_architecture_boundaries.py`).

---

## 1. Four-Layer System Architecture

```mermaid
flowchart TB
    subgraph L0["Layer 0 · User & Local Agent Surface (Zero Model/Hardware Flags)"]
        direction LR
        CLI["CLI: redknot index / ask / serve / info"]
        API["OpenAI Server (+ SSE)\n/v1/chat/completions · /v1/redknot/index"]
        RT["RedKnotRuntime Facade\nrt.index(cold) · rt.ask(adaptive)"]
    end

    subgraph L1["Layer 1 · Backend-Agnostic Core redknot_mini/core/ (Pure Python + NumPy)"]
        direction LR
        TIER["TieredStore (Strict Hot/Cold)\n• Cold: ms metadata + SHA-256 (0 GPU)\n• Hot: dirty/new files 100% online\n• Warm: async .rkbank + Disk/RAM LRU"]
        PLANNER["AdaptivePlanner (4-Axis Brain)\n① Prefix-First + Hybrid Hot/Warm route\n② Model-family strategy\n③ Anchor score-entropy dynamic budget\n④ Hardware memory guard + cancel_event"]
        SEL["Selector & Thinking Guard\ntoken / block64 / chunk\nHot forced online · Short-Chunk Guard · RuminationGuard"]
        PROTO["Core Protocols (contracts.py)\nContextSpan · ModelSpec · ModelAdapter · InferenceBackend"]
    end

    subgraph L2["Layer 2 · Model-Family Adapters redknot_mini/models/"]
        direction LR
        G4["Gemma4Adapter (SWA + Global + KV-Shared)\nE2B / E4B / 26B-A4B / 31B\n• Early-Exit at L23/L14\n• block64/token 2-stage L5→L17\n• Lossless 1-row MinimalCone"]
        Q38["Qwen35Adapter (3:1 Gated DeltaNet + Full)\nQwen3.8-27B / Qwen3.5\n• 16L Pre-pRoPE KV + 48L affine (B_d, M_d)\n• O(1) S=S@M_d+B_d on Warm distractors\n• Contiguous DeltaNet on evidence & Hot spans"]
        REG["AutoRegistry\nAuto-detects model family from weights/config"]
    end

    subgraph L3["Layer 3 · Pluggable Hardware Backends redknot_mini/backends/"]
        direction LR
        MLX["MLXBackend (Production-Ready)\nApple Silicon Metal + Linux mlx[cuda]\nZero-copy mmap · SDPA + Metal SIMD kernel"]
        LLAMA["LlamaCppBackend (v0.3 Contract)\nUnified GGUF light patch (~600-800 LOC)\nMac Metal + 4090 CUDA + Vulkan"]
        EXL["ExLlamaV3Backend (Optional 4090 Contract)\nEXL3 3.5-4bpw + k8v4 KV on 24 GB VRAM"]
    end

    CLI & API & RT --> TIER
    CLI & API & RT --> PLANNER
    PLANNER --> SEL
    TIER & PLANNER --> PROTO
    PROTO -.-> REG
    REG --> G4 & Q38
    G4 & Q38 --> MLX & LLAMA & EXL
```

---

## 2. Strict Hot/Cold Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> Cold : "redknot index (stat + chunk + SHA-256, <0.5s, 0 GPU)"

    Cold --> Hot : "First query miss / Agent reads file\nRuns 100% online immediately (0 build wait!)"
    Hot --> Hot : "Dirty edited file / tool_result\nor hits < promote_after_hits"

    Hot --> AsyncQueue : "Hotspot condition met:\nlen >= threshold & hits >= 2 & stable\n(or explicit --pin)"
    AsyncQueue --> Warm : "Background AsyncBankBuilder promotes\natomically to .rkbank during GPU idle"

    Warm --> Warm : "Sub-5ms mmap hit / async H2D\nShared across sub-agents with different System Prompts"
    Warm --> Hot : "Millisecond mtime/sha256 dirty detection\nInstant downgrade to Hot online (0 stale reads)"
    Warm --> Cold : "Exceeds Disk / RAM LRU cap\nAutomatic eviction frees space"
```

---

## 3. Hybrid Hot/Warm Dataflow & Four-Axis Adaptive Inference

```mermaid
flowchart LR
    REQ["Prompt + Workspace Files"] --> RESOLVE["TieredStore.resolve_chunks()\nms dirty check -> Warm (.rkbank) + Hot (online)"]
    RESOLVE --> R{"Axis 1: Route\nPrefix >= 50%? / Warm >= 35%?"}

    R -- "Prefix Hit" --> PFIX["Native Prefix Cache"] --> DEC["Native Decode +\nOnlineRuminationGuard"]
    R -- "All-Hot or < 4K" --> FULL["Lossless Full + TailCompact\n(2.0x-2.7x free on Gemma-4)"] --> DEC
    R -- "0% Prefix & Warm >= 35%" --> FRONT["Dense Front L0..L_anchor\n(Gemma4: L0..L5 | Qwen3.8: L0..L3)\nPure-Question 2-Pass FP32 Score"]

    FRONT --> ENT{"Axis 3: Anchor Concentration\nTop-12% Mass & H_norm"}
    ENT -- "Sharp" --> B12["Tight 12%"] --> EXEC{"Axis 2 & 4: Hybrid Hot+Warm\n(cooperative cancel_event)"}
    ENT -- "Moderate" --> B20["Balanced 20%"] --> EXEC
    ENT -- "Flat Summary" --> B30["Wide 30% / Lossless"] --> EXEC

    EXEC -- "Gemma 4" --> EG4["Warm: Pre-pRoPE + block64 sparse\nHot: 100% forced online\nTail L24..L41: 1-row MinimalCone"] --> DEC
    EXEC -- "Qwen 3.8" --> EQ38["Warm distractors: O(1) S=S@M_d+B_d\nWarm evidence & Hot: contiguous DeltaNet"] --> DEC
    RESOLVE -. "Access stats" .-> BG["AsyncBankBuilder\n(Idle background promotion)"]
```

---

## 4. Core Protocol Contracts (`core/contracts.py`)

```mermaid
classDiagram
    class ContextSpan {
        +str doc_id
        +int start
        +int end
        +str temperature
        +bool pinned_online
        +str content_sha256
        +str bank_key
    }

    class ModelSpec {
        +str family
        +str model_id
        +int num_layers
        +tuple layer_types
        +tuple kv_shared_from
        +int anchor_layer
        +int relay_layer
        +bool supports_minimal_cone
        +bool supports_affine_deltanet
    }

    class TieredStore {
        +float max_disk_gb
        +float max_ram_gb
        +int promote_after_hits
        +scan_cold(paths, pin_paths) ScanReport
        +resolve_chunks(chunk_ids) tuple
        +mark_dirty(source_path) int
        +maybe_schedule_promotions(records) list
    }

    class AdaptivePlanner {
        +HardwareProfile hardware
        +PrefixFirstRouter router
        +plan_initial(tokens, spec, spans) AdaptivePlan
        +adapt_budget_from_anchor(plan, scores, spans) AdaptivePlan
    }

    class InferenceBackend {
        <<Protocol>>
        +str name
        +ModelSpec spec
        +encode_chunk_bank(tokens, path, bank_key, cancel) BankArtifact
        +load_bank(path) Any
        +prefill_prefix_cache(tokens, lcp, cancel) PrefillOutput
        +prefill_lossless(tokens, cancel) PrefillOutput
        +prefill_front_and_score(tokens, q_pos, cancel) FrontState
        +prefill_hybrid_tail(front, tokens, spans, banks, cfg, cancel) PrefillOutput
        +decode(prefill_out, decode_cfg, cancel) GenerationResult
    }

    class RedKnotRuntime {
        +InferenceBackend backend
        +TieredStore store
        +AdaptivePlanner planner
        +index(paths, pin_paths) ScanReport
        +ask(question, cancel) tuple
    }

    RedKnotRuntime --> InferenceBackend
    RedKnotRuntime --> TieredStore
    RedKnotRuntime --> AdaptivePlanner
    TieredStore ..> ContextSpan
    AdaptivePlanner ..> ModelSpec
    InferenceBackend ..> ModelSpec
    InferenceBackend ..> ContextSpan
```

---

## 5. Runtime Sequence (With Live Edit Dirty Downgrade & Lazy Promotion)

```mermaid
sequenceDiagram
    actor User as User / Local Agent
    participant RT as RedKnotRuntime
    participant Store as TieredStore
    participant Plan as AdaptivePlanner
    participant BE as InferenceBackend
    participant BG as AsyncBankBuilder

    User->>RT: ask(question)
    RT->>Store: resolve_chunks() + ms stat(mtime) dirty check
    Store-->>RT: 19×Warm (.rkbank mmap) + 1×Hot (edited file)

    RT->>Plan: plan_initial(warm_hit=95%, prefix_hit=0%)
    Plan-->>RT: plan0 (route="redknot", hybrid hot/warm)

    RT->>BE: prefill_front_and_score(tokens, q_pos, cancel)
    BE-->>RT: FrontState + anchor_scores (numpy)
    RT->>Plan: adapt_budget_from_anchor(plan0, anchor_scores)
    Plan-->>RT: plan1 (12% / 20% / 30% / lossless)

    RT->>BE: prefill_hybrid_tail(FrontState, plan1, spans, warm_banks, cancel)
    BE-->>RT: PrefillOutput (first_logits + native KV/DeltaNet cache)
    RT->>BE: decode(PrefillOutput, OnlineRuminationGuard, cancel)
    BE-->>User: Answer + telemetry

    RT->>BG: maybe_schedule_promotions(hot_records)
    BG-->>Store: Async .rkbank write + Disk/RAM LRU eviction (when GPU idle)
```

---

## 6. Mathematical Foundations of Both Supported Model Paradigms

### A. Gemma 4 Family (`E2B / E4B / 26B-A4B / 31B`)
- **1-Row `MinimalCone` (`Full + TailCompact`)**: Shared tail layers (`L24..L41` on E4B, `L15..L34` on E2B) own zero KV projections (`has_kv = False`) and read strictly from `cache[22]` / `cache[23]`. Computing only 1 single row (`pos = n - 1`) across all 18/20 shared tail layers is **100% lossless** (`32/32` exact greedy decode tokens on real `Gemma-4-E4B-it-4bit`, `1.97×–2.69×` faster than stock `mlx-lm`).
- **Early-Exit Compact Bank (`20.44 KB/tok` on E4B, `4.80×` cut)**: Stops offline capture at `L23`, elides `L0..L5`, stores Pre-pRoPE Global (`BF16`/`INT8`, or single `raw_k` for `K=V` 26B/31B) + MLX group-64 `INT4` SWA.
- **Pure-Question Two-Stage Progressive (`L5 → L17`)**: Supports both `token` and `llama.cpp`-friendly contiguous `block64` selection with exact causal backfill and bounded per-chunk/sparse PLE computation.

### B. Qwen 3.8-27B / Qwen 3.5 (`qwen3_5`: 48L Gated DeltaNet + 16L Full Attention)
- **Exact Right-Linear Affine Operator on Recurrent State $S \in \mathbb{R}^{H_v \times D_v \times D_k}$**:
  $$S_t = S_{t-1} \cdot \underbrace{g_t \bigl(I_{D_k} - \beta_t k_t k_t^\top\bigr)}_{M_t} + \underbrace{\beta_t v_t k_t^\top}_{B_t} \implies S_{\text{end}}(S_{\text{in}}) = S_{\text{in}} \cdot M_d + B_d$$
- **Zero Custom GPU Shaders for $M_d$**: Calling the native `gated_delta_update` (or `llama.cpp`'s `ggml_gated_delta_net`) with `v = zeros` and `state_in = eye(Dk)` computes the exact chunk transition matrix $M_d = M_1 \cdots M_L$ in one native kernel call, pruning fast-decay heads where $\max |M_d[h]| < 10^{-4}$ to zero bytes.
- **Contiguous Hybrid Execution**: After dense `L0..L3` (`6.25%` of layers), unselected Warm distractor chunks skip 100% of QKV, `conv1d`, DeltaNet scan, and 17,408-dim MLP via $O(1)$ `S = S @ M_d + B_d`, while selected evidence chunks and any Hot dirty chunks run contiguously through native DeltaNet + Full Attention with exact handoff to stock decode.
