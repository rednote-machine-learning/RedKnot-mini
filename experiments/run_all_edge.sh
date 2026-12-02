#!/usr/bin/env bash
# One-click reproducible RedKnot-mini Edge suite (E1 -> E4) for Apple Silicon (MLX).
# Recommended to run during off-hours / idle machine to avoid macOS desktop swap interference.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"
MODEL="${MODEL:-mlx-community/gemma-4-e4b-it-4bit}"
CACHE_LIMIT_GB="${CACHE_LIMIT_GB:-1.5}"
OUT_DIR="${ROOT_DIR}/experiments/results"
mkdir -p "${OUT_DIR}"

echo "=== [E1] Native Full vs Bit-Exact 1-Row TailCompact (8K / 16K / 32K / 64K) ==="
"${PYTHON}" "${ROOT_DIR}/experiments/run_e1_baseline.py" \
  --model "${MODEL}" \
  --lengths 8192 16384 32768 65536 \
  --metal-cache-limit-gb "${CACHE_LIMIT_GB}" \
  --output "${OUT_DIR}/e1_baseline.json"

echo "=== [E2] Early-Exit Compact KV Bank & Zero-Copy Unified-Memory mmap (64K) ==="
"${PYTHON}" "${ROOT_DIR}/experiments/run_e2_bank.py" \
  --model "${MODEL}" \
  --total-tokens 65536 \
  --doc-chunk-tokens 4096 \
  --formats all \
  --metal-cache-limit-gb "${CACHE_LIMIT_GB}" \
  --output "${OUT_DIR}/e2_bank.json"

echo "=== [E3] Parity Gates + MinimalCone / Progressive 12% Ablation (16K / 32K / 64K) ==="
"${PYTHON}" "${ROOT_DIR}/experiments/run_e3_ablation.py" \
  --model "${MODEL}" \
  --lengths 16384 32768 65536 \
  --e1-json "${OUT_DIR}/e1_baseline.json" \
  --skip-full-native-above 32768 \
  --metal-cache-limit-gb "${CACHE_LIMIT_GB}" \
  --output "${OUT_DIR}/e3_ablation.json"

echo "=== [E4] Strict 0%-Prefix Multi-Doc Multi-Hop + RULER Evaluation (16K, 16q) ==="
"${PYTHON}" "${ROOT_DIR}/experiments/run_e4_eval.py" \
  --model "${MODEL}" \
  --length 16384 \
  --num-chunks 8 \
  --ruler-per-task 4 \
  --multihop-cases 8 \
  --use-compact-as-full \
  --metal-cache-limit-gb "${CACHE_LIMIT_GB}" \
  --output "${OUT_DIR}/e4_eval.json"

echo "All E1-E4 reports saved under ${OUT_DIR}"
