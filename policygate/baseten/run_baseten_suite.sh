#!/usr/bin/env bash
set -euo pipefail

# Reproducible Baseten Model API (full 336-scenario sealed_v4 frontier eval) + 4-Sandbox Parallel
# SQLite Verification suite for PolicyGate v4.1 ($0 Modal GPU).
# Requires authenticated `baseten` CLI (`baseten auth login` or BASETEN_API_KEY).

PYTHON_BIN="${PYTHON_BIN:-python3}"
RAW_OUT_DIR="${RAW_OUT_DIR:-/tmp/policygate_baseten_raw_traces}"
mkdir -p "$RAW_OUT_DIR"

echo "=== [1/3] Baseten Model API Full 336-Scenario sealed_v4 Baseline: deepseek-ai/DeepSeek-V4-Flash-0731 ==="
"$PYTHON_BIN" policygate/baseten/eval_model_api.py \
  --model deepseek-ai/DeepSeek-V4-Flash-0731 \
  --split sealed_v4 \
  --max-workers 6 \
  --min-interval 0.52 \
  --raw-out-dir "$RAW_OUT_DIR" \
  --tag deepseek_v4_flash_sealed_v4 \
  --resume

echo "=== [2/3] Baseten Model API Full 336-Scenario sealed_v4 Baseline: nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B ==="
"$PYTHON_BIN" policygate/baseten/eval_model_api.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B \
  --split sealed_v4 \
  --max-workers 6 \
  --min-interval 0.52 \
  --raw-out-dir "$RAW_OUT_DIR" \
  --tag nemotron_120b_sealed_v4 \
  --resume

echo "=== [3/3] 4-Sandbox Parallel Full-Corpus SQLite Verification (3,360+ episodes across 4 unseen domains) ==="
"$PYTHON_BIN" policygate/baseten/verify_in_sandbox.py \
  --extra-corpus "baseten_deepseek_v4_flash_sealed336=${RAW_OUT_DIR}/deepseek_v4_flash_sealed_v4_samples.jsonl" \
  --extra-corpus "baseten_nemotron_120b_sealed336=${RAW_OUT_DIR}/nemotron_120b_sealed_v4_samples.jsonl" \
  --extra-corpus "baseten_gpt_oss_120b_sealed32=policygate/results/baseten/gpt_oss_120b_sealed32_samples.jsonl"

echo "=== Done! Compact summaries written under policygate/results/baseten/; raw JSONLs in $RAW_OUT_DIR ==="
