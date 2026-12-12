#!/usr/bin/env bash
set -euo pipefail

# Reproducible Baseten Model API (full 336-scenario sealed_v4 frontier evals) +
# Live 4-Sandbox Closed-Loop Step-by-Step SQLite Evaluation (`eval_live_sandbox_loop.py`) +
# 4-Sandbox Parallel 3,392-Episode Verification (`verify_in_sandbox.py`) suite ($0 Modal GPU).
# Requires authenticated `baseten` CLI (`baseten auth login` or BASETEN_API_KEY).
#
# Optional Dedicated Serving (Truss, requires Baseten org billing method):
#   bash policygate/baseten/deploy_truss.sh
#   python3 policygate/baseten/eval_live_sandbox_loop.py --backend truss --model-ref <MODEL_ID> \
#     --served-model-name policygate-v41-ministral-3-8b --instance-type H100MIG --tag live_sandbox32_truss_soup8b

PYTHON_BIN="${PYTHON_BIN:-python3}"
RAW_OUT_DIR="${RAW_OUT_DIR:-/tmp/policygate_baseten_raw_traces}"
mkdir -p "$RAW_OUT_DIR"

echo "=== [1/5] Baseten Model API Full 336-Scenario sealed_v4 Baseline: deepseek-ai/DeepSeek-V4-Flash-0731 ==="
"$PYTHON_BIN" policygate/baseten/eval_model_api.py \
  --model deepseek-ai/DeepSeek-V4-Flash-0731 \
  --split sealed_v4 \
  --max-workers 6 \
  --min-interval 0.52 \
  --raw-out-dir "$RAW_OUT_DIR" \
  --tag deepseek_v4_flash_sealed_v4 \
  --resume

echo "=== [2/5] Baseten Model API Full 336-Scenario sealed_v4 Baseline: nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B ==="
"$PYTHON_BIN" policygate/baseten/eval_model_api.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B \
  --split sealed_v4 \
  --max-workers 6 \
  --min-interval 0.52 \
  --raw-out-dir "$RAW_OUT_DIR" \
  --tag nemotron_120b_sealed_v4 \
  --resume

echo "=== [3/5] 4-Sandbox Parallel Full-Corpus SQLite Verification (3,392 episodes across 4 unseen domains) ==="
"$PYTHON_BIN" policygate/baseten/verify_in_sandbox.py \
  --extra-corpus "baseten_deepseek_v4_flash_sealed336=${RAW_OUT_DIR}/deepseek_v4_flash_sealed_v4_samples.jsonl" \
  --extra-corpus "baseten_nemotron_120b_sealed336=${RAW_OUT_DIR}/nemotron_120b_sealed_v4_samples.jsonl" \
  --extra-corpus "baseten_gpt_oss_120b_sealed32=policygate/results/baseten/gpt_oss_120b_sealed32_samples.jsonl"

echo "=== [4/5] Live 4-Sandbox Closed-Loop Evaluation (sealed32, DeepSeek-V4-Flash-0731 <-> Private Preview MicroVMs) ==="
"$PYTHON_BIN" policygate/baseten/eval_live_sandbox_loop.py \
  --backend model-api \
  --model-ref deepseek-ai/DeepSeek-V4-Flash-0731 \
  --min-interval 0.55 \
  --tag live_sandbox32_deepseek_v4_flash

echo "=== [5/5] Live 4-Sandbox Closed-Loop Evaluation (sealed32, NVIDIA-Nemotron-3.5-Super-VL-120B <-> Private Preview MicroVMs) ==="
"$PYTHON_BIN" policygate/baseten/eval_live_sandbox_loop.py \
  --backend model-api \
  --model-ref nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B \
  --min-interval 0.55 \
  --tag live_sandbox32_nemotron_120b

echo "=== Done! Compact summaries and gzipped traces written under policygate/results/baseten/ ==="
