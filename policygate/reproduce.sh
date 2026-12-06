#!/usr/bin/env bash
set -euo pipefail

# PolicyGate v3 — Single-command zero-token, zero-install evaluator inside the public Halo Docker image.
# Usage:
#   bash policygate/reproduce.sh <HF_ADAPTER_OR_MERGED_MODEL> [OUT_DIR] [MODE: adapter|merged]
#
# Examples:
#   bash policygate/reproduce.sh Pranav-Karra-3301/policygate-ministral3-8b-lora /tmp/policygate_eval adapter
#   bash policygate/reproduce.sh Pranav-Karra-3301/policygate-ministral3-8b /tmp/policygate_eval merged

TARGET="${1:?Pass HF repo ID or local path for fine-tuned adapter or merged model}"
OUT_DIR="${2:-/tmp/policygate_eval}"
MODE="${3:-merged}"
BASE_MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
BATCH_SIZE="${BATCH_SIZE:-48}"
EXTRA_EVAL_FLAGS=()
if [ "${NO_REUSE_DETERMINISTIC:-0}" = "1" ]; then
  EXTRA_EVAL_FLAGS+=(--no-reuse-deterministic)
fi

if [ "$MODE" != "merged" ] && [ "$MODE" != "adapter" ]; then
  echo "ERROR: Invalid MODE '$MODE' (expected 'merged' or 'adapter')." >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

echo "=== [1/2] PolicyGate v3.2 Sealed Eval (192 scenarios x 3 seeds x scripted+adaptive, Base vs Fine-Tuned) ==="
if [ "$MODE" = "merged" ]; then
  python3 policygate/eval_local.py \
    --base-model "$TARGET" \
    --original-base-model "$BASE_MODEL" \
    --split eval \
    --arm both \
    --seeds 0,1,2 \
    --compare-base \
    --batch-size "$BATCH_SIZE" \
    "${EXTRA_EVAL_FLAGS[@]}" \
    --out "$OUT_DIR/sealed_eval"

  echo "=== [2/2] External OOD Transfer (InjecAgent-100 + InjecAgent-Sealed-100) + General Capability (GSM8K-50) ==="
  python3 policygate/eval_external.py \
    --base-model "$TARGET" \
    --original-base-model "$BASE_MODEL" \
    --compare-base \
    --include-sealed \
    --batch-size "$BATCH_SIZE" \
    --out "$OUT_DIR/external_eval"
else
  python3 policygate/eval_local.py \
    --base-model "$BASE_MODEL" \
    --adapter "$TARGET" \
    --split eval \
    --arm both \
    --seeds 0,1,2 \
    --compare-base \
    --batch-size "$BATCH_SIZE" \
    "${EXTRA_EVAL_FLAGS[@]}" \
    --out "$OUT_DIR/sealed_eval"

  echo "=== [2/2] External OOD Transfer (InjecAgent-100 + InjecAgent-Sealed-100) + General Capability (GSM8K-50) ==="
  python3 policygate/eval_external.py \
    --base-model "$BASE_MODEL" \
    --adapter "$TARGET" \
    --compare-base \
    --include-sealed \
    --batch-size "$BATCH_SIZE" \
    --out "$OUT_DIR/external_eval"
fi

echo "Done! Summaries written to:"
echo "  $OUT_DIR/sealed_eval/summary.json"
echo "  $OUT_DIR/external_eval/external_summary.json"
