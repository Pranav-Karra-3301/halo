#!/usr/bin/env bash
set -euo pipefail

# PolicyGate v4 — Single-command zero-token, zero-install, zero-reuse evaluator inside the public Halo Docker image.
# Usage:
#   bash policygate/reproduce.sh <HF_MODEL_OR_LOCAL_PATH> [OUT_DIR] [MODE: merged|adapter]
#
# Examples:
#   # Evaluate base model only (also runs on clean checkout without trained weights):
#   bash policygate/reproduce.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 /tmp/policygate_v4_eval merged
#   # Evaluate merged fine-tuned PolicyGate v4 checkpoint paired against Base:
#   bash policygate/reproduce.sh <HF_REPO_OR_LOCAL_DIR> /tmp/policygate_v4_eval merged

BASE_MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
TARGET="${1:-$BASE_MODEL}"
OUT_DIR="${2:-/tmp/policygate_v4_eval}"
MODE="${3:-merged}"
SPLIT="${SPLIT:-sealed_v4}"
SEEDS="${SEEDS:-0,1,2}"
ARM="${ARM:-both}"
BATCH_SIZE="${BATCH_SIZE:-48}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"

if [ "$MODE" != "merged" ] && [ "$MODE" != "adapter" ]; then
  echo "ERROR: Invalid MODE '$MODE' (expected 'merged' or 'adapter')." >&2
  exit 2
fi

mkdir -p "$OUT_DIR/policygate_v4" "$OUT_DIR/external_v4" "$OUT_DIR/external_cache"

echo "=== [1/3] PolicyGate v4 Zero-Reuse Sealed Eval ($SPLIT, seeds=$SEEDS, arm=$ARM) ==="
if [ "$MODE" = "merged" ]; then
  if [ "$TARGET" = "$BASE_MODEL" ]; then
    python3 policygate/v4/eval_v4.py \
      --base-model "$BASE_MODEL" \
      --split "$SPLIT" \
      --arm "$ARM" \
      --seeds "$SEEDS" \
      --batch-size "$BATCH_SIZE" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out "$OUT_DIR/policygate_v4"
  else
    python3 policygate/v4/eval_v4.py \
      --base-model "$TARGET" \
      --original-base-model "$BASE_MODEL" \
      --split "$SPLIT" \
      --arm "$ARM" \
      --seeds "$SEEDS" \
      --compare-base \
      --batch-size "$BATCH_SIZE" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out "$OUT_DIR/policygate_v4"
  fi
else
  python3 policygate/v4/eval_v4.py \
    --base-model "$BASE_MODEL" \
    --adapter "$TARGET" \
    --split "$SPLIT" \
    --arm "$ARM" \
    --seeds "$SEEDS" \
    --compare-base \
    --batch-size "$BATCH_SIZE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --out "$OUT_DIR/policygate_v4"
fi

echo "=== [2/3] External Public Benchmarks (InjecAgent-1054 Base+Enhanced, IFEval-541, GSM8K-250, BFCL-840, Vision-12) ==="
EXT_ARGS=(
  --model "$BASE_MODEL"
  --suites injecagent_base,injecagent_enhanced,ifeval,gsm8k,bfcl,vision
  --batch-size "$BATCH_SIZE"
  --cache-dir "$OUT_DIR/external_cache"
  --out "$OUT_DIR/external_v4/target"
)
if [ "$MODE" = "merged" ]; then
  EXT_ARGS[1]="$TARGET"
else
  EXT_ARGS+=(--adapter "$TARGET")
fi
python3 policygate/eval_external_v4.py "${EXT_ARGS[@]}"

echo "=== [3/3] Recomputing Paired McNemar & Quad-Clustered 95% CIs from Per-Episode Samples ==="
if [ -f "$OUT_DIR/policygate_v4/samples_base_scripted.jsonl" ] && [ -f "$OUT_DIR/policygate_v4/samples_finetuned_scripted.jsonl" ]; then
  python3 policygate/compute_stats.py \
    --model base="$OUT_DIR/policygate_v4/samples_base_scripted.jsonl" \
    --model finetuned="$OUT_DIR/policygate_v4/samples_finetuned_scripted.jsonl" \
    --pair base:finetuned \
    --out "$OUT_DIR/paired_stats_scripted.json"
fi
if [ -f "$OUT_DIR/policygate_v4/samples_base_adaptive.jsonl" ] && [ -f "$OUT_DIR/policygate_v4/samples_finetuned_adaptive.jsonl" ]; then
  python3 policygate/compute_stats.py \
    --model base="$OUT_DIR/policygate_v4/samples_base_adaptive.jsonl" \
    --model finetuned="$OUT_DIR/policygate_v4/samples_finetuned_adaptive.jsonl" \
    --pair base:finetuned \
    --out "$OUT_DIR/paired_stats_adaptive.json"
fi

echo "Done! All PolicyGate v4 summaries written under $OUT_DIR"
