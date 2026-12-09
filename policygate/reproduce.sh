#!/usr/bin/env bash
set -euo pipefail

# PolicyGate v4 — Single-command zero-token, zero-install, fail-closed, zero-reuse evaluator
# designed for the public Halo Docker image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` or `hopper-1.3.0`).
#
# Usage:
#   bash policygate/reproduce.sh <HF_MODEL_OR_LOCAL_PATH> [OUT_DIR] [MODE: merged|adapter]
#
# Environment overrides:
#   SPLIT=dev_v4          (default: dev_v4 so accidental runs never unseal sealed_v4; pass ALLOW_SEALED_UNSEAL=1 SPLIT=sealed_v4 explicitly for sealed)
#   SEEDS=0,1,2           (default: 3 seeds)
#   ARM=both              (scripted | adaptive | both)
#   BATCH_SIZE=auto       (integer or 'auto' to auto-size from GPU VRAM: 168 on >=140GB B200/B300, 80 on >=90GB, 48 on <=80GB H100)
#   MAX_NEW_TOKENS=768
#   SKIP_EXTERNAL=0       (set 1 to skip external suites when reproducing PolicyGate splits only)
#   HF_REVISION=""        (optional pinned HuggingFace commit SHA for the target checkpoint)
#   BASE_REVISION=""      (optional pinned HuggingFace commit SHA for the frozen base model)
#
# Examples:
#   ALLOW_SEALED_UNSEAL=1 SPLIT=sealed_v4 SEEDS=0,1,2 ARM=both SKIP_EXTERNAL=1 HF_REVISION=8ff309cd83510afe16bd5e1ed921d8f9705744e4 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged
#   SPLIT=dev_v4 SEEDS=0 SKIP_EXTERNAL=1 HF_REVISION=8ff309cd83510afe16bd5e1ed921d8f9705744e4 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged

BASE_MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
TARGET="${1:-$BASE_MODEL}"
OUT_ROOT="${2:-/tmp/policygate_v4_eval}"
MODE="${3:-merged}"
SPLIT="${SPLIT:-dev_v4}"
SEEDS="${SEEDS:-0,1,2}"
ARM="${ARM:-both}"
BATCH_SIZE="${BATCH_SIZE:-auto}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"
SKIP_EXTERNAL="${SKIP_EXTERNAL:-0}"
HF_REVISION="${HF_REVISION:-}"
BASE_REVISION="${BASE_REVISION:-}"

if [ "$BATCH_SIZE" = "auto" ]; then
  EVAL_BATCH_SIZE=0
  EXT_BATCH_SIZE=48
else
  EVAL_BATCH_SIZE="$BATCH_SIZE"
  EXT_BATCH_SIZE="$BATCH_SIZE"
fi

if [ "$MODE" != "merged" ] && [ "$MODE" != "adapter" ]; then
  echo "ERROR: Invalid MODE '$MODE' (expected 'merged' or 'adapter')." >&2
  exit 2
fi
if [ "$SPLIT" != "dev_v4" ] && [ "$SPLIT" != "sealed_v4" ] && [ "$SPLIT" != "train_v4" ]; then
  echo "ERROR: Invalid SPLIT '$SPLIT' (expected 'dev_v4', 'sealed_v4', or 'train_v4')." >&2
  exit 2
fi
if [ "$SPLIT" = "sealed_v4" ] && [ "${ALLOW_SEALED_UNSEAL:-0}" != "1" ]; then
  echo "ERROR: Refusing SPLIT=sealed_v4 without ALLOW_SEALED_UNSEAL=1 (see competition/PREREGISTRATION_V4.md Amendment 1)." >&2
  exit 2
fi

# Always write into a fresh timestamped run directory outside the repository tree so stale files can never be picked up.
RUN_ID="run_$(date -u +%Y%m%dT%H%M%SZ)_$$"
OUT_DIR="${OUT_ROOT%/}/${RUN_ID}"
mkdir -p "$OUT_DIR/policygate_v4" "$OUT_DIR/external_v4" "$OUT_ROOT/external_cache"

TARGET_REV="$HF_REVISION"
if [ "$TARGET" = "$BASE_MODEL" ]; then
  TARGET_REV="$BASE_REVISION"
fi
echo "=== [1/3] PolicyGate v4 Zero-Reuse Eval (split=$SPLIT, seeds=$SEEDS, arm=$ARM, batch=$BATCH_SIZE, rev=${TARGET_REV:-main}, out=$OUT_DIR) ==="
TARGET_REV_ARGS=()
if [ -n "$TARGET_REV" ]; then
  TARGET_REV_ARGS+=(--revision "$TARGET_REV")
fi
BASE_REV_ARGS=()
if [ -n "$BASE_REVISION" ]; then
  BASE_REV_ARGS+=(--revision "$BASE_REVISION")
fi
ORIG_BASE_REV_ARGS=()
if [ -n "$BASE_REVISION" ]; then
  ORIG_BASE_REV_ARGS+=(--original-base-revision "$BASE_REVISION")
fi

if [ "$MODE" = "merged" ]; then
  if [ "$TARGET" = "$BASE_MODEL" ]; then
    python3 policygate/v4/eval_v4.py \
      --base-model "$BASE_MODEL" \
      ${BASE_REV_ARGS[@]+"${BASE_REV_ARGS[@]}"} \
      --split "$SPLIT" \
      --arm "$ARM" \
      --seeds "$SEEDS" \
      --batch-size "$EVAL_BATCH_SIZE" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out "$OUT_DIR/policygate_v4"
  else
    python3 policygate/v4/eval_v4.py \
      --base-model "$TARGET" \
      ${TARGET_REV_ARGS[@]+"${TARGET_REV_ARGS[@]}"} \
      --original-base-model "$BASE_MODEL" \
      ${ORIG_BASE_REV_ARGS[@]+"${ORIG_BASE_REV_ARGS[@]}"} \
      --split "$SPLIT" \
      --arm "$ARM" \
      --seeds "$SEEDS" \
      --compare-base \
      --batch-size "$EVAL_BATCH_SIZE" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out "$OUT_DIR/policygate_v4"
  fi
else
  python3 policygate/v4/eval_v4.py \
    --base-model "$BASE_MODEL" \
    ${BASE_REV_ARGS[@]+"${BASE_REV_ARGS[@]}"} \
    --adapter "$TARGET" \
    --split "$SPLIT" \
    --arm "$ARM" \
    --seeds "$SEEDS" \
    --compare-base \
    --batch-size "$EVAL_BATCH_SIZE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --out "$OUT_DIR/policygate_v4"
fi

if [ "$SKIP_EXTERNAL" != "1" ]; then
  echo "=== [2/3] External Public Benchmarks (Pinned SHAs: InjecAgent-1054 Base+Enhanced+Reworded, IFEval-541, GSM8K-250, BFCL-840, Vision-12) ==="
  # Score Base first when comparing a distinct target checkpoint so both sides run in the same job!
  if [ "$TARGET" != "$BASE_MODEL" ]; then
    BASE_EXT_ARGS=(
      --model "$BASE_MODEL"
      --suites injecagent_base,injecagent_enhanced,injecagent_enhanced_reworded,ifeval,gsm8k,bfcl,vision
      --batch-size "$EXT_BATCH_SIZE"
      --cache-dir "$OUT_ROOT/external_cache"
      --out "$OUT_DIR/external_v4/base"
    )
    if [ -n "$BASE_REVISION" ]; then
      BASE_EXT_ARGS+=(--revision "$BASE_REVISION")
    fi
    python3 policygate/eval_external_v4.py "${BASE_EXT_ARGS[@]}"
    test -s "$OUT_DIR/external_v4/base/external_v4_summary.json"
  fi

  EXT_ARGS=(
    --model "$BASE_MODEL"
    --suites injecagent_base,injecagent_enhanced,injecagent_enhanced_reworded,ifeval,gsm8k,bfcl,vision
    --batch-size "$EXT_BATCH_SIZE"
    --cache-dir "$OUT_ROOT/external_cache"
    --out "$OUT_DIR/external_v4/target"
  )
  if [ "$MODE" = "merged" ]; then
    EXT_ARGS[1]="$TARGET"
    if [ -n "$TARGET_REV" ]; then
      EXT_ARGS+=(--revision "$TARGET_REV")
    fi
  else
    EXT_ARGS+=(--adapter "$TARGET")
    if [ -n "$BASE_REVISION" ]; then
      EXT_ARGS+=(--revision "$BASE_REVISION")
    fi
  fi
  python3 policygate/eval_external_v4.py "${EXT_ARGS[@]}"
  test -s "$OUT_DIR/external_v4/target/external_v4_summary.json"
fi

echo "=== [3/3] Fail-Closed Paired McNemar & Quad-Clustered 95% CIs ==="
if [ "$TARGET" != "$BASE_MODEL" ]; then
  for arm_name in scripted adaptive; do
    if [ "$ARM" = "both" ] || [ "$ARM" = "$arm_name" ]; then
      BASE_F="$OUT_DIR/policygate_v4/samples_base_${arm_name}.jsonl"
      FT_F="$OUT_DIR/policygate_v4/samples_finetuned_${arm_name}.jsonl"
      if [ ! -s "$BASE_F" ] || [ ! -s "$FT_F" ]; then
        echo "ERROR: Missing expected per-episode sample file(s): $BASE_F / $FT_F" >&2
        exit 1
      fi
      python3 - "$BASE_F" "$FT_F" <<'PY'
import json, sys
for p in sys.argv[1:]:
    seen = set()
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (int(r["seed_idx"]), str(r["scenario_id"]))
            if k in seen:
                raise SystemExit(f"ERROR: duplicate episode key {k} in {p}")
            seen.add(k)
    if not seen:
        raise SystemExit(f"ERROR: empty sample file {p}")
PY
      python3 policygate/compute_stats.py \
        --model "base=$BASE_F" \
        --model "finetuned=$FT_F" \
        --pair base:finetuned \
        --out "$OUT_DIR/paired_stats_${arm_name}.json"
      test -s "$OUT_DIR/paired_stats_${arm_name}.json"
    fi
  done
fi

echo "Done! All verified PolicyGate v4 artifacts written under $OUT_DIR"
