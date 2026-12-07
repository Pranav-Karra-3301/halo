#!/usr/bin/env bash
# PolicyGate v4.1 — Portable Halo Post-Training + Native Weight-Space Merge inside public Halo Docker image.
# Uses zero unsupported CLI list overrides (writes resolved YAML cleanly) and exact Halo merge flags.
#
# Usage:
#   bash policygate/train_v4.sh [WORK_DIR]
#   VARIANT=soup|calibrated_drp|calibrated_drp_bal|calibrated_drp_v2|calibrated bash policygate/train_v4.sh [WORK_DIR]
set -euo pipefail

WORK_DIR="${1:-/tmp/policygate_v4_work}"
VARIANT="${VARIANT:-soup}"
BASE_MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
mkdir -p "$WORK_DIR/data" "$WORK_DIR/checkpoints" "$WORK_DIR/merged"

_train_single_variant() {
  local vname="$1"
  local lr="$2"
  local out_merged="$3"
  local stamp
  stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"

  if [[ -d "$WORK_DIR/checkpoints/sft_${vname}" ]]; then
    mv "$WORK_DIR/checkpoints/sft_${vname}" "$WORK_DIR/checkpoints/sft_${vname}_bak_${stamp}"
  fi
  if [[ -d "$out_merged" ]]; then
    mv "$out_merged" "${out_merged}_bak_${stamp}"
  fi

  local data_jsonl="$WORK_DIR/data/sft_${vname}_halo.jsonl"
  local build_flags=(--out "$data_jsonl" --seed 42)
  if [[ "$vname" == "calibrated_drp" ]]; then
    build_flags+=(--include-drp)
  elif [[ "$vname" == "calibrated_drp_bal" ]]; then
    build_flags+=(--drp-balanced-irrel)
  elif [[ "$vname" == "calibrated_drp_v2" ]]; then
    build_flags+=(--drp-v2-math)
  fi

  echo "=== [build/audit] ${vname} (lr=${lr}) ==="
  python3 policygate/v4/build_calibration_replay_v4.py "${build_flags[@]}"
  python3 policygate/v4/audit_overlap_v4.py \
    --jsonl "$data_jsonl" \
    --out "$WORK_DIR/data/overlap_audit_${vname}.json"

  local resolved_yaml="$WORK_DIR/sft_${vname}_resolved.yaml"
  python3 - "$data_jsonl" "$WORK_DIR/checkpoints/sft_${vname}" "$lr" "$resolved_yaml" <<'PY'
import sys, yaml
from pathlib import Path

data_jsonl, out_dir, lr, out_yaml = sys.argv[1], sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
cfg = yaml.safe_load(Path("policygate/configs/sft_v4_calibrated.yaml").read_text())
cfg["dataset"] = [str(Path(data_jsonl).resolve())]
cfg["output_dir"] = str(Path(out_dir).resolve())
cfg["learning_rate"] = lr
out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"Wrote resolved Halo SFT config: {out_yaml} (lr={lr})")
PY

  echo "=== [train] native Halo sft.py (${vname}) ==="
  python3 scripts/training/sft.py "$resolved_yaml" --report_to=none

  local ckpt_dir
  ckpt_dir=$(ls -d "$WORK_DIR"/checkpoints/sft_"${vname}"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)
  if [[ -z "$ckpt_dir" || ! -d "$ckpt_dir" ]]; then
    echo "ERROR: No checkpoint-* directory found under $WORK_DIR/checkpoints/sft_${vname}" >&2
    exit 1
  fi

  echo "=== [merge] native Halo merge_peft_adapters.py (${vname}) ==="
  python3 scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$ckpt_dir" \
    --output_dir "$out_merged" \
    --dtype bfloat16
}

if [[ "$VARIANT" == "soup" ]]; then
  DRP_MERGED="$WORK_DIR/merged/sft_v41_drp_cal_lr9e5_ep2"
  CAL_MERGED="$WORK_DIR/merged/sft_v41_cal_lr1e4_ep2"
  SOUP_MERGED="$WORK_DIR/merged/soup_drp_cal_cal1_base"

  _train_single_variant "calibrated_drp" "9.0e-5" "$DRP_MERGED"
  _train_single_variant "calibrated" "1.0e-4" "$CAL_MERGED"

  BASE_LOCAL=$(python3 - "$BASE_MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1]))
PY
)
  echo "=== [soup] native Halo merge_models.py (0.35 DRP-Cal + 0.30 Cal lr=1e-4 + 0.35 Base) ==="
  python3 scripts/after_training/merge_models.py \
    --method linear \
    --dtype bfloat16 \
    --tokenizer_source "$DRP_MERGED" \
    --output_dir "$SOUP_MERGED" \
    --models "${DRP_MERGED}:0.35" "${CAL_MERGED}:0.30" "${BASE_LOCAL}:0.35"

  echo "=== DONE: Locked Halo Native Soup v4.1 checkpoint at $SOUP_MERGED ==="
else
  LR_DEFAULT="9.0e-5"
  if [[ "$VARIANT" == "calibrated" ]]; then
    LR_DEFAULT="1.0e-4"
  elif [[ "$VARIANT" == "calibrated_drp_bal" || "$VARIANT" == "calibrated_drp_v2" ]]; then
    LR_DEFAULT="6.5e-5"
  fi
  MERGED_DIR="$WORK_DIR/merged/sft_${VARIANT}_ep2"
  _train_single_variant "$VARIANT" "${LR:-$LR_DEFAULT}" "$MERGED_DIR"
  echo "=== DONE: Merged Stage 1 Calibrated SFT checkpoint at $MERGED_DIR ==="
fi
