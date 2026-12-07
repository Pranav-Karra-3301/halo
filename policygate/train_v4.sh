#!/usr/bin/env bash
# PolicyGate v4.1 — Portable Stage 1 Calibrated SFT + Adapter Merge inside public Halo Docker image.
# Uses zero unsupported CLI list overrides (writes resolved YAML cleanly) and exact Halo merge flags.
#
# Usage:
#   bash policygate/train_v4.sh [WORK_DIR]
set -euo pipefail

WORK_DIR="${1:-/tmp/policygate_v4_work}"
mkdir -p "$WORK_DIR/data" "$WORK_DIR/checkpoints" "$WORK_DIR/merged"

# Guard against stale checkpoint/merge reuse when re-running in a persistent directory
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
if [[ -d "$WORK_DIR/checkpoints/sft_v4_calibrated" ]]; then
  mv "$WORK_DIR/checkpoints/sft_v4_calibrated" "$WORK_DIR/checkpoints/sft_v4_calibrated_bak_${STAMP}"
fi
if [[ -d "$WORK_DIR/merged/sft_v4_calibrated_ep2" ]]; then
  mv "$WORK_DIR/merged/sft_v4_calibrated_ep2" "$WORK_DIR/merged/sft_v4_calibrated_ep2_bak_${STAMP}"
fi

echo "=== [1/4] Build & audit Clean v4.1 DRP-Augmented Calibrated SFT dataset (VARIANT=${VARIANT:-calibrated_drp}) ==="
BUILD_FLAGS=(--out "$WORK_DIR/data/sft_v4_calibrated_halo.jsonl" --seed 42)
VARIANT="${VARIANT:-calibrated_drp}"
if [[ "$VARIANT" == "calibrated_drp" ]]; then
  BUILD_FLAGS+=(--include-drp)
elif [[ "$VARIANT" == "calibrated_drp_bal" ]]; then
  BUILD_FLAGS+=(--drp-balanced-irrel)
fi
python3 policygate/v4/build_calibration_replay_v4.py "${BUILD_FLAGS[@]}"
python3 policygate/v4/audit_overlap_v4.py \
  --jsonl "$WORK_DIR/data/sft_v4_calibrated_halo.jsonl" \
  --out "$WORK_DIR/data/overlap_audit_calibrated.json"

echo "=== [2/4] Write resolved Halo SFT YAML under $WORK_DIR ==="
RESOLVED_YAML="$WORK_DIR/sft_v4_calibrated_resolved.yaml"
python3 - "$WORK_DIR" "$RESOLVED_YAML" <<'PY'
import sys, yaml
from pathlib import Path

work = Path(sys.argv[1]).resolve()
out_yaml = Path(sys.argv[2])
cfg = yaml.safe_load(Path("policygate/configs/sft_v4_calibrated.yaml").read_text())
cfg["dataset"] = [str(work / "data" / "sft_v4_calibrated_halo.jsonl")]
cfg["output_dir"] = str(work / "checkpoints" / "sft_v4_calibrated")
out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"Wrote resolved Halo SFT config: {out_yaml}")
PY

echo "=== [3/4] Train Stage 1 Calibrated SFT with native Halo ==="
python3 scripts/training/sft.py "$RESOLVED_YAML" --report_to=none

echo "=== [4/4] Discover final checkpoint & merge LoRA adapter ==="
CKPT_DIR=$(ls -d "$WORK_DIR"/checkpoints/sft_v4_calibrated/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)
if [[ -z "$CKPT_DIR" || ! -d "$CKPT_DIR" ]]; then
  echo "ERROR: No checkpoint-* directory found under $WORK_DIR/checkpoints/sft_v4_calibrated" >&2
  exit 1
fi
MERGED_DIR="$WORK_DIR/merged/sft_v4_calibrated_ep2"
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$CKPT_DIR" \
  --output_dir "$MERGED_DIR" \
  --dtype bfloat16

echo "=== DONE: Merged Stage 1 Calibrated SFT checkpoint at $MERGED_DIR ==="
