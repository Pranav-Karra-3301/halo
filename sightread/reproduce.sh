#!/usr/bin/env bash
# Self-contained judge reproduction script for SightRead-Glimmer (ft-meta).
# Runs on stock public.ecr.aws/whitecircle/halo:blackwell-1.3.1 (zero pip install, zero tokens, zero /vol_runs).
#
# Usage:
#   bash sightread/reproduce.sh [TARGET_ADAPTER_OR_MODEL] [OUT_DIR] [MODE: adapter|merged]
#
# Examples:
#   bash sightread/reproduce.sh pranavkarra/sightread-glimmer-30b-lora            # Paired Base vs LoRA adapter
#   bash sightread/reproduce.sh meta-models/Muse-Glimmer-30B                      # Base-only check
#   bash sightread/reproduce.sh /path/to/checkpoint-683 /tmp/out adapter          # Local adapter paired check
#   bash sightread/reproduce.sh /path/to/merged_bf16 /tmp/out merged              # Local merged BF16 paired check
set -euo pipefail

CALLER_PWD="$(pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"

TARGET="${1:-meta-models/Muse-Glimmer-30B}"
OUT_DIR="${2:-$(mktemp -d /tmp/sightread_repro_XXXXXX)}"
MODE="${3:-adapter}"
BASE_MODEL="${BASE_MODEL:-meta-models/Muse-Glimmer-30B}"
BASE_REVISION="${BASE_REVISION:-1297fd7dfeac4598948a5d15886968435c81c2b7}"
TARGET_REVISION="${TARGET_REVISION:-}"
SEED="${SEED:-42}"
TEMPERATURE="${TEMPERATURE:-0.0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1536}"
SAMPLE_IDS="${SAMPLE_IDS:-${SCRIPT_DIR}/reproduce_32_ids.json}"

# Resolve caller-relative local paths BEFORE changing to REPO_ROOT so invocation works from any cwd
if [[ "${OUT_DIR}" != /* ]]; then
  OUT_DIR="${CALLER_PWD}/${OUT_DIR}"
fi
if [[ "${TARGET}" != /* && -e "${CALLER_PWD}/${TARGET}" ]]; then
  TARGET="$(cd "${CALLER_PWD}" && cd "$(dirname "${TARGET}")" && pwd)/$(basename "${TARGET}")"
fi
if [[ "${SAMPLE_IDS}" != /* && -e "${CALLER_PWD}/${SAMPLE_IDS}" ]]; then
  SAMPLE_IDS="$(cd "${CALLER_PWD}" && cd "$(dirname "${SAMPLE_IDS}")" && pwd)/$(basename "${SAMPLE_IDS}")"
fi

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${OUT_DIR}"
echo "[reproduce] CWD=$(pwd) | OUT_DIR=${OUT_DIR} | BASE=${BASE_MODEL}@${BASE_REVISION} | TARGET=${TARGET} | MODE=${MODE} | SEED=${SEED} | TEMP=${TEMPERATURE}"

# 1. Always evaluate Strongest Base (fewshot_3_image_lmx with 3 real pinned Hub train exemplars, fresh — NO cache reuse!)
python -m sightread.eval_omr \
  --model "${BASE_MODEL}" \
  --base-revision "${BASE_REVISION}" \
  --eval-dataset zzsi/olimpic \
  --split test \
  --filter-source scanned \
  --sample-ids-file "${SAMPLE_IDS}" \
  --prompt-mode fewshot_3_image_lmx \
  --force-user-channel always \
  --batch-size "${BATCH_SIZE}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --temperature "${TEMPERATURE}" \
  --seed "${SEED}" \
  --out-json "${OUT_DIR}/base_32.json"

# 2. If TARGET differs from BASE_MODEL, evaluate Tuned SightRead-Glimmer on the exact same 32 unflagged blind scans!
if [[ "${TARGET}" != "${BASE_MODEL}" ]]; then
  if [[ "${MODE}" == "merged" ]]; then
    python -m sightread.eval_omr \
      --model "${TARGET}" \
      --base-revision "${TARGET_REVISION}" \
      --eval-dataset zzsi/olimpic \
      --split test \
      --filter-source scanned \
      --sample-ids-file "${SAMPLE_IDS}" \
      --prompt-mode zero_shot_lmx \
      --force-user-channel always \
      --batch-size "${BATCH_SIZE}" \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --temperature "${TEMPERATURE}" \
      --seed "${SEED}" \
      --out-json "${OUT_DIR}/tuned_32.json"
  else
    python -m sightread.eval_omr \
      --model "${BASE_MODEL}" \
      --base-revision "${BASE_REVISION}" \
      --adapter "${TARGET}" \
      --merge-adapter \
      --eval-dataset zzsi/olimpic \
      --split test \
      --filter-source scanned \
      --sample-ids-file "${SAMPLE_IDS}" \
      --prompt-mode zero_shot_lmx \
      --force-user-channel always \
      --batch-size "${BATCH_SIZE}" \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --temperature "${TEMPERATURE}" \
      --seed "${SEED}" \
      --out-json "${OUT_DIR}/tuned_32.json"
  fi

  python - "${OUT_DIR}/base_32.json" "${OUT_DIR}/tuned_32.json" "${OUT_DIR}/paired_summary.json" "${SEED}" <<'PY'
import json, sys
from pathlib import Path
from sightread.verifier import paired_bootstrap_score_clustered_ci

b_path, t_path, out_path, seed = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
b_sum = json.loads(b_path.read_text(encoding="utf-8"))
t_sum = json.loads(t_path.read_text(encoding="utf-8"))
b_rows = [json.loads(ln) for ln in (b_path.parent / b_sum["predictions_jsonl"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
t_rows = [json.loads(ln) for ln in (t_path.parent / t_sum["predictions_jsonl"]).read_text(encoding="utf-8").splitlines() if ln.strip()]

paired = {
    "schema": "sightread_reproduce_32_paired_v1",
    "n_evaluated": t_sum["n_evaluated"],
    "seed": seed,
    "base_wall_seconds": b_sum["total_wall_seconds"],
    "tuned_wall_seconds": t_sum["total_wall_seconds"],
    "total_wall_seconds": round(b_sum["total_wall_seconds"] + t_sum["total_wall_seconds"], 2),
    "base_metrics": b_sum["metrics"],
    "tuned_metrics": t_sum["metrics"],
    "paired_delta_ci95_score_clustered": {
        "note_event_f1": paired_bootstrap_score_clustered_ci(b_rows, t_rows, "note_event_f1", seed=seed),
        "bar_note_event_f1": paired_bootstrap_score_clustered_ci(b_rows, t_rows, "bar_note_event_f1", seed=seed),
        "pitch_only_f1": paired_bootstrap_score_clustered_ci(b_rows, t_rows, "pitch_only_f1", seed=seed),
        "ser": paired_bootstrap_score_clustered_ci(b_rows, t_rows, "ser", seed=seed),
    },
}
out_path.write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
print(json.dumps(paired, indent=2))
PY
fi
