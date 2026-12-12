#!/usr/bin/env bash
set -euo pipefail

# Deploy PolicyGate v4.1 (locked HF revision 8ff309cd) to Baseten Dedicated Serving (Truss)
# with BDN weights, vLLM 0.32.0, H100MIG (40 GiB VRAM, $0.0625/min), and scale-to-zero (120s idle).
# Requires authenticated `baseten` CLI (`baseten auth login` or BASETEN_API_KEY).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${SCRIPT_DIR}/truss/config.yaml}"
INSTANCE_TYPE="${INSTANCE_TYPE:-H100MIG}"
MIN_REPLICA="${MIN_REPLICA:-0}"
MAX_REPLICA="${MAX_REPLICA:-1}"
SCALE_DOWN_DELAY="${SCALE_DOWN_DELAY:-120}"
ENVIRONMENT="${ENVIRONMENT:-production}"

exec baseten model push \
  --file "$CONFIG_PATH" \
  --environment "$ENVIRONMENT" \
  --instance-type "$INSTANCE_TYPE" \
  --min-replica "$MIN_REPLICA" \
  --max-replica "$MAX_REPLICA" \
  --scale-down-delay "$SCALE_DOWN_DELAY" \
  --labels '{"project":"policygate-v41","track":"ft-mistral","partner":"baseten"}' \
  --tail \
  --wait \
  --output json
