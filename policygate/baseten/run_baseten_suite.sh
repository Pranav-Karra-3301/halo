#!/usr/bin/env bash
set -euo pipefail

# Reproducible Baseten Model API + Baseten Sandbox verification suite for PolicyGate v4.1 ($0 Modal GPU).
# Requires authenticated `baseten` CLI (`baseten auth login` or BASETEN_API_KEY).

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
MODEL="${BASETEN_MODEL:-openai/gpt-oss-120b}"

echo "=== [1/2] Baseten Model API Frontier Baseline (32 stratified sealed_v4 scenarios, model=$MODEL) ==="
"$PYTHON_BIN" policygate/baseten/eval_model_api.py --model "$MODEL" --max-workers 2

echo "=== [2/2] Isolated Baseten Sandbox SQLite Verifier & 15/15 Mutant-Kill Audit ==="
"$PYTHON_BIN" policygate/baseten/verify_in_sandbox.py

echo "=== Done! Artifacts written under policygate/results/baseten/ ==="
