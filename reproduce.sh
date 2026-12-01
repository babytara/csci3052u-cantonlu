#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=$(command -v python || command -v python3) || {
    echo "Error: python not found."
    exit 1
}

"$PY" -m src.compare
"$PY" -m src.paired_comparison --baseline results/baseline_test_preds.jsonl --llm results/llm_test_preds.jsonl --split test
echo "Done. Outputs are in the results/ folder."