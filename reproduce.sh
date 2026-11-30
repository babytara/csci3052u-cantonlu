#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=$(command -v python || command -v python3) || {
    echo "Error: python not found. Install Python 3 and the packages in requirements.txt."
    exit 1
}

"$PY" -m src.compare
echo "Done. Outputs are in the results/ folder."