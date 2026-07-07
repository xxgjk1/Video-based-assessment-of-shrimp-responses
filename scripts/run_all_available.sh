#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"

echo "==> Running proposed 3D CNN + BiLSTM model"
python -u src/5.py

echo "All currently wired experiments finished."
