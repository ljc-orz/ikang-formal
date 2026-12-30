#!/usr/bin/env bash
# The combined queue lists all ResNet50 jobs before all RETFound jobs.
# The scheduler fills all visible GPUs while preserving that queue order.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
REPO_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)" || exit 1
cd "$REPO_DIR" || exit 1
PYTHON="${PYTHON:-python}"
LOG_DIR="${LOG_DIR:-/DaTa/ljc_data/train/261229/logs}"

"$PYTHON" -u "$REPO_DIR/scripts/schedule_train.py" \
  "$SCRIPT_DIR/train/jobs.txt" \
  --max-processes-per-gpu 1 \
  --log-dir "$LOG_DIR"
