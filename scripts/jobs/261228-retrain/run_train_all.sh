#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."
exec "${PYTHON:-python}" -u scripts/schedule_train.py "$SCRIPT_DIR/train/jobs.txt" \
  --max-processes-per-gpu 1 \
  --log-dir /DaTa/ljc_data/train/261228-retrain/logs
