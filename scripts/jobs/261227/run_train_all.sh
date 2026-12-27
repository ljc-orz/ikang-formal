#!/usr/bin/env bash
# Run one model at a time. Each model queue has six jobs, keeping up to four
# GPUs occupied while allowing finished jobs to be replaced from the same model.
# A failed queue does not prevent the next model queue from starting.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
REPO_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)" || exit 1
cd "$REPO_DIR" || exit 1
PYTHON="${PYTHON:-python}"
failures=()

for model in resnet50 retfound; do
  queue_file="$SCRIPT_DIR/train/${model}_jobs.txt"
  log_dir="/DaTa/ljc_data/train/261227/logs/$model"
  printf '\nStarting %s training queue; logs: %s\n' "$model" "$log_dir"
  if "$PYTHON" -u "$REPO_DIR/scripts/schedule_train.py" "$queue_file" \
    --max-processes-per-gpu 1 --log-dir "$log_dir"; then
    printf 'Finished %s: OK\n' "$model"
  else
    result=$?
    failures+=("$model (exit=$result)")
    printf 'Failed %s (exit=%s); continuing.\n' "$model" "$result" >&2
  fi
done

if ((${#failures[@]})); then
  printf '\nAll model queues attempted. Failed queues:\n' >&2
  printf '  %s\n' "${failures[@]}" >&2
  exit 1
fi
printf '\nBoth model training queues completed successfully.\n'
