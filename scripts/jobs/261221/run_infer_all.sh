#!/usr/bin/env bash
# Run both backbones in order: binary -> regression -> three-class.
# Each job uses seeds 2026-2030; a failed queue does not stop later queues.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
REPO_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)" || exit 1
cd "$REPO_DIR" || exit 1

failures=()

for task in two-class regression three-class; do
  case "$task" in
    two-class) suffix="" ;;
    regression) suffix="_regression" ;;
    three-class) suffix="_three_class" ;;
  esac

  for model in resnet50 retfound; do
    queue_file="$SCRIPT_DIR/infer/${model}${suffix}_jobs.txt"
    log_dir="/DaTa/ljc_data/infer/261221/$task/$model/logs"
    printf '\nStarting %s/%s; logs: %s\n' "$task" "$model" "$log_dir"

    if python -u "$REPO_DIR/scripts/infer/schedule_infer.py" "$queue_file" \
      --max-processes-per-gpu 1 \
      --log-dir "$log_dir"; then
      printf 'Finished %s/%s: OK\n' "$task" "$model"
    else
      result=$?
      failures+=("$task/$model (exit=$result)")
      printf 'Failed %s/%s (exit=%s); continuing.\n' "$task" "$model" "$result" >&2
    fi
  done
done

if ((${#failures[@]})); then
  printf '\nAll queues attempted. Failed queues:\n' >&2
  printf '  %s\n' "${failures[@]}" >&2
  exit 1
fi

printf '\nAll six inference queues completed successfully.\n'
