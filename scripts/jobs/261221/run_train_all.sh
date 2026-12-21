#!/usr/bin/env bash
# Run both backbones in order: binary -> regression -> three-class.
# A failed scheduler does not prevent the remaining queues from running.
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
    queue_file="$SCRIPT_DIR/train/${model}${suffix}_jobs.txt"
    log_dir="/DaTa/ljc_data/train/261221/$task/$model/logs"
    printf '\nStarting %s/%s; logs: %s\n' "$task" "$model" "$log_dir"

    if python -u "$REPO_DIR/scripts/schedule_train.py" "$queue_file" \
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

printf '\nAll six training queues completed successfully.\n'
