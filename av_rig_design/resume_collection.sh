#!/usr/bin/env bash
# Resume the existing three-task dataset; this does not start PM/PPO training.
set -eu

# Resolve source/configuration from this worktree, regardless of the caller's cwd.
EC518_WORKTREE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EC518_COLLECTION_PYTHON="${EC518_PYTHON:-$EC518_WORKTREE_ROOT/.venv/bin/python}"
EC518_COLLECTION_DATA="${EC518_DATASET_ROOT:-$EC518_WORKTREE_ROOT/datasets/ec518_multitask_20261115}"
EC518_COLLECTION_CARLA="${EC518_CARLA_ROOT:-$EC518_WORKTREE_ROOT/assets/carla/0.9.15}"
EC518_COLLECTION_LOG_ROOT="${EC518_LOG_ROOT:-$EC518_WORKTREE_ROOT/outputs}"
EC518_COLLECTION_CONFIG="$EC518_WORKTREE_ROOT/av_rig_design/configs/multitask_dataset.yaml"

# Refuse missing local assets before starting the managed server.
if [[ ! -x "$EC518_COLLECTION_PYTHON" ]]; then
  printf 'Python executable unavailable: %s\n' "$EC518_COLLECTION_PYTHON" >&2
  exit 1
fi
for EC518_REQUIRED_FILE in \
  "$EC518_COLLECTION_CONFIG" \
  "$EC518_COLLECTION_DATA/generation_config.json" \
  "$EC518_COLLECTION_DATA/train/manifest.json" \
  "$EC518_COLLECTION_DATA/val/manifest.json" \
  "$EC518_COLLECTION_DATA/test/manifest.json" \
  "$EC518_COLLECTION_DATA/reviews/train/review.json" \
  "$EC518_COLLECTION_CARLA/CarlaUE4.sh"; do
  if [[ ! -r "$EC518_REQUIRED_FILE" ]]; then
    printf 'Required collection file unavailable: %s\n' "$EC518_REQUIRED_FILE" >&2
    exit 1
  fi
done

# Each invocation keeps separate logs and the dataset's existing recovery budget.
cd -- "$EC518_WORKTREE_ROOT"
ulimit -c 0
mkdir -p -- "$EC518_COLLECTION_LOG_ROOT"
EC518_COLLECTION_LOGS="$EC518_COLLECTION_LOG_ROOT/ec518_collection_resume_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -- "$EC518_COLLECTION_LOGS"
if OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" "$EC518_COLLECTION_PYTHON" -B -u \
  "$EC518_WORKTREE_ROOT/av_rig_design/collect_dataset.py" "$EC518_COLLECTION_CONFIG" \
  --output "$EC518_COLLECTION_DATA" --split train --limit 25000 \
  --review "$EC518_COLLECTION_DATA/reviews/train/review.json" \
  --managed-server "$EC518_COLLECTION_CARLA" \
  --managed-batch-size 500 --managed-retries 2 --managed-gdb \
  --managed-log-dir "$EC518_COLLECTION_LOGS" > "$EC518_COLLECTION_LOGS/manager.log" 2>&1; then
  EC518_COLLECTION_STATUS=0
else
  EC518_COLLECTION_STATUS=$?
fi
printf '%s exit_status=%s\n' "$(date -u +%FT%TZ)" "$EC518_COLLECTION_STATUS" > "$EC518_COLLECTION_LOGS/manager-exit.txt"
printf 'Collector exit: %s; logs: %s\n' "$EC518_COLLECTION_STATUS" "$EC518_COLLECTION_LOGS"
exit "$EC518_COLLECTION_STATUS"
