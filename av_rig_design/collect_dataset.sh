#!/usr/bin/env bash
# Create, resume, inspect or verify a dataset through the shared collection workflow.
set -eu

EC518_WORKTREE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EC518_COLLECTION_PYTHON="${EC518_PYTHON:-$EC518_WORKTREE_ROOT/.venv/bin/python}"
EC518_COLLECTION_CARLA="${EC518_CARLA_ROOT:-$EC518_WORKTREE_ROOT/assets/carla/0.9.15}"

if [[ ! -x "$EC518_COLLECTION_PYTHON" ]]; then
  printf 'Python executable unavailable: %s\n' "$EC518_COLLECTION_PYTHON" >&2
  exit 1
fi

# The Python workflow owns mode validation, dataset safety, logging and CARLA.
cd -- "$EC518_WORKTREE_ROOT"
ulimit -c 0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "$EC518_COLLECTION_PYTHON" -B -u \
  "$EC518_WORKTREE_ROOT/av_rig_design/dataset_workflow.py" \
  --carla-root "$EC518_COLLECTION_CARLA" "$@"
