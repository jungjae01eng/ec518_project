#!/bin/bash -l
# Verify the fixed-six pilot and run one Stage 1 update on an allocated A100.
#$ -cwd
#$ -j y
#$ -l gpus=1,gpu_type=A100,gpu_memory=80G,h_rt=01:00:00
#$ -pe omp 8
set -eu

# The allocated GPU is selected by SGE. Do not override CUDA_VISIBLE_DEVICES.
: "${JOB_ID:?Run through qsub}" "${EC518_REPO:?Set the SCC checkout}" "${EC518_DATA_ROOT:?Set the completed pilot root}"
: "${EC518_PYTHON:?Set the absolute path to the SCC environment Python}" "${EC518_NUSCENES_CHECKPOINT:?Set the original vehicle donor}"
cd "$EC518_REPO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="${TORCH_HOME:-$EC518_REPO/.cache/torch}"
test -r "$TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/ec518-mpl-$JOB_ID"
out="${EC518_SMOKE_OUT:-$EC518_REPO/outputs/archive/runs/diagnostics}/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_diser-six-smoke-$JOB_ID"
mkdir -p "$(dirname "$out")"
mkdir "$out"
"$EC518_PYTHON" -B -m av_rig_design.perception.diser_smoke --mode inputs --data-root "$EC518_DATA_ROOT" \
    --output "$out/inputs.json"
exec "$EC518_PYTHON" -B -m av_rig_design.perception.diser_smoke --mode stage1 --device cuda --require-a100 \
    --checkpoint "$EC518_NUSCENES_CHECKPOINT" --data-root "$EC518_DATA_ROOT" --output "$out/stage1.json"
