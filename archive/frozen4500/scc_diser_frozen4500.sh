#!/bin/bash -l
# Train the historical vehicle-only model on the frozen 4,500-record subset.
#$ -cwd
#$ -j y
#$ -N ec518_frozen4500
#$ -l gpus=1,gpu_type=A100,gpu_memory=80G,h_rt=48:00:00
#$ -pe omp 8
set -euo pipefail
: "${JOB_ID:?Submit with qsub}" "${EC518_REPO:?}" "${EC518_PYTHON:?Use the verified smoke environment}"
: "${EC518_DATA_ROOT:?}" "${EC518_NUSCENES_CHECKPOINT:?}" "${EC518_TRAIN_OUT:?}"
cd "$EC518_REPO"
export PYTHONPATH="$EC518_REPO:$EC518_REPO/av_rig_design/cross_view_transformers${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="${TORCH_HOME:-$EC518_REPO/.cache/torch}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/ec518-mpl-$JOB_ID"
test -r "$TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth"
# Verify all frozen TRAIN hashes and the exact 4,500-record scope before training.
"$EC518_PYTHON" -B scripts/prepare_diser_frozen.py --verify --output "$EC518_DATA_ROOT" --split train --count 4500
"$EC518_PYTHON" -B - <<'PY'
import json, os
from pathlib import Path
import torch
import pytorch_lightning as pl
assert torch.__version__.split('+')[0]=='1.11.0' and torch.version.cuda=='11.3'
assert pl.__version__=='1.6.2', 'Use the verified native Lightning environment'
assert torch.cuda.device_count()==1
card=torch.cuda.get_device_properties(0)
assert 'A100' in card.name and card.total_memory >= 75*2**30
print('Verified runtime:', torch.__version__, pl.__version__, card.name, flush=True)
PY
args=(+experiment=cvt_diser_frozen4500)
if [[ -n "${EC518_RESUME:-}" ]]; then
    test -f "$EC518_RESUME"
    args+=("experiment.resume_checkpoint=$EC518_RESUME")
fi
# Native prepare_training_resume verifies actual loader length=282 before scheduler construction.
exec "$EC518_PYTHON" -B av_rig_design/cross_view_transformers/scripts/train.py "${args[@]}"
