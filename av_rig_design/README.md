# Automating AV Camera Rig Design

[Local setup, collection, verification and CVT training commands](../README.md)

`collect_pretraining.py` owns offline dataset operations; `src/sim_nuscenes.py` owns CARLA capture; `cross_view_transformers/` contains the vendored perception model and training configuration.

## BU SCC

Run from the repository root. Replace `BU_USERNAME` and `MY_PROJECT`. These SCC installation and submission commands have not been verified on SCC.

```bash
ssh BU_USERNAME@scc1.bu.edu 'mkdir -p /projectnb/MY_PROJECT/ec518_project /projectnb/MY_PROJECT/datasets /projectnb/MY_PROJECT/cache/torch/hub/checkpoints'
rsync -av --partial --exclude='__pycache__/' --exclude='*.egg-info/' \
  av_rig_design/ BU_USERNAME@scc1.bu.edu:/projectnb/MY_PROJECT/ec518_project/av_rig_design/
rsync -av --partial --checksum "$DISER_DATA_ROOT/" \
  BU_USERNAME@scc1.bu.edu:/projectnb/MY_PROJECT/datasets/diser_carla_pretrain_20261114_verified/
rsync -av "$TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth" \
  BU_USERNAME@scc1.bu.edu:/projectnb/MY_PROJECT/cache/torch/hub/checkpoints/
```

On SCC, configure project-backed Conda storage when prompted by `module load miniconda`:

```bash
cd /projectnb/MY_PROJECT/ec518_project
module load miniconda
conda create -n diser-pretrain -c conda-forge python=3.10.22 pip=24.0
conda activate diser-pretrain
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r av_rig_design/requirements-pretraining.txt
export DISER_DATA_ROOT=/projectnb/MY_PROJECT/datasets/diser_carla_pretrain_20261114_verified
export DISER_TRAIN_OUT=/projectnb/MY_PROJECT/diser_cvt_pretraining
export TORCH_HOME=/projectnb/MY_PROJECT/cache/torch
export PYTHONPATH="$PWD/av_rig_design/cross_view_transformers"
mkdir -p "$DISER_TRAIN_OUT"
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --output "$DISER_DATA_ROOT" --split train --verify
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --output "$DISER_DATA_ROOT" --split val --verify
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_carla_pretrain --cfg job
qsub -P MY_PROJECT -cwd -V -pe omp 4 -l gpus=1 -l gpu_type=A40 -l h_rt=48:00:00 \
  -b y python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_carla_pretrain experiment.uuid=carla40
```

## Upstream camera designer

The inherited entry point is `env.py configs/expt.yaml`. Its checkpoint initialization and scheduler transition are separate from pretraining and remain unverified in this branch.
