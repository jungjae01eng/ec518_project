# EC518: DISeR vehicle-only reproduction

Synchronized CARLA collection and CVT pretraining. Full 40-epoch training and camera-design evaluation are unfinished; the paused 10k-scene development run reported zero validation IoU at thresholds 0.4 and 0.5.

## Setup

Linux, Python 3.10, and an NVIDIA GPU for training. Run commands from the repository root. Reuse an existing environment, or create one:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install pip==24.0
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r av_rig_design/requirements-pretraining.txt
```

Set absolute paths. In a new worktree, point the dataset and cache variables to your existing files.

```bash
export DISER_DATA_ROOT="$PWD/datasets/diser_carla_pretrain_20261114_verified"
export DISER_TRAIN_OUT="$PWD/outputs/cvt_pretraining"
export TORCH_HOME="$PWD/.cache/torch"
export PYTHONPATH="$PWD/av_rig_design/cross_view_transformers"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$DISER_TRAIN_OUT"
```

## Verify saved data

CARLA is unnecessary for saved-data verification and training. The complete dataset contains 25,000 training and 1,000 validation scenes.

```bash
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --output "$DISER_DATA_ROOT" --split train --verify --check-model
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --output "$DISER_DATA_ROOT" --split val --verify --check-model
```

`--check-model` checks each available camera count on CPU; the first run needs cached or downloadable EfficientNet-B4 weights.

## Collect new data

Install CARLA 0.9.15 under `assets/carla/0.9.15`, or adjust `CARLAPATH` and the server path. Use a dedicated server; loading a map replaces its world.

```bash
python -m pip install carla==0.9.15 pygame==2.5.2
export CARLAPATH="$PWD/assets/carla/0.9.15/PythonAPI/carla"
```

Terminal 1:

```bash
cd assets/carla/0.9.15
./CarlaUE4.sh -RenderOffScreen -quality-level=Low -ResX=320 -ResY=180 \
  -nosound -unattended -carla-rpc-port=2034
```

Terminal 2, from the repository root with the environment and variables above:

```bash
python -c 'import carla; c=carla.Client("127.0.0.1",2034); c.set_timeout(60); print(c.load_world("Town03_Opt").get_map().name)'
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --output "$DISER_DATA_ROOT" --split train --limit 100
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --output "$DISER_DATA_ROOT" --split train --verify --check-model
```

Inspect the pilot images and labels, then finish training data and collect validation data:

```bash
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --output "$DISER_DATA_ROOT" --split train
python -c 'import carla; c=carla.Client("127.0.0.1",2034); c.set_timeout(60); print(c.load_world("Town05_Opt").get_map().name)'
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --output "$DISER_DATA_ROOT" --split val
```

Repeat the verification commands afterward. Collection resumes existing samples without replacing them. After a hard kill, restart the dedicated server and reload the appropriate map first. Run one collector per server and dataset.

## Train CVT

Inspect the configuration, then run the full 25k-scene, 40-epoch profile on an available GPU:

```bash
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_carla_pretrain --cfg job
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_carla_pretrain experiment.uuid=carla40
```

Checkpoints: `$DISER_TRAIN_OUT/carla40/checkpoints/`. Repeat the same command to resume the highest saved `global_step`, including optimizer and scheduler state. Use a new UUID for a fresh run.

For the separate 10k-scene, 10-epoch development profile, create a new subset once:

```bash
export DISER_FULL_DATA_ROOT="$DISER_DATA_ROOT"
export DISER_SUBSET_ROOT="$PWD/datasets/diser_carla_pretrain_10k_seed20261115"
python -B av_rig_design/collect_pretraining.py av_rig_design/configs/carla_pretraining.yaml \
  --source "$DISER_FULL_DATA_ROOT" --output "$DISER_SUBSET_ROOT" \
  --subset-size 10000 --seed 20261115
export DISER_DATA_ROOT="$DISER_SUBSET_ROOT"
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_carla_development experiment.uuid=vehicle_10k_10ep_seed2022
```

Subsets reference the original NPZ files; keep the parent dataset in place. Set `DISER_DATA_ROOT` back to the full dataset before using the 40-epoch profile.

## Regression checks

```bash
python -B -m unittest discover -s tests -v
```

[Dataset format and reconstruction details](docs/datasets/diser_carla_vehicles.md) · [SCC commands and upstream entry point](av_rig_design/README.md)
