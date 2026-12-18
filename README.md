# MuCaR · Multi-Task Camera Configuration Design for Autonomous Driving

## Project Overview

MuCaR studies how perception objectives affect camera placement, orientation, field of view and count. A calibrated perception model predicts vehicle footprints and painted lane markings in bird’s-eye view (BEV). A proximal policy optimization (PPO) agent assembles a rig of up to six cameras in CARLA.

The [reported experiments](outputs/mucar_v3/README.md) compare two perception initializers and two camera rewards at **1,296 decisions per run**. The 70/30 vehicle-reward run continued to 5,004 decisions. Traffic-signal recognition was studied separately. Equal adaptation and evaluation of selected rigs on unseen TEST scenes remain open.

## Architecture

![MuCaR supervised training, camera design and reference evaluation](assets/figures/system.png)

**Camera design.** The figure follows the 70/30 vehicle-reward run. A nonempty rig earns a score on a fresh TRAIN scene before two perception updates. Fixed and random development rigs monitor the changing model.

![Calibrated image features, cross-view attention and vehicle and lane outputs](assets/figures/perception.png)

**Perception.** RGB and calibration feed a shared Cross-View Transformer. Both heads predict on the same 200 × 200 grid. Simulator annotations supply training and scoring targets.

## Repository Organization

| Location | Purpose |
|---|---|
| [av_rig_design](av_rig_design/README.md) | Collection, model, PPO, evaluation, configurations and bundled dependencies |
| [datasets](datasets/README.md) and [docs](docs/) | External data contracts, acquisition revisions and reproduction guides |
| [scripts](scripts/) and [tests](tests/README.md) | Analysis, deployment entry points and offline regression tests |
| [outputs](outputs/README.md) and [archive](archive/README.md) | Reviewed evidence and superseded workflows |

Use `mucar_v3` for this submission. The earlier `diser-repro` and `multitask-data` branches preserve baseline and collection development.

## Hardware and Software Requirements

- Linux x86-64.
- NVIDIA A100 (80 GB) for Stage 1 and L40S (48 GB) for PPO.
- Python 3.10.22, pip 24.0, PyTorch 1.11.0+cu113, torchvision 0.12.0+cu113, Lightning 1.6.2 and [pinned dependencies](av_rig_design/requirements-baseline.lock.txt).
- CARLA 0.9.15 server and client with `Town03_Opt` and `Town05_Opt` for collection and live PPO.

## Environment Setup

```bash
git clone --branch mucar_v3 https://github.com/jungjae01eng/ec518_project.git
cd ec518_project
conda env create -f environment.yaml
conda activate ec518
python -m pip install --no-deps -r av_rig_design/requirements-baseline.lock.txt
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export TORCH_HOME="$PWD/.cache/torch" CARLA_ROOT="$PWD/assets/carla/0.9.15"
export EC518_NUSCENES_CHECKPOINT="$PWD/assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt"
mkdir -p "$TORCH_HOME/hub/checkpoints" assets/checkpoints
B4="$TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth"
test -f "$B4" || curl -fL https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b4-6ed6700e.pth -o "$B4"
test -f "$EC518_NUSCENES_CHECKPOINT" || curl -fL https://www.cs.utexas.edu/~bzhou/cvt/cvt_nuscenes_vehicles_50k.ckpt -o "$EC518_NUSCENES_CHECKPOINT"
printf '%s  %s\n' 6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959 "$B4" \
  0da175d1503679aad7621761e6ebc9207569fe4822d8116fc45bb690f0d06d16 "$EC518_NUSCENES_CHECKPOINT" | sha256sum -c -
```

Install the [CARLA Linux release](https://carla.readthedocs.io/en/0.9.15/start_quickstart/) separately so `$CARLA_ROOT/CarlaUE4.sh` exists. Obtain the original data and trained checkpoint bundles from the authors for exact replay. Git includes the compact measurements for offline analysis. The [verification record](docs/verification.md) covers the tested runtime. A fresh Conda installation remains unverified.

## Running the Pipeline

Run from the repository root in the configured shell. Use fresh output directories. The [offline summary](#5-rebuild-the-result-tables) requires only Python.

### 1. Collect and prepare data

The original collectors verify their own source hashes. Run the following serially on an idle machine to repeat the sampling procedure. See [collection and recovery](docs/diser_six_collection.md).

```bash
(
  set -eo pipefail
  root="$PWD"
  for part in B C; do
    if [ "$part" = B ]; then rev=583f017; plan=collection; else rev=31ff3a9; plan=additional5k; fi
    code=$(mktemp -d)
    git archive "$rev" av_rig_design | tar -x -C "$code"
    export PYTHONPATH="$code:$code/av_rig_design/cross_view_transformers"
    args=(--config "av_rig_design/configs/diser_random_six_${plan}_v2.yaml"
          --server-root "$CARLA_ROOT" --output "$root/datasets/recollected_$part")
    (cd "$code" && python -B -m av_rig_design.data_collection.diser_dataset --new --split train "${args[@]}")
    if [ "$part" = B ]; then
      (cd "$code" && python -B -m av_rig_design.data_collection.diser_dataset --resume --split val --trial-limit 1189 "${args[@]}")
    fi
  done
)
```

Fresh renders can differ. Stage 1 requires the [original manifests and payloads](datasets/README.md) for B (25,000 TRAIN and 1,189 VAL) and C (5,000 TRAIN). Create the validation view once and keep its parent split in place.

```bash
B="$PWD/datasets/20261121_multitask_pretrain_25k_v2"
C="$PWD/datasets/20261205_multitask_pretrain_5k_v2"
VAL="$PWD/datasets/val1189"
python -B -c 'import sys; from cross_view_transformer.data.stage1_bc import create_validation_snapshot; create_validation_snapshot(*sys.argv[1:])' "$B/val" "$VAL"
```

### 2. Train and evaluate Stage 1

Each [B+C profile](docs/research/diser_vs_mucar_v3_stage1.md#training-and-validation) trains for 40 epochs at batch size 16. The runner validates at initialization and each epoch. It writes `validation-step-00075000.json`, `completion.json` and `checkpoint-00075000/` per run.

```bash
RUN="$PWD/outputs/archive/runs/training/bc-$(date +%Y%m%d_%H%M%S)"
(
  set -e
  for profile in vehicle_lane_stage1_bc vehicle_lane_stage1_bc30k_70_30_v1 vehicle_lane_stage1_bc30k_90_10_v1; do
    python -B -m av_rig_design.perception.stage1_training --config "av_rig_design/configs/$profile.yaml" \
      --b-root "$B/train" --c-root "$C/train" --val-root "$VAL" \
      --initializer "$EC518_NUSCENES_CHECKPOINT" --device cuda --output "$RUN/$profile"
  done
)
```

The [original training source snapshots](docs/research/diser_vs_mucar_v3_stage1.md#reconstruct-the-original-training-sources) are required for identity-matched recovery. A new fit gets its own checkpoint provenance.

### 3. Train and evaluate Stage 2 separately

Stage 2 transfers a **vehicle-only** Stage 1 checkpoint into the three-task model. The native profiles below need a separate complete fixed-six release with 25,000 TRAIN and 1,500 VAL records. Both validate during training. The [historical V1 run and saved-model evaluation](docs/diser_six_training.md#historical-v1-training) used a different source snapshot and 10k/100 split. The two-task PPO study skips Stage 2.

```bash
export EC518_DATA_ROOT="$PWD/datasets/fixed-six-complete"
export EC518_TRAIN_OUT="$PWD/outputs/archive/runs/training/stage1"
export EC518_STAGE2_OUT="$PWD/outputs/archive/runs/training/stage2"
TRAINER=av_rig_design/cross_view_transformers/scripts/train.py
ID="six-$(date +%Y%m%d_%H%M%S)"
(
  set -e
  python -B "$TRAINER" +experiment=cvt_diser_six_stage1_v1 "experiment.uuid=$ID"
  export EC518_STAGE1_CHECKPOINT="$EC518_TRAIN_OUT/$ID/checkpoints/last.ckpt"
  test -f "$EC518_STAGE1_CHECKPOINT"
  python -B "$TRAINER" +experiment=cvt_diser_six_stage2_v1 "experiment.uuid=$ID"
  tensorboard --logdir "$EC518_STAGE2_OUT/$ID"
)
```

### 4. Train PPO and evaluate reference rigs

Use the [verified donor bundles](av_rig_design/pipeline/README.md#required-external-inputs) under `assets/checkpoints/{70,90}/`. Each reward starts from its designated donor. Online vehicle and lane losses both have coefficient 1. Vehicle reward uses vehicle IoU alone. Joint reward averages vehicle and masked lane IoU. All four runs use seed 2022 and six decisions per episode.

Start each server in its own terminal from the repository root. Keep both running and port 8070 free.

```bash
# Terminal 1
./assets/carla/0.9.15/CarlaUE4.sh -RenderOffScreen -nosound -unattended -carla-rpc-port=2070
```

```bash
# Terminal 2
./assets/carla/0.9.15/CarlaUE4.sh -RenderOffScreen -nosound -unattended -carla-rpc-port=2080
```

In the configured shell, load the maps and create one local four-layout development bank for all runs. A replacement bank changes the experiment identity. [Recovery from an existing run](av_rig_design/pipeline/README.md#development-evaluation-and-recovery) needs its original bank and source.

```bash
(
set -eo pipefail
python -B - <<'PY'
import carla
for port, town in [(2070, "Town03_Opt"), (2080, "Town05_Opt")]:
    client = carla.Client("127.0.0.1", port)
    client.set_timeout(120)
    world = client.get_world()
    if any(a.type_id.startswith(("vehicle.", "walker.", "sensor.")) for a in world.get_actors()):
        raise RuntimeError(f"Port {port} is in use")
    if world.get_map().name.split("/")[-1] != town:
        client.load_world(town)
PY
mkdir -p outputs/archive/runs/camera_design
BASE=$(mktemp -d "$PWD/outputs/archive/runs/camera_design/ppo.XXXXXXXX")
CFG=av_rig_design/configs/mucar_v3_diser_vehicle_lane
PPO=(python -B -m av_rig_design.pipeline.experiment)
"${PPO[@]}" "${CFG}_vehicle_reward.yaml" --prepare-lane-development "$BASE/dev" \
  --scene-config "${CFG}_scene.yaml" --validation-port 2080
for donor in 70 90; do
  suffix=""; if [ "$donor" = 90 ]; then suffix=_90_10; fi
  for reward in vehicle joint; do
    arm="$BASE/$donor-$reward"
    profile="${CFG}_${reward}_reward${suffix}.yaml"
    "${PPO[@]}" "$profile" --prepare-settings "$arm.json" --scene-config "${CFG}_scene.yaml" \
      --bank "$BASE/dev/manifest.json" --checkpoint "$PWD/assets/checkpoints/$donor/checkpoint-00075000/training.pt" \
      --output "$arm" --device cuda --stop-timesteps 1296 --validation-port 2080
    "${PPO[@]}" "$profile" --run-settings "$arm.json" --execute
    tail -n 1 "$arm/analysis.jsonl" | python -m json.tool
  done
done
)
```

The [reference evaluator](av_rig_design/evaluation/README.md) runs at initialization, every 108 decisions and at the stop. Use `transitions.jsonl` for TRAIN scores, `analysis.jsonl` for development probes and `summary.json` for completion. Keep each `policy.zip` and `training.pt` with its `checkpoint.json`. The [continuation commands](av_rig_design/pipeline/README.md#development-evaluation-and-recovery) cover the longer 70/30 vehicle run.

### 5. Rebuild the result tables

```bash
python -B scripts/summarize_results.py
```

This checks the saved counts and rewards, recomputes validation and online IoU, and prints fixed and random reference scores. The [results guide](outputs/mucar_v3/README.md) explains the denominators and limitations.
