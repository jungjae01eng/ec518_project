# Multi-Task Camera Configuration Design for Autonomous Driving

This project explores how camera placement, orientation, and field of view affect perception for autonomous driving.
We build on [DISeR](https://github.com/tzofi/diser), which uses PPO to optimize camera configurations in CARLA.
Its Cross-View Transformer (CVT) predicts vehicle bird’s-eye-view (BEV) masks, and vehicle IoU provides the camera-design reward.

Our planned extension will study camera configurations for vehicle, traffic-signal, and lane-marking perception,
including their combined objectives.

---
## I. Setup

Use Linux x86_64 and [Conda](https://github.com/conda-forge/miniforge#install). Local CARLA rendering also needs GPU/Vulkan drivers and enough free RAM for the simulator and Python client.

Run these commands from the repository root to create the Python 3.10.22 environment and install the pinned packages:
```bash
conda env create -f environment.yaml
conda activate ec518
python -m pip install --no-deps -r av_rig_design/requirements-baseline.lock.txt
```

Check that the required packages import:
```bash
python -c "import carla, cv2, gym, torch, torchvision; print('Imports OK')"
python -c "import pytorch_lightning, torchmetrics; from torch.utils.tensorboard import SummaryWriter; print('Training imports OK')"
```

The lock includes native CVT training dependencies; pip 24.0 handles Lightning 1.6.2 metadata. Imports pass in the existing environment; a fresh Conda installation has not been retested.

---
## II. Required assets

- **CARLA 0.9.15 server:** [install or reuse CARLA](https://carla.readthedocs.io/en/0.9.15/start_quickstart/). The commands below expect it at `assets/carla/0.9.15/`.
- **CVT vehicle checkpoint (baseline check):** [download the weights](https://www.cs.utexas.edu/~bzhou/cvt/cvt_nuscenes_vehicles_50k.ckpt) to `assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt`.

EfficientNet weights download automatically on first use and are cached in `.cache/torch`. The nuScenes dataset is not required.

Managed crash tracing below uses system GDB (tested 15.1); keep CARLA’s matching debug symbols beside its executable for readable backtraces.

---
## III. Start CARLA

Reuse an existing server when available. Otherwise, start one server in terminal 1 and leave that terminal open; offscreen mode renders camera images without opening a simulator window.

For NVIDIA GPUs:
```bash
cd assets/carla/0.9.15
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  ./CarlaUE4.sh -RenderOffScreen -quality-level=Low \
  -ResX=320 -ResY=180 -nosound -unattended -carla-rpc-port=2000
```

In terminal 2, return to the repository root and activate the environment. For a server you started, load Town01; skip the map command when reusing an existing Town01 world.
```bash
conda activate ec518
python assets/carla/0.9.15/PythonAPI/util/config.py --map Town01
```

---
## IV. Run the baseline

From the repository root, run a bounded six-decision CPU check with DISeR's multi-camera episode setting and 224 × 400 images. The policy may place fewer than six cameras if its placement confidence stays below the threshold.
```bash
OMP_NUM_THREADS=2 python -B av_rig_design/env.py av_rig_design/configs/vehicle_baseline_224x400.yaml
```

The configuration is in [vehicle_baseline_224x400.yaml](av_rig_design/configs/vehicle_baseline_224x400.yaml). PPO starts fresh, while perception fitting starts from the public CVT weights using AdamW and OneCycleLR.

Logs and checkpoints use the YAML's `log_dir`, currently `outputs/vehicle_baseline_multicam_224x400`, to keep this run separate from the earlier single-camera results. The final policy is saved as `<log_dir>.zip`.

---
## V. Capture multi-task labels

Use an otherwise unused Town01 server to capture one fixed rig in red/yellow/green, plus an out-of-view check. This pilot collects labels without training PM or PPO.

```bash
python -B av_rig_design/collect_labels.py \
  av_rig_design/configs/multitask_labels.yaml --validate-config
python -B av_rig_design/collect_labels.py \
  av_rig_design/configs/multitask_labels.yaml \
  --output=outputs/multitask_labels/pilot
```

The first command checks the local configuration without CARLA. The second saves separate RGB/calibration inputs, targets, metadata, and annotation images in a fresh output directory.

Verified one Town01 pilot with matched R/Y/G labels; lane review covers the known 38.25% of its grid.

---
## VI. Check the multi-task PM

Use the saved pilot and its matching geometry-review JSON for one CPU update of the shared vehicle/lane/signal model. This offline command needs no CARLA server; choose a new output directory each time.

```bash
OMP_NUM_THREADS=2 python -B av_rig_design/multitask_perception.py \
  --review=outputs/review/multitask-labels-2026-11-02/geometry-live-review.json \
  --output=outputs/multitask_perception/one_update_verified
```

It fits only the three reviewed training records, ignores unknown lane cells, and saves predictions, `summary.json`, and a disposable checkpoint with AdamW/OneCycleLR state. The pilot/review files are local artifacts; lane/signal accuracy and generalization remain unverified.


---
## VII. Collect the three-task dataset

The collector saves synchronized 1–6-camera RGB at 400 × 224, calibration, vehicle/lane BEV masks, and governing-signal labels. Invisible governing signals are retained; unknown lane cells are masked.

Collection is paused at 3,653/25,000 training samples; validation and held-out test each have 1,500 verified samples. Controlled recovery and 100/500-sample stability checks passed; Stage 1 and Stage 2 have not started.

Managed collection starts its own CARLA server on port 2040. Leave other CARLA instances stopped, and use the existing dataset's saved settings, catalogs, and approved `reviews/` assets.

Future resume command, only after an explicit request to resume. This launcher uses source/configuration from the collection worktree and keeps a fresh log directory for each run.

```bash
bash av_rig_design/resume_collection.sh
```

The existing dataset, runtime and CARLA installation stay in shared local storage. Override `EC518_DATASET_ROOT`, `EC518_PYTHON`, `EC518_CARLA_ROOT` or `EC518_LOG_ROOT` with absolute paths when using a different machine; see [COLLECTION_HANDOFF.md](COLLECTION_HANDOFF.md).

Defaults are 500-sample batches, at most two retries per failed index, and a persistent five-native-failure limit. Restarts preserve sample IDs, seeds, rigs, and completed files; data/label errors stop collection.

Use Ctrl+C to stop normally, then repeat the command to resume. After an abrupt manager death, inspect any uncleared recovery intent; do not delete the state file or reset counters to bypass a failure.

Targets are 25,000 training scenes in Town03_Opt, 1,500 validation in Town05_Opt, and 1,500 held-out test in Town04_Opt. A complete synchronized rig counts as one sample; pilots and debugger-only captures are excluded.

Verify a closed split offline with `--verify` (replace `train` for another split):
```bash
DATASET="$PWD/datasets/ec518_multitask_20261115"
OMP_NUM_THREADS=2 python -B av_rig_design/collect_dataset.py \
  av_rig_design/configs/multitask_dataset.yaml \
  --output "$DATASET" --split train --verify
```

This development dataset uses 16 selected approaches, stationary randomized traffic, 15 randomized weather categories, and documented nonempty random rigs. Signal visibility measures head-surface evidence, not guaranteed state legibility.

[Stage 1](av_rig_design/cross_view_transformers/config/experiment/cvt_ec518_stage1.yaml) fits vehicle-only CVT; [Stage 2](av_rig_design/cross_view_transformers/config/experiment/cvt_ec518_stage2.yaml) adds lane/signal heads using the same training IDs. Full-data verification, a GPU benchmark, and a first-epoch prediction check gate longer training; Stage 2 remains unlaunched.

### Prepared dataset releases

Both datasets have separate local manual-upload snapshots; the three-task release is an incomplete preview. See [dataset cards and manual upload commands](docs/datasets/README.md). No Hugging Face upload was performed.
