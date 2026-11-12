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
```

---
## II. Required assets

- **CARLA 0.9.15 server:** [install or reuse CARLA](https://carla.readthedocs.io/en/0.9.15/start_quickstart/). The commands below expect it at `assets/carla/0.9.15/`.
- **CVT vehicle checkpoint:** [download the weights](https://www.cs.utexas.edu/~bzhou/cvt/cvt_nuscenes_vehicles_50k.ckpt) to `assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt`.

EfficientNet weights download automatically on first use and are cached in `.cache/torch`. The nuScenes dataset is not required.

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
