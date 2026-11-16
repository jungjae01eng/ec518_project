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
Dataset collection does not need a CVT checkpoint; weights are used only for the perception checks and training.

---
## III. Start CARLA

These manual commands are for the baseline and Town01 label pilot. The three-task dataset workflow in section VII starts and stops its own server; leave manual CARLA instances stopped when using that workflow.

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

One **sample** is one synchronized scene/rig containing 1–6 RGB images, calibration, vehicle and lane-marking BEV labels, and governing-signal labels with validity and visibility metadata. Therefore 25,000 training samples usually contain substantially more than 25,000 RGB images. Unknown lane cells remain masked; eligible invisible signals remain included. RGB and calibration are the only perception inputs.

The default [configuration](av_rig_design/configs/multitask_dataset.yaml) collects TRAIN **25,000** in Town03_Opt, validation **1,500** in Town05_Opt, and TEST **1,500** in Town04_Opt, serially. The repository includes the small [reviewed reference configuration](av_rig_design/configs/multitask_reference/README.md): 8/4/4 fixed approaches, their map fingerprints, and lane-negative masks. No existing dataset, manifest, checkpoint or collection history is needed. Each live worker must exactly match the reviewed map/server/catalog/static geometry before capturing; new maps or anchors require their own review.

### Start a new dataset and CARLA

Activate the environment from section I, install CARLA 0.9.15 as in section II, and run from the repository root. Choose a new or empty output directory:

```bash
export EC518_CARLA_ROOT="$PWD/assets/carla/0.9.15"
DATASET="$PWD/datasets/my_multitask_dataset"
OMP_NUM_THREADS=2 python -B av_rig_design/dataset_workflow.py \
  --config av_rig_design/configs/multitask_dataset.yaml \
  --output "$DATASET" --port 2040 --new --gdb
```

This command initializes all three manifests and independent split recovery states, starts offscreen CARLA automatically, loads each map and collects all splits. Leave other CARLA instances stopped and reserve the GPU for collection. `--gdb` uses an already installed GDB; omit it if native stack traces are not needed. Collection starts no perception or PPO training.

To create and inspect the complete empty dataset structure without starting CARLA, add `--initialize-only` to the new command. Afterwards use `--resume` to start capture. Initialization installs the metadata atomically; an interrupted bootstrap leaves the destination absent/empty or ready for resume. `--new` refuses populated destinations and symlinks, and never replaces an existing dataset.

### Resume an interrupted dataset

Use the same output directory and CARLA installation:

```bash
OMP_NUM_THREADS=2 python -B av_rig_design/dataset_workflow.py \
  --output "$DATASET" --resume --gdb
```

Resume loads the dataset's saved configuration, port, catalogs and reviews; it does not substitute the current YAML defaults. Checksums, sample IDs, deterministic seeds/rigs and a contiguous admitted prefix are checked before capture. Complete committed orphan files are validated and adopted once; incomplete files are never treated as samples. Existing NPZ files are published without replacement.

Ctrl+C requests cleanup and retains admitted data. Resume with the command above. After an abrupt manager death, an uncleared episode, exhausted budget, or scientific/I/O/cleanup error stops automatic recovery: inspect the saved state and `collection-logs/`, rather than deleting files or resetting counters. Each split retains its own five-native-failure policy and at most two retries at an unadmitted index across invocations. Server episodes are bounded to 500 captures by default. Seeds preserve sampling inputs, not bitwise identical rendered pixels across server episodes.

### Check progress and verify saved data

Read progress while collection is running, without connecting to CARLA:

```bash
python -B av_rig_design/dataset_workflow.py --output "$DATASET" --status
```

It reports admitted samples, RGB-image counts, the next manifest ID, targets and recovery state for all splits. Manifests save every 25 admissions and at clean exit, so counts can briefly lag committed files. Start/completion/failure events appear on stdout/stderr. The printed log directory contains `episode-*/worker.log` (progress), `native.log`, cleanup/exit records and any `recovery.json`; these live under `$DATASET/collection-logs/<split>-<run>/`.

After collection has stopped, verify all three splits with the existing file-only label/calibration/frame/provenance verifier:

```bash
OMP_NUM_THREADS=2 python -B av_rig_design/dataset_workflow.py \
  --output "$DATASET" --verify
```

Require `complete: true` for all splits. Partial verification reports are permitted but the workflow exits nonzero while any target is incomplete. Reports are saved as `<split>/verification.json`; an existing report is backed up first. Verification needs no CARLA server, model or GPU. A safely stopped dataset remains verifiable after a blocked/exhausted recovery policy without resetting it; active episodes must first be inspected and closed.

### Configuration and compatibility

| Setting | Meaning |
| --- | --- |
| `--output` | Required dataset directory; relative or absolute paths work. |
| `--config` | Optional new-dataset YAML; defaults to the bundled configuration. Set targets/seeds there. Existing geometry, teacher, rig, scene and map contracts must match the reviewed reference. |
| `--port` | New RPC port, default 2040; CARLA also needs the next two ports. Saved in the immutable generation plan. A conflicting resume port/config is rejected. |
| `--carla-root` / `EC518_CARLA_ROOT` | CARLA installation; the flag takes precedence. Default is repository-relative `assets/carla/0.9.15/`. |
| `--batch-size` | Captures per owned server episode, 1–500; default 500. |
| `--gdb` | Optional native fault tracing; requires GDB and matching symbols. |
| `OMP_NUM_THREADS` | Optional CPU thread limit; the examples use 2. |
| `VK_ICD_FILENAMES` | Optional Vulkan-driver selection. If unset, managed startup retains the tested Linux NVIDIA ICD path; set it for a different local driver installation. |

The shell launcher is now `av_rig_design/collect_dataset.sh`, since it supports new collection as well as resume, status and verification. It forwards the same arguments to the Python workflow. For example, resume the existing dataset with:

```bash
bash av_rig_design/collect_dataset.sh --output "$DATASET" --resume --gdb
```

Use `--new` instead of `--resume` with a new or empty output directory to start from scratch. The launcher uses the repository's `.venv/bin/python` by default; set `EC518_PYTHON` to another environment's Python executable when needed. `EC518_CARLA_ROOT` or `--carla-root` selects CARLA. Replace the old `EC518_DATASET_ROOT` override with `--output`; logs now live under that dataset's `collection-logs/` rather than a separate `EC518_LOG_ROOT`. The renamed launcher and `dataset_workflow.py` must be installed together.

Resume recognizes the legacy root recovery state without replacing its counters. No existing data is deleted or reset. Local collection remains paused at **5,153/25,000 TRAIN**, with **1,500 validation / 1,500 TEST**; this documentation does not resume it.

The development protocol uses stationary randomized traffic, 15 weighted random weather categories and 16 fixed approaches, not 28,000 distinct intersections. Lane truth is partial; signal head-surface visibility is not guaranteed bulb-state legibility. Native renderer crashes and historical Vulkan teardown faults remain unresolved. New initialization/orchestration is verified offline; a new live end-to-end collection has not been run for this change.

[Stage 1](av_rig_design/cross_view_transformers/config/experiment/cvt_ec518_stage1.yaml) fits vehicle-only CVT; [Stage 2](av_rig_design/cross_view_transformers/config/experiment/cvt_ec518_stage2.yaml) adds lane/signal heads using the same training IDs. Full-data verification, a GPU benchmark, and a first-epoch prediction check gate longer training; Stage 2 remains unlaunched.

### Prepared dataset releases

Both datasets have separate local manual-upload snapshots; the three-task release is an incomplete preview. See [dataset cards and manual upload commands](docs/datasets/README.md). No Hugging Face upload was performed.
