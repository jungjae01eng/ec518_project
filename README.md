# Multi-Task Camera Configuration Design for Autonomous Driving

We extend [DISeR](https://github.com/tzofi/diser) with vehicle BEV segmentation, lane-marking BEV segmentation, and governing traffic-signal recognition. A PPO Camera Designer selects camera rigs in CARLA; a shared Perception Model uses RGB images and camera calibration. The implementation builds on [Cross-View Transformers](https://github.com/bradyz/cross_view_transformers).

The workflow is: collect labeled scenes → train vehicle-only CVT (Stage 1) → fine-tune the three-task PM (Stage 2) → optimize camera rigs with PPO → compare matched fixed, random, and optimized rigs. These are development workflows; full perception training and final camera-design comparisons remain pending.

## Repository structure

```text
av_rig_design/
  configs/                  Capture, training-data, and camera-design profiles
  cross_view_transformers/  CVT model and native Stage 1/2 training
  collect_labels.py         Small labeled CARLA pilot
  dataset_workflow.py       New collection, resume, status, and verification
  collect_dataset.sh        Shell entry point for the same collection workflow
  multitask_perception.py   Three-task PM, losses, and checkpoint handoff
  shared_experiment.py      Bounded shared A/B camera-design entry point
tests/                      Offline regression tests
docs/                       Dataset documentation
environment.yaml            Python environment specification
assets/                     Local CARLA and downloaded weights (not committed)
datasets/                   Local collected data (not committed)
outputs/                    Run results and checkpoints (not committed)
```

---
## I. Setup

### Environment

| Component | Version / Configuration |
|---|---|
| Operating system | Ubuntu 24.04 LTS |
| Python | 3.10.22 |
| PyTorch | 1.11.0 + CUDA 11.3 |
| CARLA | 0.9.15 |
| GPU | NVIDIA RTX A2000 12 GB |
| NVIDIA driver | 595.99.02 |
| Local Python environment | uv-managed `.venv` |

Tests used the local environment above. For a new Linux x86_64 checkout, the repository provides this Conda setup recipe; creating a fresh environment has not been retested:

```bash
git clone https://github.com/jungjae01eng/ec518_project.git
cd ec518_project
conda env create -f environment.yaml
conda activate ec518
python -m pip install --no-deps -r av_rig_design/requirements-baseline.lock.txt
```

On the existing development machine, use `source .venv/bin/activate` instead. Check the active environment before running the commands below:

```bash
python -c "import carla, cv2, gym, torch, torchvision; print('Imports OK')"
python -c "import pytorch_lightning, torchmetrics; from torch.utils.tensorboard import SummaryWriter; print('Training imports OK')"
```

The pinned pip 24.0 handles Lightning 1.6.2 metadata. Local CARLA rendering needs working NVIDIA/Vulkan drivers and enough free GPU and host memory; offline training needs no CARLA server.

Download and place:

- [CARLA 0.9.15](https://carla.readthedocs.io/en/0.9.15/start_quickstart/) at `assets/carla/0.9.15/`.
- [CVT vehicle checkpoint](https://www.cs.utexas.edu/~bzhou/cvt/cvt_nuscenes_vehicles_50k.ckpt) at `assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt` **for the vehicle-only baseline**. Stage 1 instead initializes the EfficientNet backbone from ImageNet weights.

EfficientNet weights download on first use and are cached under `TORCH_HOME`; the training commands below use `.cache/torch`. The nuScenes dataset is not required.

Run the following commands from the repository root, unless noted.

---
## II. Start CARLA

Manual startup is for the pilot and vehicle baseline. Automated dataset collection starts and stops its own server; stop manual instances before using it. Use an exclusively allocated GPU/server for live work.

**Terminal 1, for the pilot or baseline:**

```bash
cd assets/carla/0.9.15
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  ./CarlaUE4.sh -RenderOffScreen -quality-level=Low \
  -ResX=320 -ResY=180 -nosound -unattended -carla-rpc-port=2000
```

The Vulkan driver path depends on the local system. The pilot and baseline use port 2000; managed collection defaults to ports 2040–2042. Camera-design execution needs a separately allocated server, for example the same startup command with `-carla-rpc-port=2060`.

---
## III. Capture a small labeled pilot

**Terminal 2, from the repository root with the environment activated:**

```bash
python assets/carla/0.9.15/PythonAPI/util/config.py --map Town01
python -B av_rig_design/collect_labels.py \
  av_rig_design/configs/multitask_labels.yaml --validate-config
python -B av_rig_design/collect_labels.py \
  av_rig_design/configs/multitask_labels.yaml \
  --output=outputs/multitask_labels/pilot
```

`--validate-config` checks the capture configuration without taking samples. Inspect saved RGB images and vehicle/lane/signal labels before using the pilot for development.

---
## IV. Collect the three-task dataset

One **sample** is one synchronized scene and camera rig with **1–6 RGB images**, calibration, vehicle BEV labels, partial lane-marking BEV labels, and governing-signal labels with validity and visibility metadata. Sample counts and RGB-image counts differ. Only RGB and calibration enter PM inference; unknown lane cells are masked, and eligible invisible signals remain included.

The default [collection configuration](av_rig_design/configs/multitask_dataset.yaml) targets **25,000 TRAIN** samples in Town03_Opt, **1,500 validation** in Town05_Opt, and **1,500 TEST** in Town04_Opt. The bundled [reviewed reference assets](av_rig_design/configs/multitask_reference/README.md) cover 8/4/4 fixed approaches. No existing data, manifests, checkpoint, or collection history is required. Changing maps or anchors requires a matching geometry review.

**Start a new dataset**, from this repository root with manual CARLA instances stopped:

```bash
export EC518_CARLA_ROOT="$PWD/assets/carla/0.9.15"
DATASET="$PWD/datasets/my_multitask_dataset"
OMP_NUM_THREADS=2 python -B av_rig_design/dataset_workflow.py \
  --config av_rig_design/configs/multitask_dataset.yaml \
  --output "$DATASET" --port 2040 --new --gdb
```

This initializes three manifests and independent split recovery states, then collects each split serially. `--new` refuses populated destinations and symlinks. Add `--initialize-only` to create and inspect the empty structure without starting CARLA; afterwards use `--resume`. Collection starts no model training. `--gdb` is optional and requires system GDB; matching CARLA debug symbols make native backtraces readable.

**Resume an interrupted dataset**, using its existing output directory:

```bash
OMP_NUM_THREADS=2 python -B av_rig_design/dataset_workflow.py \
  --output "$DATASET" --resume --gdb
```

Resume uses the saved configuration, port, catalogs, reviews, sample IDs, seeds, and recovery counters. Conflicting configuration/port overrides are rejected. Ctrl+C requests cleanup and preserves admitted samples. An uncleared episode, exhausted recovery budget, or scientific/I/O/cleanup failure requires inspecting the saved state and logs before retrying; do not delete data or reset counters. Seeds preserve sampling inputs, not identical rendered pixels across server episodes.

**Check progress** without CARLA, including while collection is running:

```bash
python -B av_rig_design/dataset_workflow.py --output "$DATASET" --status
```

Status reports admitted samples, RGB-image counts, targets, next sample IDs, and recovery state. Manifests are flushed every 25 admissions and at clean exit, so counts can briefly lag committed files. Logs are under `$DATASET/collection-logs/<split>-<run>/episode-*/`, including `worker.log`, `native.log`, and recovery records.

**Verify after stopping collection**, without CARLA or a GPU:

```bash
OMP_NUM_THREADS=2 python -B av_rig_design/dataset_workflow.py \
  --output "$DATASET" --verify
```

Require `complete: true` for all three splits. Verification checks saved payloads, calibration, labels, frames, and provenance; partial datasets produce reports but exit nonzero. Reports are saved in `<split>/verification.json`, with existing reports backed up first. An unclosed episode must be resolved before verification.

| Collection option | Purpose |
| --- | --- |
| `--output` | Required new or existing dataset directory. |
| `--config` | New-dataset YAML; defaults to the bundled configuration. Set targets and seeds there. |
| `--port` | New RPC port, default 2040; reserve the following two ports as well. Saved for resume. |
| `--carla-root` / `EC518_CARLA_ROOT` | CARLA installation; the flag takes precedence. Defaults to `assets/carla/0.9.15/`. |
| `--batch-size` | Captures per owned server episode, 1–500; default 500. |
| `--gdb` | Optional native crash tracing. |
| `OMP_NUM_THREADS` | Optional CPU thread limit; examples use 2. |
| `VK_ICD_FILENAMES` | Optional Vulkan ICD override; otherwise managed startup uses the tested Linux NVIDIA path. |

The [shell launcher](av_rig_design/collect_dataset.sh) forwards the same arguments. It defaults to `.venv/bin/python`; with Conda, select the active interpreter explicitly:

```bash
EC518_PYTHON="$(command -v python)" bash av_rig_design/collect_dataset.sh \
  --output "$DATASET" --resume --gdb
```

Legacy collection recovery state is recognized without resetting its counters. Use the original raw collection root for resume; published dataset releases are training inputs, not collection roots. See [dataset cards and manual release instructions](docs/datasets/README.md).

---
## V. Train the Perception Model

Training reads saved data, requires CUDA, and does **not** require CARLA. Set `EC518_DATA_ROOT` to a verified complete dataset. The production profiles reject incomplete datasets.

**Stage 1: vehicle BEV pretraining**

```bash
export PYTHONPATH="$PWD/av_rig_design:$PWD/av_rig_design/cross_view_transformers"
export TORCH_HOME="$PWD/.cache/torch"
export EC518_DATA_ROOT="$PWD/datasets/my_multitask_dataset"
export EC518_TRAIN_OUT="$PWD/outputs/stage1"
mkdir -p "$EC518_TRAIN_OUT"
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage1
```

**Stage 2: three-task fine-tuning**, after validating a Stage 1 checkpoint:

```bash
export EC518_STAGE1_CHECKPOINT="/absolute/path/to/stage1/<run-id>/checkpoints/model.ckpt"
export EC518_STAGE2_OUT="$PWD/outputs/stage2"
mkdir -p "$EC518_STAGE2_OUT"
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage2
```

Use the **same training samples** in both stages. Stage 2 adds lane and signal supervision. Unknown lane cells and confirmed signal absence are masked; eligible red/yellow/green signals remain supervised even when invisible or their visibility is unknown. Variable camera counts currently require batch size 1. The Stage 1 and Stage 2 commands are prepared workflows, **not verified production runs**.

To inspect a profile without training, append `--cfg job --resolve`. To resume, append `experiment.resume_checkpoint=/absolute/path/to/full-training.ckpt` to the appropriate stage command, keeping its original training configuration.

New native checkpoints record versioned optimizer parameter identity and initialized-state inventory. Resume checks names, ordering, groups, tensor contracts, Adam moments, optimizer options, and scheduler consistency before loading state. Legitimately unused parameters may have no optimizer state.

Older checkpoints without this metadata require an independently verified original parameter mapping and initialized-state inventory. For exact continuation, supply a trusted JSON attestation with `+experiment.legacy_optimizer_attestation=/absolute/path/to/verified-attestation.json`. Its [schema and validation](av_rig_design/cross_view_transformers/cross_view_transformer/model/model_module.py) bind the mapping to the checkpoint's SHA-256 and record original-source verification and provenance. The declaration is trusted evidence, not something to generate by guessing from the current model, numeric IDs, or tensor shapes. Missing or incompatible evidence stops full-state resume. Existing checkpoint files are never rewritten; weights-only loading and Stage 1 → Stage 2 transfer remain available.

---
## VI. Camera design

**Vehicle-only DISeR-style baseline** (requires the local CARLA server):

```bash
OMP_NUM_THREADS=2 python -B av_rig_design/env.py \
  av_rig_design/configs/vehicle_baseline_224x400.yaml
```

This runs a bounded six-decision vehicle-only PPO episode. Choose a fresh `log_dir` in the configuration for each run.

**Check three-task Experiment A/B configurations** (no CARLA or training):

```bash
python -B av_rig_design/shared_experiment.py \
  av_rig_design/configs/shared_experiment_a.yaml --objective joint
python -B av_rig_design/shared_experiment.py \
  av_rig_design/configs/shared_experiment_b.yaml --objective signal
```

Experiment A has one placement decision and permits up to one camera; Experiment B has six decisions and permits up to six. The presence action can leave a rig empty. Both accept `vehicle`, `signal`, and `joint`. **These commands validate configurations; they do not launch the three-task PPO experiments.**

For a bounded development run, prepare a settings JSON declaring the trained Stage 2 PM, its retained Stage 1 policy initializer, TRAIN/design-validation scene panels, annotation mode, devices, update budget, fresh output directory, and exclusive server ownership. Paths must be absolute; `resume` is null for a new run or the prior paired checkpoint directory. The required fields and validation are in [load_run_settings](av_rig_design/shared_experiment.py); [runner tests](tests/test_shared_experiment.py) include a small fixture example. Canonical mode requires an explicitly reviewed artifact; collection does not create that contract automatically.

Check those inputs on CPU without simulator RPC:

```bash
python -B av_rig_design/shared_experiment.py \
  av_rig_design/configs/shared_experiment_b.yaml --objective joint \
  --run-settings=/absolute/path/run-settings.json
```

After allocating the server declared in the settings (outside collection ports 2040–2042), execute the bounded run:

```bash
OMP_NUM_THREADS=2 python -B av_rig_design/shared_experiment.py \
  av_rig_design/configs/shared_experiment_b.yaml --objective joint \
  --run-settings=/absolute/path/run-settings.json --execute
```

The runner uses that existing server and saves paired policy/PM checkpoints plus a transition ledger under the declared output. For continuation, use a new output directory and the prior checkpoint as `resume`; increase cumulative `stop_timesteps` within the unchanged PM horizon and profile budget, keeping the original chunk size, PM schedule, profile, and input identities. Research comparisons require a useful common PM initializer. This entry point does not perform final rig selection, equal adaptation, or TEST evaluation.

---
## VII. Tests

The default regression suite uses CPU fixtures and requires no CARLA server. CUDA operator tests are opt-in and require a coordinated GPU window:

```bash
OMP_NUM_THREADS=2 EC518_RUN_CUDA_TESTS=0 CUDA_VISIBLE_DEVICES='' \
  python -B -m unittest discover -s tests -v
```

## Repository notes

- `master`: dataset collection/recovery, shared perception, PPO, training, and evaluation.
- `multitask-data`: collection development branch; a separate worktree is not required.
- `diser-repro`: independent vehicle-only DISeR reconstruction.

Main code is in `av_rig_design/`; tests are in `tests/`. Local `assets/`, `datasets/`, and `outputs/` are not committed to Git. The [reference collection notes](av_rig_design/configs/multitask_reference/README.md) describe the shipped geometry assets; [dataset documentation](docs/datasets/README.md) covers manual releases.
