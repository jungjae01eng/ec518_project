# Multi-Task Camera Configuration Design for Autonomous Driving

We extend [DISeR](https://github.com/tzofi/diser) to design camera configurations for **vehicle BEV segmentation, lane-marking BEV segmentation, and governing traffic-signal recognition**. A PPO Camera Designer selects camera rigs in CARLA. A shared Perception Model (PM), built on [Cross-View Transformers (CVT)](https://github.com/bradyz/cross_view_transformers), predicts the three tasks from RGB images and camera calibration.

**Workflow.** Collect labeled scenes → pretrain vehicle CVT (Stage 1) → train the three-task PM (Stage 2) → optimize camera rigs with PPO → compare fixed, random, and optimized rigs.

**Current status.** Core interfaces and bounded integration tests are verified. Full perception training and final held-out camera-design comparisons remain pending. See [verification](docs/verification.md) for the precise scope.

**Papers.** [Project proposal](docs/papers/project_proposal.pdf) · [DISeR paper](docs/papers/diser.pdf) · [DISeR citation](docs/papers/diser.bib)

---
## Architecture and repository structure

| Directory | Responsibility |
| --- | --- |
| [`av_rig_design/perception/`](av_rig_design/perception/README.md) | Shared PM, task heads, losses, Stage 1/2 integration |
| [`av_rig_design/camera_design/`](av_rig_design/camera_design/README.md) | Camera actions, PPO features, rewards |
| [`av_rig_design/simulation/`](av_rig_design/simulation/README.md) | CARLA, calibration, synchronized capture, annotations |
| [`av_rig_design/data_collection/`](av_rig_design/data_collection/README.md) | Dataset collection, validation, recovery, releases |
| [`av_rig_design/pipeline/`](av_rig_design/pipeline/README.md) | Shared PM/PPO execution and checkpoint continuation |
| [`av_rig_design/evaluation/`](av_rig_design/evaluation/README.md) | Task metrics and controlled rig comparisons |
| [`av_rig_design/configs/`](av_rig_design/configs/) | Dataset and experiment configurations |
| [`av_rig_design/cross_view_transformers/`](av_rig_design/cross_view_transformers/README.md) | Adapted CVT implementation and native training entry point |
| `av_rig_design/stablebaselines3/` | Pinned PPO implementation |
| [`datasets/`](datasets/README.md) · [`tests/`](tests/README.md) · `outputs/` · `docs/` | Data, regression tests, generated runs, and documentation |

<!-- BEGIN EC518 ARCHITECTURE -->
```mermaid
%% Grouped overview. Keep docs/architecture.mmd and folder README copies in sync.
flowchart TB
    subgraph DATA["1. DATA COLLECTION"]
        direction LR
        SCENES["CARLA scenes<br/>randomized camera rigs"] --> DATASET["Saved datasets<br/>TRAIN / VAL / TEST"]
    end

    subgraph TRAIN["2. SUPERVISED PERCEPTION TRAINING"]
        direction LR
        STAGE1["Stage 1<br/>vehicle BEV CVT"] --> STAGE2["Stage 2<br/>vehicle, lane, signal PM"]
    end

    subgraph SEARCH["3. CAMERA OPTIMIZATION · PPO ROLLOUT"]
        direction LR
        DESIGNER["Camera Designer<br/>PPO proposes a rig"] --> CAPTURE["CARLA<br/>separate DV and TRAIN captures"]
        CAPTURE --> PREDICT["PM inference<br/>DV RGB + calibration"]
        PREDICT --> REWARD["DV reward<br/>vehicle / signal / joint"]
        REWARD -->|rollout rewards| POLICY["PPO update<br/>after rollout"]
        POLICY -->|next rig| DESIGNER
        CAPTURE -->|TRAIN inputs + labels| PMUPDATE["Supervised PM update<br/>TRAIN only"]
        REWARD -->|score before fit| PMUPDATE
        PMUPDATE -->|new PM weights| PREDICT
    end

    subgraph EVAL["4. CAMERA-RIG EVALUATION"]
        direction LR
        REFERENCE["Fixed / random / selected rigs<br/>matched DV comparison"] -.-> FINAL["Equal PM adaptation + TEST<br/>planned final study"]
    end

    DATASET -->|TRAIN| STAGE1
    STAGE2 -->|PM initialization| PREDICT
    DATASET -.->|held-out TEST| FINAL

    classDef carla fill:#E5EBF0,stroke:#6C7B89,color:#273746,stroke-width:1.5px
    classDef dataset fill:#D9F0E9,stroke:#147E6A,color:#164F43,stroke-width:1.5px
    classDef pm fill:#DCEAF9,stroke:#285E98,color:#193E68,stroke-width:1.5px
    classDef ppo fill:#EAE1F6,stroke:#7447A2,color:#49306D,stroke-width:1.5px
    classDef metric fill:#FCEACB,stroke:#B6771E,color:#75490F,stroke-width:1.5px
    classDef pending fill:#F5F6F8,stroke:#808993,color:#444E58,stroke-dasharray:5 4

    class SCENES,CAPTURE carla
    class DATASET dataset
    class STAGE1,STAGE2,PREDICT,PMUPDATE pm
    class DESIGNER,POLICY ppo
    class REWARD,REFERENCE metric
    class FINAL pending

    style DATA fill:#F0F9F6,stroke:#147E6A,stroke-width:2px
    style TRAIN fill:#F0F5FC,stroke:#285E98,stroke-width:2px
    style SEARCH fill:#F8F3FD,stroke:#7447A2,stroke-width:2px
    style EVAL fill:#FFFAF0,stroke:#B6771E,stroke-width:2px
```
<!-- END EC518 ARCHITECTURE -->

**Diagram guide.** Green shows datasets, blue shows the PM, purple shows PPO camera optimization, and amber shows evaluation. **DV** means design-validation. DV rewards are computed before each TRAIN-only PM update, while PPO updates after a rollout. Dashed arrows indicate the planned held-out TEST study.

The folder guides highlight their own component in this shared architecture. See the [source guide](av_rig_design/README.md) for compatibility modules and the [change review](docs/change_review.md) for implementation decisions.

---
## I. Setup

The validated development environment is shown below. The Conda installation recipe is provided for new Linux checkouts but has **not** been retested from a clean install.

| Component | Validated environment |
| --- | --- |
| OS | Ubuntu 24.04 LTS |
| Python | 3.10.22 |
| PyTorch | 1.11.0, CUDA 11.3 |
| CARLA | 0.9.15 |
| GPU | NVIDIA RTX A2000, 12 GB |
| Driver | NVIDIA 595.99.02 |
| Local environment | uv-managed `.venv` |

Clone the repository, then **create and activate the Python environment** used to run the project.

```bash
git clone https://github.com/jungjae01eng/ec518_project.git
cd ec518_project
conda env create -f environment.yaml
conda activate ec518
python -m pip install --no-deps -r av_rig_design/requirements-baseline.lock.txt
```

The Conda commands create and activate the `ec518` environment. The final command installs pinned Python packages without automatically installing additional dependencies (`--no-deps`).

On the development machine, activate `.venv` instead. Check required imports before running a workflow.

```bash
source .venv/bin/activate  # Existing development machine only
python -c "import carla, cv2, gym, torch, torchvision, pytorch_lightning, torchmetrics; print('Imports OK')"
```

| Asset | Local destination | Used for |
| --- | --- | --- |
| [CARLA 0.9.15](https://carla.readthedocs.io/en/0.9.15/start_quickstart/) | `assets/carla/0.9.15/` | Simulation and data collection |
| [CVT vehicle weights](https://www.cs.utexas.edu/~bzhou/cvt/cvt_nuscenes_vehicles_50k.ckpt) | `assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt` | Vehicle-only baseline |
| ImageNet EfficientNet weights | Automatically cached under `TORCH_HOME` | Stage 1 initialization |

A working NVIDIA/Vulkan installation is required for CARLA rendering. Run commands from the repository root with the environment activated, unless noted. Replace placeholders such as `<NAME>`, `<RUN_ID>`, and `<RUN_SETTINGS>` with your own values. Other paths follow the repository defaults.

---
## II. Start CARLA (optional)

**Manual startup** is needed for the vehicle-only baseline. The dataset collector starts its own CARLA server, so skip this step for collection and stop any manually started server before running the collector.

```bash
# Terminal 1
cd assets/carla/0.9.15
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  ./CarlaUE4.sh -RenderOffScreen -quality-level=Low \
  -ResX=320 -ResY=180 -nosound -unattended -carla-rpc-port=2000
```

The Vulkan ICD path depends on your machine. The vehicle baseline uses port `2000`, managed collection reserves `2040–2042`, and camera-design runs need a separate server and ports.

---
## III. Collect the three-task dataset

Each sample is one synchronized scene with **1–6 cameras**, RGB and calibration, and vehicle, lane, and signal targets. Scene approaches and randomized rig configurations are specified by the [collection configuration](av_rig_design/configs/multitask_dataset.yaml) and [reviewed references](av_rig_design/configs/multitask_reference/README.md).

For the separate six-camera DISeR pretraining run, use `./scripts/start_diser_25k.sh`. It starts CARLA and collects one record per independently seeded trajectory, targeting 25,000 TRAIN records in Town03_Opt. Confirmed CARLA capture crashes have bounded automatic retries with saved history. The [six-camera guide](docs/diser_six_collection.md) covers retry limits, preflight, status, resume and optional VAL collection.

| Split | CARLA map | Target scenes |
| --- | --- | ---: |
| TRAIN | `Town03_Opt` | 25,000 |
| Validation | `Town05_Opt` | 1,500 |
| Held-out TEST | `Town04_Opt` | 1,500 |

**Start a new collection.** Replace `<NAME>` with a unique folder name, such as `experiment_01`. The commands below reuse `$DATASET`, which points to that directory. Run them in the same terminal, or set `DATASET` again after opening a new shell. Keep ports `2040–2042` free.

```bash
export EC518_CARLA_ROOT="$PWD/assets/carla/0.9.15"
DATASET="$PWD/datasets/<NAME>"
OMP_NUM_THREADS=2 python -B -m av_rig_design.data_collection.workflow \
  --config av_rig_design/configs/multitask_dataset.yaml \
  --output "$DATASET" --port 2040 --new
```

**Resume an existing collection.** Set `DATASET` to its original directory, using the existing folder name in place of `<NAME>`. Do not resume from a published dataset snapshot. Recovery retains saved seeds, sample IDs, and failure counters.

```bash
OMP_NUM_THREADS=2 python -B -m av_rig_design.data_collection.workflow \
  --output "$DATASET" --resume
```

**Inspect progress and verify data.** Status works while collecting. Run verification after stopping the collector.

```bash
python -B -m av_rig_design.data_collection.workflow \
  --output "$DATASET" --status
OMP_NUM_THREADS=2 python -B -m av_rig_design.data_collection.workflow \
  --output "$DATASET" --verify
```

| Option | Use |
| --- | --- |
| `--new` / `--resume` | Create a fresh collection or continue the same dataset |
| `--initialize-only` | Create an empty collection structure without launching CARLA |
| `--output` | Dataset root. The default for new runs is `datasets/ec518_multitask/` |
| `--port` | RPC base port for new collection. Three consecutive ports are reserved |
| `--batch-size` | Samples per CARLA episode, default `500` |
| `--gdb` | Optional native crash tracing |

`--verify` returns a nonzero exit code for an incomplete dataset, even when its admitted samples pass inspection. Do not clear recovery records or overwrite existing samples to force a resume. CARLA has a known native Vulkan shutdown fault, so unattended restart reliability remains unverified. See the [collection guide](av_rig_design/data_collection/README.md) and [dataset guide](datasets/README.md) for sampling, labels, verification, and recovery details.

---
## IV. Train the Perception Model

Training reads a **complete, verified dataset** and requires CUDA, but not CARLA. Stage 1 trains vehicle BEV prediction. Stage 2 initializes from Stage 1 and adds lane-marking and signal supervision.

**Stage 1. Vehicle BEV pretraining**

The command uses the completed 25k three-task dataset. For your own completed collection, set `EC518_DATA_ROOT` to its directory.

```bash
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export TORCH_HOME="$PWD/.cache/torch"
export EC518_DATA_ROOT="$PWD/datasets/20261115_multitask_pretrain_25k"
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage1
```

**Stage 2. Three-task training**

Replace `<RUN_ID>` with the Stage 1 run directory containing the checkpoint.

```bash
# Keep the exports above in the same shell.
export EC518_STAGE1_CHECKPOINT="$PWD/outputs/training/stage1/<RUN_ID>/checkpoints/model.ckpt"
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage2
```

Use the same TRAIN samples for both stages. Unknown lane cells and confirmed signal absence are masked. Eligible signal labels remain supervised even when the signal is not visible. Variable camera counts currently require batch size `1`.

| Operation | Command addition |
| --- | --- |
| Inspect a training configuration | `--cfg job --resolve` |
| Resume full training state | `experiment.resume_checkpoint=/absolute/path/to/<CHECKPOINT>.ckpt` |
| Choose an explicit run ID | `experiment.uuid=<RUN_ID>` |

Training outputs go to `outputs/training/stage1/` and `outputs/training/stage2/`, with unique Eastern Time run names. Resumption creates a **new run** and leaves the input checkpoint unchanged. Legacy full-state checkpoints require separately verified optimizer-state attestation. See the [perception guide](av_rig_design/perception/README.md) and [output conventions](docs/output_conventions.md).

---
## V. Camera design

**Vehicle-only DISeR-style baseline.** Requires a running CARLA server on port `2000`.

```bash
OMP_NUM_THREADS=2 python -B -m av_rig_design.pipeline.vehicle_baseline \
  av_rig_design/configs/vehicle_baseline_224x400.yaml
```

**Inspect Experiment A/B configurations.** These commands **do not run PPO**.

```bash
python -B -m av_rig_design.pipeline.experiment \
  av_rig_design/configs/shared_experiment_a.yaml --objective joint
python -B -m av_rig_design.pipeline.experiment \
  av_rig_design/configs/shared_experiment_b.yaml --objective signal
```

| Profile | Camera decisions | Supported objectives |
| --- | ---: | --- |
| Experiment A | 1, up to one camera | `vehicle`, `signal`, `joint` |
| Experiment B | 6, up to six cameras | `vehicle`, `signal`, `joint` |

**Run a bounded three-task experiment.** Replace `<RUN_SETTINGS>` with the name of your settings JSON file and update the absolute directory path. The file must specify PM and policy checkpoints, TRAIN and DV panels, devices, budget, a fresh output directory, and an exclusive CARLA server. See [`load_run_settings`](av_rig_design/pipeline/experiment.py) and the [runner tests](tests/pipeline/test_experiment.py) for its required schema.

```bash
# Validate settings without simulator RPC.
python -B -m av_rig_design.pipeline.experiment \
  av_rig_design/configs/shared_experiment_b.yaml --objective joint \
  --run-settings="/absolute/path/to/<RUN_SETTINGS>.json"

# Execute only after allocating the server specified in those settings.
OMP_NUM_THREADS=2 python -B -m av_rig_design.pipeline.experiment \
  av_rig_design/configs/shared_experiment_b.yaml --objective joint \
  --run-settings="/absolute/path/to/<RUN_SETTINGS>.json" --execute
```

The runner saves paired PPO/PM checkpoints and a transition ledger. For continuation, supply the prior paired checkpoint and a fresh output directory. The [pipeline guide](av_rig_design/pipeline/README.md) explains the sequence and resume contract.

**Comparisons.** [`evaluation/references.py`](av_rig_design/evaluation/references.py) supports matched DV scoring of fixed, random, and supplied rigs. Final equal-adaptation comparisons and held-out TEST evaluation remain to be completed. See the [evaluation guide](av_rig_design/evaluation/README.md).

---
## VI. Tests

The default suite uses CPU fixtures and requires no CARLA server. The CUDA operator checks are opt-in.

```bash
OMP_NUM_THREADS=2 EC518_RUN_CUDA_TESTS=0 CUDA_VISIBLE_DEVICES='' \
  python -B -m unittest discover -s tests -v
```

See [`tests/README.md`](tests/README.md) for individual categories and prerequisites.

## Repository notes

| Reference | Purpose |
| --- | --- |
| [`docs/verification.md`](docs/verification.md) | Verified functionality and unresolved limits |
| [`docs/change_review.md`](docs/change_review.md) | Major changes compared with the imported DISeR baseline |
| [`docs/output_conventions.md`](docs/output_conventions.md) | Run directories, Eastern Time naming, and retention |
| [`datasets/README.md`](datasets/README.md) | Dataset layouts, loading, and release procedures |
| [Six-camera collection](docs/diser_six_collection.md) · [Stage 1 GPU smoke test](docs/diser_six_training.md) | DISeR pretraining with six randomized mounts, one saved record per trajectory, and physical batches of 16 |

`master` is the active development branch. `diser-repro` retains the independent vehicle-only reconstruction. Local CARLA assets, dataset payloads, checkpoints, and generated outputs are not committed to Git.

## Distributed local PPO

The [two-workstation smoke instructions](docs/distributed_ppo.md) separate CARLA rendering from the PM/PPO learner and retain the existing 18-decision experiment settings. All six prescribed captures pass strict checks locally and remotely. The learner's first attempt hit a sensor timeout; the instructions include an optional shared receive deadline and sensor diagnostics for a fresh retry. A complete 18-decision learner run remains pending.
