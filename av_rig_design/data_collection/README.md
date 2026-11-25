# Data collection

## Purpose

Collect, resume and verify the EC518 vehicle, lane-marking and governing-signal dataset. One sample contains one synchronized scene, its complete rig of **1–6 RGB images**, calibration **K/E**, and all three labels.

The [randomized six-camera DISeR reconstruction](../../docs/diser_six_collection.md) has its own collection command, moving traffic, manifests and TRAIN/VAL split.

## Architecture

<!-- BEGIN EC518 ARCHITECTURE -->
```mermaid
%% Canonical README diagram. Run python docs/update_architecture.py --write after editing.
flowchart TB
    SIM["CARLA scenes and labels"]
    DATA["Dataset collection<br/>saved TRAIN / VAL / TEST"]
    STAGES["Supervised training<br/>Stage 1 vehicle CVT → Stage 2 three-task PM"]
    PM["PM inference<br/>RGB + calibration → vehicle / lane / signal"]
    CD["Camera Designer<br/>camera rig actions"]
    LOOP["Shared execution<br/>separate DV then TRAIN captures"]
    SCORE["Frozen DV scoring<br/>vehicle / signal / joint reward"]
    FIT["TRAIN-only PM updates<br/>all three supervised losses"]
    PPO["PPO policy updates<br/>after a completed rollout"]
    EVAL["Held-fixed DV comparisons<br/>fixed / random / supplied rigs"]
    FINAL["Common-initializer adaptation → TEST<br/>pending research workflow"]

    SIM --> DATA
    DATA -->|TRAIN only| STAGES
    STAGES -->|initial weights| PM
    CD -->|rig| LOOP
    LOOP -->|apply rig and capture| SIM
    SIM -->|RGB, calibration and separate targets| LOOP
    LOOP -->|DV RGB and calibration| PM
    PM -->|DV predictions| SCORE
    LOOP -->|DV targets| SCORE
    SCORE -->|reward, then fit| FIT
    LOOP -->|TRAIN inputs and targets| FIT
    FIT -->|updated PM weights| PM
    FIT -->|rewarded transitions| PPO
    PPO -->|updated policy| CD
    LOOP -->|next DV RGB + calibration| CD
    PM -->|frozen predictions| EVAL
    EVAL -. selected rig .-> FINAL
    STAGES -. common initializer .-> FINAL
    DATA -. held-out TEST .-> FINAL

    classDef default fill:#edf0f3,stroke:#8a929b,color:#35404c
    classDef focus fill:#173e68,stroke:#0d2947,color:#ffffff
    classDef pending fill:#edf0f3,stroke:#8a929b,color:#35404c,stroke-dasharray:5 4
    class FINAL pending
    class DATA focus
```
<!-- END EC518 ARCHITECTURE -->

## Files

| File | Responsibility |
| --- | --- |
| [workflow.py](workflow.py) | Public new/resume/status/verify interface, atomic initialization and serial split collection |
| [collector.py](collector.py) | Deterministic scheduling, exclusive writer lease, atomic sample persistence, manifest admission and managed server/worker recovery |
| [capture.py](capture.py) | Current-frame RGB/calibration/label capture, actor and signal restoration, and a separate bounded label-pilot CLI |
| [release.py](release.py) | Explicit preparation of a separate immutable publication view |
| [../collect_dataset.sh](../collect_dataset.sh) | Launcher for the workflow using the checkout's Python and CARLA paths |
| [../configs/multitask_dataset.yaml](../configs/multitask_dataset.yaml) | Default generation settings |
| [../configs/multitask_reference/](../configs/multitask_reference/) | Frozen catalogs, approved lane reviews and validity masks copied into each new dataset |

## Workflow and settings

Sample counts are not image counts. This static-scene collection is an EC518 research extension, rather than an exact reproduction of DISeR's moving-traffic recipe.

The workflow initializes saved configuration, catalogs, reviews, manifests and recovery state before capture. Its manager owns CARLA and starts one isolated worker at a time. A worker positions the ego at a frozen approach, spawns **15 stationary NPC vehicles**, and disables vehicle physics. It does not drive the ego with Autopilot. Vehicle labels include those NPCs and static map vehicle components, excluding ego.

Camera rigs are random but reproducible. Each sample draws six candidate placement decisions and six pose/FoV values per candidate, retaining positive placement decisions and resampling an empty rig. Camera count follows a binomial distribution conditioned on at least one camera, rather than a uniform count distribution. Rig, scene and signal-phase random streams are separate. Every ten-scene block has nine governed scenes, three for each red/yellow/green phase, and one confirmed absence. These are scheduled scenes, **not matched R/Y/G counterfactual captures of one layout**. Complete split targets must preserve whole ten-scene blocks.

| Setting | Default |
| --- | --- |
| TRAIN / validation / TEST | **25,000 Town03_Opt / 1,500 Town05_Opt / 1,500 Town04_Opt** samples, using 8 / 4 / 4 frozen approaches |
| RGB and calibration | uint8 `[N,3,224,400]`, measured intrinsics `[N,3,3]` and CVT extrinsics `[N,4,4]` |
| Camera position, metres | x **[−2.090605, 2.090605]**, y **[−0.997059, 0.997059]**, z **[1.385296, 1.885296]**, in CARLA ego coordinates |
| Camera angles, degrees | pitch **[−20, 20]**, yaw **[−180, 180]**, FoV **[50, 120]**, roll **0** |
| Random streams | Rig seed **2022**, scene seed **42** plus split stride **1,000,000** and sample index, phase seed **2023** |
| Scene | 15 NPCs within 50 m, sampled four-wheel blueprints and colors, plus static map vehicles and 15 categorical weather settings |
| Capture timing | Exclusive synchronous ticks at **0.05 s**, five warmup ticks followed by the admitted tick, with rendering enabled |
| BEV grid | **200 × 200**, covering **100 × 100 m** at 0.5 m/cell |
| Runtime | Local RPC **2040** and adjacent endpoints, batches of at most **500**, free-disk floor **20 GiB** |

The capture checks RGB, semantic/depth sensors, teacher observations, vehicle poses and labels against the admitted frame. The 2048 × 2048 teacher cameras supply annotation evidence only. They are not PM inputs. PM prediction inputs are RGB and calibration.

| Supervision | Meaning |
| --- | --- |
| `bev` | Vehicle occupancy, including spawned NPCs and static map vehicle components, excluding ego |
| `lane_bev`, `lane_valid` | Painted lane markings and known-cell support. Unobserved cells remain unknown. Frozen reviewed negative masks and coverage floors are mandatory for bulk admission |
| `signal_state`, `signal_eligible` and metadata | Red=0, yellow=1, green=2, confirmed absence=−1. Presence validity, projection validity and visibility are separate. A governed case remains eligible when its light is outside the images or occluded |

## Usage

Run from the repository root after the [environment setup](../../README.md). The launcher defaults to `.venv/bin/python` and `assets/carla/0.9.15`. Override these with `EC518_PYTHON` and `EC518_CARLA_ROOT`, or pass `--carla-root`. **Do not start a manual CARLA server for the workflow.** Stop any manual pilot server before managed collection so the runs do not compete for the world or GPU.

Choose one mode at a time:

```bash
DATASET="$PWD/datasets/ec518_multitask"

bash av_rig_design/collect_dataset.sh --new --output "$DATASET"
bash av_rig_design/collect_dataset.sh --resume --output "$DATASET"
bash av_rig_design/collect_dataset.sh --status --output "$DATASET"
bash av_rig_design/collect_dataset.sh --verify --output "$DATASET"
```

Omitting `--output` selects the stable default `datasets/ec518_multitask/`. `--new` refuses an occupied dataset. Append `--initialize-only` to `--new` to install empty dataset metadata without CARLA, or to `--resume` to check saved metadata without capture. `--status` reads manifest progress without connecting to CARLA. Verification also works offline, but it takes the dataset lease, reads payloads, writes split verification reports and backs up existing reports. A valid partial collection exits **1** because it is incomplete. That exit alone does not mean corruption.

For an existing collection, pass its physical dataset root for resume, status or verification. For the completed 25k dataset, use `--output "$PWD/datasets/20261115_multitask_pretrain_25k"`. Resume uses the saved plan, validates checksums and deterministic identities, and can adopt complete orphan samples. It preserves existing sample bytes, scene/rig seeds, provenance and retry counters. Do not reset recovery state or change the saved configuration to bypass a failure. Scientific, I/O, provenance and cleanup failures stop collection. Native recovery has persistent per-index and total budgets.

[admit_preserved.py](admit_preserved.py) admits explicitly approved preserved captures once under the writer lease. [lane_amendment.py](lane_amendment.py) pins separate approvals for `train-0013244` (frame 40895, 465 added cells) and `train-0019503` (frame 77436, 522 added cells). Each approval requires its original review, rejected NPZ, teacher RGB and exact added-mask hashes. Keep those source files and amendment evidence with the dataset for native verification. All live captures use the frozen split review.

Use `--config` and `--port` when creating a new dataset. Changed geometry needs matching reviewed references, and resume refuses configuration or port changes. `--batch-size` controls the owned-server batch limit. Optional `--gdb` records native stacks using an installed debugger and matching symbols.

Keep recovery evidence under the dataset's `collection-logs/` directory. Its episode names and recovery timestamps stay **UTC**. New automatic diagnostic run names use **America/New_York** time as described in the [output conventions](../../docs/output_conventions.md). The separate label pilot in `capture.py` is not a production resume command.

Release preparation requires a separate explicit destination. Its hardlinks share source payload inodes, so never edit or chmod a prepared payload. See the [dataset guide](../../datasets/README.md) and `python -m av_rig_design.data_collection.release --help` for the publication interface.

Bounded checks do not establish unattended overnight reliability. See [verification and remaining limits](../../docs/verification.md) for measured scope and unresolved native failures.
