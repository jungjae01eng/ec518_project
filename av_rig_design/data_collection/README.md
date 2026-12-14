# Data collection

## Overview

The managed workflow collects, resumes and verifies synchronized vehicle, lane-marking and governing-signal samples. One sample contains a complete 1–6-camera rig, RGB/calibration and separate supervision targets. Existing prepared datasets may be used directly; a fresh clone contains configuration/reference assets, not dataset payloads.

## Files

| File | Responsibility |
| --- | --- |
| [workflow.py](workflow.py) | Canonical new/resume/status/verify CLI and serial split orchestration |
| [collector.py](collector.py) | Deterministic sampling, writer lease, atomic samples/manifests and bounded native recovery |
| [capture.py](capture.py) | Exact-frame sensors/labels, actor and signal restoration; separate label-pilot CLI |
| [release.py](release.py) | Separate immutable publication view, never a resume directory |
| [../collect_dataset.sh](../collect_dataset.sh) | Shell wrapper around the same workflow |
| [../configs/multitask_dataset.yaml](../configs/multitask_dataset.yaml) | Current variable-camera dataset configuration |
| [../configs/multitask_reference/](../configs/multitask_reference/) | Frozen catalogs, lane reviews and validity masks |
| [diser_25k_launcher.py](diser_25k_launcher.py), [diser_capture.py](diser_capture.py) | Historical randomized six-camera collection with source-pinned admission |
| [admit_preserved.py](admit_preserved.py), [lane_amendment.py](lane_amendment.py) | Required admission/provenance for specifically reviewed historical samples |

## Implementation

Three acquisition paths must remain distinct:

| Path | Scenes and labels | Entry point |
| --- | --- | --- |
| Current variable-camera multi-task collection | Frozen approaches, static ego/15 NPCs, NPC plus static-map vehicle labels; lane/signal supervision | `workflow.py` |
| Historical randomized six-camera DISeR reconstruction | Moving traffic and its frozen acquisition protocol | [Historical guide](../../docs/diser_six_collection.md) |
| V3 online PPO | Fresh TRAIN scenes, NPC-only vehicle labels, no bulk dataset generation | [Fresh provider](../simulation/README.md) and [pipeline](../pipeline/README.md#mucar-v3-fresh-scene-protocol) |

The variable-camera workflow initializes saved configuration, reviews, manifests and recovery state before capture. Its manager owns CARLA and starts one isolated worker at a time. Ego/NPC physics are disabled for the static scene. Scene, rig and signal-phase random streams are separate. Six candidate placement gates produce a binomial camera count conditioned on at least one camera, rather than a uniform count distribution.

Every ten-scene block schedules nine governed cases (three per red/yellow/green state) and one confirmed absence. These are separate scenes, not matched signal-state counterfactuals. Split targets must retain complete ten-scene blocks.

| Setting | Bundled default |
| --- | --- |
| TRAIN / VAL / TEST | 25,000 Town03_Opt / 1,500 Town05_Opt / 1,500 Town04_Opt samples; 8 / 4 / 4 frozen approaches |
| RGB / calibration | uint8 `[N,3,224,400]`; intrinsics `[N,3,3]`; CVT extrinsics `[N,4,4]` |
| Vehicle/lane BEV | 200×200; 100×100 m; 0.5 m/cell |
| Camera bounds | x ±2.090605 m, y ±0.997059 m, z 1.385296–1.885296 m; pitch ±20°, yaw ±180°, FoV 50–120°, roll 0° |
| Random streams | Rig 2022; scene 42 + split stride 1,000,000 + sample index; phase 2023 |
| Acquisition | 15 stationary NPCs within 50 m, 0.3 m spawn clearance, categorical weather |
| Timing | Synchronous 0.05 s ticks; five warmup ticks then admitted frame; rendering enabled |
| Managed resources | Local RPC 2040 plus adjacent endpoints; at most 500 samples/server batch; 20 GiB free-disk floor |

RGB, teacher sensors, vehicle poses and labels must match the admitted frame. Independent 2048×2048 semantic/depth cameras provide annotation evidence only. Prediction inputs are RGB and calibration.

| Target | Meaning |
| --- | --- |
| `bev` | NPC and static-map vehicle occupancy, excluding ego |
| `lane_bev`, `lane_valid` | Painted lane markings and known-cell support; unobserved cells remain unknown |
| `signal_state`, `signal_eligible` | Red=0, yellow=1, green=2; absence=−1/ineligible; a governed signal remains eligible when invisible |

See [dataset formats and provenance](../../datasets/README.md) for manifests, payload keys and prepared dataset inventory. Counts here are configuration targets, not a claim of completed acquisition.

## Usage

Run from the repository root in the [documented environment](../../README.md). Source/parser-checked commands follow; this documentation review executes only help and offline tests, not collection.

For an existing dataset, inspect it first; do not regenerate it:

```bash
DATASET="$PWD/datasets/ec518_multitask"  # replace with the physical prepared dataset root
python -B -m av_rig_design.data_collection.workflow --status --output "$DATASET"
```

Only if collecting new data, use an absent/empty destination. This workflow starts its own CARLA server: do not point it at a separately running V3 server.

```bash
export EC518_CARLA_ROOT="$PWD/assets/carla/0.9.15"
python -B -m av_rig_design.data_collection.workflow \
  --config av_rig_design/configs/multitask_dataset.yaml \
  --output "$DATASET" --port 2040 --new
```

To continue that same dataset, preserve the saved plan, catalogs, review evidence, payloads and recovery counters:

```bash
python -B -m av_rig_design.data_collection.workflow --output "$DATASET" --resume
```

`--new --initialize-only` installs metadata without RPC; `--resume --initialize-only` checks saved metadata without capture. Resume refuses changed configuration/ports and symlink roots. Native retries have persistent budgets; scientific, I/O, provenance or cleanup failures stop collection. Never reset counters to bypass a failure.

The optional shell wrapper selects `.venv/bin/python` and `assets/carla/0.9.15` by default; override them with `EC518_PYTHON` and `EC518_CARLA_ROOT`. Direct module invocation uses the activated Python. `--batch-size` accepts 1–500; `--gdb` requires a separately installed debugger. The label-pilot CLI is not a production-resume command.

## Verification

Run dataset verification while collection is stopped:

```bash
python -B -m av_rig_design.data_collection.workflow --output "$DATASET" --verify
```

This is offline but takes the writer lease, reads payloads and writes/backups split verification reports. A valid partial dataset exits 1 because its target is incomplete. Preserve `collection-logs/`, original UTC timestamps and all amendment evidence for native verification. Historical six-camera commands remain subject to their frozen source gate; current V3 changes do not authorize bypassing it.

Safe CLI inspection:

```bash
python -B -m av_rig_design.data_collection.workflow --help
python -B -m av_rig_design.data_collection.release --help
```

Both help commands were execution-checked without RPC. Release preparation requires a separate destination and reviewed dataset card. Its hardlinks share payload inodes: never edit/chmod a prepared payload. Use the [release procedure](../../datasets/README.md), not a publication directory, for provenance-aware distribution.

## Related documentation

- [Simulation contracts and lifecycle](../simulation/README.md)
- [Dataset inventory and publication](../../datasets/README.md)
- [Historical six-camera acquisition](../../docs/diser_six_collection.md)
- [Verification scope and limits](../../docs/verification.md)

<details>
<summary>Shared multi-task architecture</summary>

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

</details>
