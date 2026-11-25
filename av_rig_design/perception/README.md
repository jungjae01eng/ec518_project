# Perception

## Purpose

Build the shared RGB perception model for vehicle BEV, lane-marking BEV and governing-signal state while retaining the inherited DISeR CVT.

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
    class STAGES,PM,FIT focus
```
<!-- END EC518 ARCHITECTURE -->

Stage 1 trains the vehicle CVT. Stage 2 retains its vehicle output and shares RGB features across calibrated BEV prediction and a signal branch: vehicle and lane heads use the deeper decoded BEV features, while a shallow spatial signal head produces per-camera logits that are averaged across views.

Prediction accepts only RGB, camera intrinsics and extrinsics. The PM supports 1–6 actual views at 224×400 and a 200×200 BEV grid. Stage 2 sums vehicle focal loss, known-cell lane focal loss and eligible-signal cross-entropy, each with coefficient 1. Lane and signal task means count supervised samples, and signal eligibility does not depend on visibility. These coefficients are independent of camera-design reward weights.

The loading paths serve different purposes:

- **Weights transfer:** `build_multitask_from_stage1` loads vehicle weights and initializes new heads. `load_multitask_from_stage2` loads all PM weights for inference or fresh adaptation. Neither restores optimizer state, and the retained Stage 1 file is still required to reconstruct Stage 2.
- **Native continuation:** `experiment.resume_checkpoint` selects a full Lightning checkpoint for model, AdamW, scheduler and loop restoration. Keep its training/source contract and retained initializer unchanged, and write results to a fresh run. Legacy checkpoints missing optimizer identity need independently verified, SHA-bound evidence under the [attestation contract](../cross_view_transformers/cross_view_transformer/model/native_checkpoint.py).
- **Paired PM snapshots:** `training.py` captures perception optimizer/scheduler state, buffers, modes and Torch RNG for the coupled camera-design checkpoint. This is a separate format from native Lightning continuation.

## Files

| File | Responsibility |
| --- | --- |
| [model.py](model.py), [losses.py](losses.py) | Shared features, three task heads, masked supervision and native loss reporting |
| [cvt.py](cvt.py) | Strict Stage 1 construction and Stage 2 weights loading with initializer provenance |
| [training.py](training.py) | One supervised update and the perception state used by paired camera-design checkpoints |
| [vehicle.py](vehicle.py) | Original vehicle-only adapter and run-local visualization |
| [diagnostics.py](diagnostics.py) | Reviewed training-pilot admission and a disposable one-update diagnostic |
| [diser_smoke.py](diser_smoke.py), [scc_diser_smoke.sh](scc_diser_smoke.sh) | Verify fixed-six pilot inputs and test one physical 16-scene update on a BU SCC A100 |
| [output.py](output.py) | Native Hydra output containment and fresh-run admission before logging or configuration writes |

## Workflow

Verify the complete dataset, train Stage 1 and inspect vehicle predictions before selecting its initializer for Stage 2. Once validated, use the Stage 2 PM as the common camera-design initializer and retain all three supervised losses across reward objectives.


## Usage

Run from the repository root after the environment and input-path setup in the [repository README](../../README.md). Set `EC518_DATA_ROOT` to a verified complete dataset and, for Stage 2, `EC518_STAGE1_CHECKPOINT` to the validated initializer.

```bash
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage1
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage2
```

Append `--cfg job --resolve` to either command to inspect configuration without training or creating a run. For example:

```bash
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage1 --cfg job --resolve
python -B -m av_rig_design.perception.diagnostics --help
OMP_NUM_THREADS=2 EC518_RUN_CUDA_TESTS=0 CUDA_VISIBLE_DEVICES='' \
  python -B -m unittest discover -s tests/perception -t tests -v
```

Default run directories are `outputs/training/stage1/<timestamp>_vehicle-bev` and `outputs/training/stage2/<timestamp>_multitask`, using `YYYYMMDD_HHMMSS` in `America/New_York`. Explicit output bases and run names remain available. Existing run directories and native multirun are refused.

The November three-task profiles above require complete TRAIN/VAL/TEST manifests with 25,000/1,500/1,500 samples. The [fixed-six reconstruction](../../docs/diser_six_training.md) has separate profiles for its own TRAIN and VAL manifests. See the [verification report](../../docs/verification.md) for the limitations of native continuation and research performance.
