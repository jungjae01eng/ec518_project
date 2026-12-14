# PPO camera designer

## Overview

The camera designer proposes a physical camera rig through sequential PPO actions. This package owns action bounds, rewards, calibrated policy features and paired checkpoint adapters; the PPO algorithm stays in the vendored [Stable Baselines implementation](../stablebaselines3/ppo/ppo.py). Use the [pipeline runner](../pipeline/README.md#mucar-v3-fresh-scene-protocol) for execution.

## Files

| File | Responsibility |
| --- | --- |
| [space.py](space.py) | Native A/B action bounds and physical rig validation |
| [rewards.py](rewards.py) | Vehicle, lane, signal and joint reward calculations |
| [policy_features.py](policy_features.py) | CVT RGB/calibration encoder for PPO observations |
| [ppo.py](ppo.py) | Complete-rollout chunks and paired policy/PM checkpoints; retained baseline callback |

## Implementation

### Camera actions and rewards

Actions are clipped to `[-1,1]` and mapped linearly to physical bounds. The placement component maps to `[0,1]`: greater than0.5 adds a camera, equivalent to a **strictly positive normalized gate**. Other gate values skip placement. Six decisions permit at most six cameras, including zero-camera episodes. Pose/FoV components of a skipped action do not add a camera.

| Property | Experiment A | Experiment B |
| --- | --- | --- |
| Action order | placement, z, pitch, FoV | placement, x, y, z, pitch, yaw, FoV |
| Decisions per episode in the EC518 shared runner | 1 | 6 |
| Camera capacity | 1 | 6 |
| x / y, metres | fixed `1.72200568478` / `-0.00475453292289` | `±2.090605` / `±0.997059` |
| z, metres | `0.99491291905` to `1.99491291905` | `1.385296` to `1.885296` |
| Pitch / yaw, degrees | `±20` / fixed `0` | `±20` / `±180` |
| FoV / roll, degrees | `50` to `120` / fixed `0` | `50` to `120` / fixed `0` |

| Objective | Reward |
| --- | --- |
| `vehicle` | Pooled vehicle IoU |
| `lane` | Pooled lane-paint IoU on known cells |
| `signal` | Correct eligible governing signals / all eligible governing signals |
| `joint` | `w_vehicle * vehicle_IoU + w_signal * signal_accuracy + w_lane * lane_IoU`, with no automatic weight normalization |

V3 uses ExperimentB's action domain and vehicle IoU alone. Its reward is the current fresh TRAIN capture scored before PM fitting; development references never supply PPO reward. Historical shared-panel profiles use design-validation rewards and retain all three PM losses. Reward weights and supervised-loss coefficients are separate controls; multi-task V3 profiles are not execution-qualified.

### Policy features and checkpoints

`BEVFeatureExtractor` consumes ordered RGB plus matching intrinsics/extrinsics and the actual camera count. Mixed-count minibatches are grouped by real views so padded views never enter CVT; empty rigs produce zero features. The policy owns its encoder separately from the PM, including BatchNorm buffers. Ground-truth targets are not policy inputs.

`learn_multitask_chunk` requires complete rollout boundaries. `save_multitask_checkpoint` / `load_multitask_checkpoint` pair `policy.zip`, `training.pt` and `checkpoint.json`, retaining policy/PM optimizers, scheduler, FIFO, provider/environment and software RNG state. Source/configuration/device guards remain strict. V3 saves and verifies each pair before optional development evaluation; an evaluation failure can leave a complete pair in an incomplete run. See [recovery](../pipeline/README.md#development-evaluation-and-recovery).

The `models` compatibility export and serialized class identity remain required by historical checkpoints; they are not duplicate trainable implementations.

## Usage

From the repository root in the configured environment, this API example validates a native one-camera rig without constructing a model or contacting CARLA:

```python
from av_rig_design.camera_design.space import camera_action_spec, validate_rig

ranges, fixed = camera_action_spec(single_cam=True)
rig = validate_rig([[fixed["x"], fixed["y"], 1.5, 0.0, fixed["yaw"], 90.0]], single_cam=True)
```

Inspect the V3 profile without capture or model construction:

```bash
python -B -m av_rig_design.pipeline.experiment av_rig_design/configs/mucar_v3_vehicle.yaml
```

Use the [pipeline guide](../pipeline/README.md) to prepare/admit settings and explicitly launch bounded PPO. Fixed/random reference evaluation is distinct from random search: report every sampled valid rig, while best-of-random selection requires separate development selection and untouched TEST evaluation.

## Verification

Commands are parser/source-checked; these tests use CPU fixtures rather than live CARLA:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -B -m unittest tests.camera_design.test_policy_features tests.pipeline.test_checkpoint -v
```

<details>
<summary>Historical shared-panel architecture (V3 uses fresh TRAIN reward)</summary>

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
    class CD,PPO focus
```
<!-- END EC518 ARCHITECTURE -->
</details>

## Related documentation

- [Environment and assets](../../README.md)
- [Experiment runner and recovery](../pipeline/README.md)
- [Perception training](../perception/README.md)
- [Evaluation metrics](../evaluation/README.md)
