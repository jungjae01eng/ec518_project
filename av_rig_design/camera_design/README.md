# Camera design

## Purpose

Define camera choices and rewards, build PPO policy features, and save paired PPO and perception state. The PPO algorithm itself stays in the vendored [Stable Baselines implementation](../stablebaselines3/ppo/ppo.py).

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
    class CD,PPO focus
```
<!-- END EC518 ARCHITECTURE -->

## Files

| File | Responsibility |
| --- | --- |
| [space.py](space.py) | Native A/B bounds and rig validation |
| [rewards.py](rewards.py) | Vehicle, lane, signal, and joint camera rewards |
| [policy_features.py](policy_features.py) | RGB and calibration features for the PPO policy |
| [ppo.py](ppo.py) | Complete-rollout chunks, paired checkpoints and the vehicle reward callback |

## Workflow

Each action in `[-1, 1]` maps linearly to the physical bounds below, and a camera is present only when its mapped placement value in `[0, 1]` is greater than `0.5`.
Shared profiles retain all three supervised PM losses. The base A/B profiles use coefficients `1.0` for each task; the [vehicle/lane smoke profile](../configs/shared_experiment_b_vehicle_lane_504.yaml) uses vehicle/lane/signal coefficients `1.0/0.01/0.001`. These loss coefficients are separate from the reward weights that determine which task scores reach PPO.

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

## Usage

The lightweight space API does not build a model or start CARLA:

```python
from av_rig_design.camera_design.space import camera_action_spec, validate_rig

ranges, fixed = camera_action_spec(single_cam=True)
rig = validate_rig([[fixed["x"], fixed["y"], 1.5, 0.0, fixed["yaw"], 90.0]], single_cam=True)
```

Use the [pipeline](../pipeline/README.md) to run the shared environment and the [evaluation API](../evaluation/README.md) for held-fixed references. Paired continuation uses `learn_multitask_chunk`, `save_multitask_checkpoint` and `load_multitask_checkpoint` from `ppo.py`, with one plain `DummyVecEnv`, an unchanged chunk size and a fresh checkpoint directory.

A paired bundle contains `policy.zip`, `training.pt` and `checkpoint.json`, including PM optimizer, scheduler, provider, environment and RNG state. It restores software state rather than a live CARLA world's pixels.

See the [project setup](../../README.md), [policy tests](../../tests/camera_design/test_policy_features.py) and [paired checkpoint tests](../../tests/pipeline/test_checkpoint.py).
