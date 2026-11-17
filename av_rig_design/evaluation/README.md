# Evaluation

## Purpose

Score fixed, seeded-random and supplied rigs on matched design-validation scenes with a frozen PM. Reports compare the same camera count and protocol without fitting a model or choosing the best rig.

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
    class SCORE,EVAL focus
```
<!-- END EC518 ARCHITECTURE -->

## Files

| File | Responsibility |
| --- | --- |
| [metrics.py](metrics.py) | Pooled vehicle/lane counts, eligible-signal accuracy and visibility summaries |
| [references.py](references.py) | Reference rig sampling, frozen scoring and comparable report summaries |

## Workflow

Sample each random rig once at the fixed rig's camera count, then score every declared rig on the same ordered DV scenes and camera-independent targets.
Compare compatible reports and retain all random scores, since a random-reference average is not a best-of-random search result.

## Usage

This package exposes Python APIs rather than a separate CLI. With a loaded PM, an admitted capture provider and the checkpoint's recorded SHA-256:

```python
from av_rig_design.evaluation.references import reference_rigs, evaluate_rigs, compare_evaluations

records = reference_rigs(fixed_rig, random_count=3, seed=20261115, single_cam=True)
report = evaluate_rigs(perception, provider, records, {"sha256": checkpoint_sha256}, objective_label="joint")
comparison = compare_evaluations([report])
```

For supplied rigs, pass records with `rig_id`, `condition` and `rig` instead of generating references. Each rig is a list of `[x, y, z, pitch, yaw, FoV]` mounts within the [native A/B bounds](../camera_design/README.md), and comparisons require equal actual camera counts.

`evaluate_rigs` captures only `design_validation`, checks matched scenes and targets, and fingerprints the actual PM parameters and buffers. The caller declares the checkpoint file hash. Replay requires `allow_replay=True` and remains diagnostic rather than evidence of action-dependent rendering.

| Metric | Rule |
| --- | --- |
| Vehicle/lane IoU | Pool TP, FP and FN across the panel before dividing, with default sigmoid threshold `0.4` |
| Lane mask | Count only `lane_valid` cells, with `None` if the panel has no known cells |
| Empty foreground union | IoU is `0` when valid cells exist but TP + FP + FN is zero |
| Signal accuracy | Correct eligible governing signals / all eligible governing signals, with absence excluded and no eligible signals reported as `None` |
| Visibility summaries | Keep eligible invisible and unknown cases in the denominator, and report correct verified-visible signals separately |

Visibility describes signal-head surface evidence, not bulb-state legibility. Reports reject mixed annotation protocols, thresholds, panels, PM regimes or architecture identities, and frozen comparisons also require the same checkpoint declaration and actual PM state.

An `equal_adaptation` regime only records a declared common initializer, TRAIN protocol, equal update budget and all three loss coefficients. Adaptation must happen outside this module, its evidence still needs review, and the final optimized-rig/equal-adaptation/held-out TEST comparison is pending.

See the [evaluation tests](../../tests/evaluation/test_evaluation.py), [pipeline](../pipeline/README.md) and [project setup](../../README.md).
