# Simulation

## Overview

This component owns CARLA scene acquisition, exact-frame RGB and calibration, vehicle/lane annotations, and simulator cleanup. MuCaR V3 uses fresh **vehicle-only TRAIN** scenes; the historical shared multi-task and finite-bank paths remain available under their recorded protocols.

## Files

| File | Responsibility |
| --- | --- |
| [carla.py](carla.py) | CARLA client, bounded ego spawning, synchronized sensor reads and owned-actor cleanup |
| [scene.py](scene.py) | Weather, NPC placement, Traffic Manager preparation and scene setup |
| [fresh.py](fresh.py) | V3 fresh TRAIN provider, scene RNG/checkpoint state and pinned development-bank reader |
| [provider.py](provider.py) | Exclusive world ownership and matched historical capture panels |
| [vehicle_bank.py](vehicle_bank.py), [vehicle_bank_long.py](vehicle_bank_long.py) | Historical finite-bank capture/replay and integrity checks |
| [contracts.py](contracts.py) | Rig, frame, partition and annotation-lineage admission |
| [labels.py](labels.py), [annotations.py](annotations.py) | Vehicle/lane geometry, governing signals and canonical annotation artifacts |
| [calibration.py](calibration.py), [visualization.py](visualization.py) | Explicit-destination exports and saved-capture inspection |
| [vehicle_annotation.py](vehicle_annotation.py), [mesh.py](mesh.py) | Original projection helpers and optional mesh mounting |

## Implementation

### V3 scene lifecycle

`FreshCarlaProvider` borrows an already loaded, empty, asynchronous, rendering-enabled world. It owns ticking while connected and never admits development data as TRAIN. Defaults are TRAIN `Town03_Opt:2070`, development `Town05_Opt:2080`, reserved TEST `Town01_Opt`, and Traffic Manager port `8070`; use the [pipeline guide](../pipeline/README.md#mucar-v3-fresh-scene-protocol) for startup and readiness checks.

Each nonempty camera decision requests one new scene using a separate checkpointed scene RNG. Scene construction uses ordinary ego/NPC Autopilot, 15 requested NPCs, randomized identities/poses and the DISeR preset weather mixture. Zero additional warmup frames means capture after one synchronized tick, not a settled traffic trajectory. Actual counts, poses, blueprints, weather, frame IDs and vehicle-target hashes are recorded. V3 targets include NPC vehicles only, excluding ego and static map vehicles.

The current V3 protocol uses **0.10 m ego clearance**, **0.05 m NPC clearance**, and **eight total ego-spawn attempts**. Only a spawn-collision error permits another generated waypoint from the same scene random stream; other errors propagate. Selected, projected and requested transforms, rejected attempts, and the accepted synchronized pose are recorded. Exhaustion fails the capture without creating a PPO transition or PM update. The earlier 24-scene admission diagnostic allowed 12 attempts; live corrected PPO18/PPO36 used eight.

Before constructing Traffic Manager, the client cooks a private temporary cache for the admitted map. It never overwrites shared/shipped caches. Cache/map hashes enter capture metadata. The private directory survives provider close because native TM state is process-global; do not remove it while the learner is alive or run concurrent fresh providers in one process. A restored learner prepares its own cache.

Cleanup destroys task-created sensors/actors and restores borrowed world settings and weather. It attempts restoration on failure and preserves the primary exception. The experiment runner separately requires successful logger and environment cleanup before declaring the run complete. Live normal-BN PPO18/PPO36 verified restoration; offline fixture tests do not establish future CARLA reliability or identical pixels after checkpoint recovery.

### Geometry and labels

| Frame | Axes |
| --- | --- |
| CARLA world/ego | x forward, y right, z up |
| CVT model ego | x forward, y left, z up |
| Camera optical | x right, y down, z forward |

Calibration uses measured sensor poses and image dimensions. RGB, actor snapshot, calibration and labels must refer to the same admitted frame; stale/future sensor callbacks are rejected. The vehicle/lane BEV grid is 200×200 over 100×100 m at 0.5 m/cell. In CARLA ego coordinates, rows follow `100 - 2*x`, columns `100 + 2*y`. Forward is up and right is right. Camera translations are metres; angles are degrees, with roll fixed at zero. Bounds live in [camera_design/space.py](../camera_design/space.py).

The separate multi-task collection path derives lane positives from semantic paint and calibrated depth; reviewed full-cell negative support determines `lane_valid`. Governing-signal association uses ego-lane topology independently of camera placement. An eligible signal remains eligible outside camera view. Teachers, actor state and signal metadata supervise/score outputs; model inputs remain RGB and calibration. These lane/signal acquisition features do **not** imply completed multi-task V3 PPO.

Historical `CarlaCaptureProvider` and finite-bank replay compare actual geometry and target consistency across declared layouts. Canonical lane references are explicit, checksummed artifacts, never fallback labels for a failed capture. Preserve their original source/manifest guards.

## Usage and verification

Use the [root setup](../../README.md), then the [V3 pipeline commands](../pipeline/README.md#mucar-v3-fresh-scene-protocol) for capture, offline admission and execution. Fresh capture requires both exclusively allocated servers ready before the learner starts. Dataset collection instead uses its own managed server; see [data collection](../data_collection/README.md).

Offline simulation regression suite, from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests/simulation -p 'test_*.py'
```

This command exercises fixture-based acquisition/geometry contracts without launching CARLA; it is not a live rendering check. Export writers require explicit destinations. Optional mesh mode requires separately installed Open3D and caller-supplied `tesla_mesh.obj`; it is not used by the V3 vehicle profile.

## Related documentation

- [Dataset formats and provenance](../../datasets/README.md)
- [Output conventions](../../docs/output_conventions.md)
- [Historical collection compatibility](../../docs/diser_six_collection.md#historical-source-compatibility)

<details>
<summary>Shared historical multi-task architecture (V3 TRAIN-reward flow is described above)</summary>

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
    class SIM focus
```
<!-- END EC518 ARCHITECTURE -->

</details>
