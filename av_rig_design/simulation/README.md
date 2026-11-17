# Simulation

## Purpose

This package provides CARLA captures, camera geometry, and the label contracts used by collection and camera design. It keeps vehicle and lane-marking BEV labels and the ego-lane signal target separate from the Perception Model's RGB and calibration inputs.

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
    class SIM focus
```
<!-- END EC518 ARCHITECTURE -->

## Files

| File | Responsibility |
| --- | --- |
| [carla.py](carla.py) | Camera spawning, exact-frame sensor reads, measured calibration, vehicle boxes, and capture cleanup |
| [scene.py](scene.py) | Map, weather, vehicle placement, and explicit raw-capture saving helpers |
| [labels.py](labels.py) | Pure vehicle/lane rasterization, governing-signal association, visibility evidence, and sample validation |
| [provider.py](provider.py) | Explicit world ownership and matched TRAIN/design-validation capture panels |
| [contracts.py](contracts.py) | Rig calibration and admission of synchronized inputs, targets, partitions, and annotation lineage |
| [annotations.py](annotations.py) | Preparation and loading of immutable canonical lane-reference artifacts |
| [calibration.py](calibration.py), [visualization.py](visualization.py) | Calibration/count exports and inspection of saved captures |
| [vehicle_annotation.py](vehicle_annotation.py), [mesh.py](mesh.py) | Original vehicle-box projection/export helpers and optional mesh-based mounting |

## Workflow

Raw collection uses [data_collection](../data_collection/README.md) to capture RGB, semantic/depth teachers, and actor state at one admitted simulation frame. Camera calibration comes from the measured sensor poses and image dimensions. Stale or future callbacks and mismatched RGB, labels, or sensor poses are rejected. Each collection split target must be a positive multiple of ten to preserve the scheduled signal blocks.

The coordinate conventions are:

| Frame | Axes |
| --- | --- |
| CARLA world and ego | x forward, y right, z up |
| Model ego | x forward, y left, z up |
| Camera optical | x right, y down, z forward |

Vehicle and lane targets share a 200 by 200 grid covering 100 by 100 metres at 0.5 metres per cell. In CARLA ego coordinates, rows follow `100 - 2*x` and columns follow `100 + 2*y`. Forward appears above the centre and right appears to its right. This is the current CVT-aligned convention, including the local orientation correction to the imported DISeR raster. Camera positions use metres and angles use degrees. Roll stays zero. The native single-camera and multi-camera bounds are defined in [camera_design/space.py](../camera_design/space.py).

Lane positives come from observed semantic paint with calibrated ground/depth checks. Production collection admits known negative cells only inside the scoped reviewed mask after full-cell observation checks. Unknown cells keep `lane_valid=False`. Signal association follows the ego approach and verified stop topology. Visibility remains a diagnostic, so an eligible governing signal stays eligible when it is outside the camera view. Semantic teachers, actor state, route information, and signal metadata stay outside prediction inputs.

For camera design, `CarlaCaptureProvider` checks actual scene geometry and exact target consistency across fixed development panels. Its default uses fresh raw lane targets. The optional canonical protocol freezes lane labels and validity for declared layouts and checks each fresh capture against the reference scene and vehicle truth. It must be enabled explicitly and never replaces a failed raw capture automatically. Preparation retains raw evidence, checksums, and separate source/current frame lineage. These checks establish repeatability and provenance within the declared protocol. Scoped semantic paint and negative-mask reviews do not certify complete lane truth or perception accuracy.

## Usage

Run from the repository root after activating the environment described in the [repository README](../../README.md). The simulation category uses offline fixtures:

```bash
python -B -m unittest discover -s tests/simulation -p 'test_*.py'
```

The original Fire dispatcher expects `CARLAPATH` to name the installed CARLA Python client directory. With that variable set, inspect capture options without taking samples:

```bash
python -B -m av_rig_design.main scrape --help
```

Use the [collection guide](../data_collection/README.md) for dataset commands and the [output conventions](../../docs/output_conventions.md) for diagnostic destinations. Calibration JSON exports and per-frame annotation writers require explicit destinations. Saved-capture visualization reserves one fresh diagnostic run for all of its frames. Optional mesh mode needs Open3D and reads a caller-supplied `tesla_mesh.obj` from the launch directory.
