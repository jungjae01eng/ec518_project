# CARLA simulation and labels

The [DISeR-aligned two-task profile](../configs/mucar_v3_diser_vehicle_lane_scene.yaml) uses separate rendering-enabled CARLA 0.9.15 worlds for TRAIN and development. The [pipeline](../pipeline/README.md) connects to two already running servers. The process that starts each server remains responsible for shutting it down. One provider at a time controls synchronous ticks on each world. The [offline collector](../data_collection/README.md) has a separate server lifecycle.

## Online scene protocol

| Role | Scene source | Use |
| --- | --- | --- |
| TRAIN | Fresh Town03_Opt road waypoints with 15 admitted NPCs, Autopilot and randomized weather | Score each nonempty rig before online perception updates. |
| Development | Four fixed Town05_Opt layouts with recorded NPC geometry and immutable target masks | Probe rigs on matched layouts outside the training buffer. |
| TEST | Town04_Opt, reserved | No selected-rig test result is claimed. |

[FreshDiserVehicleLaneProvider](fresh.py) draws scenes from a checkpointed random stream. It permits eight ego-spawn attempts with 0.10 m ego clearance and 0.05 m NPC clearance. With zero extra warmup, capture follows one synchronized tick. Each frame records the actual weather, actor geometry, camera poses and label provenance. Restoring the RNG state does not guarantee identical rendered pixels.

Development admission checks the source inventory, manifest, completion receipt and NPZ hashes. Replay verifies actor geometry and the exact vehicle target. A single changed lane-paint cell must touch another painted cell in the opposite mask. Larger or isolated changes fail. Scoring always uses the saved paint and validity masks. Keep the source files listed by `_lane_development_sources` byte-identical to replay an existing bank.

The earlier vehicle-only provider uses nine development layouts and reserves Town01_Opt. The [historical three-task architecture](../../docs/architecture.mmd) uses reviewed approaches and signal labels. Their artifacts and label definitions differ from the two-task protocol.

## Geometry and supervision

| Frame | Axes |
| --- | --- |
| CARLA world and ego | x forward, y right, z up |
| CVT ego | x forward, y left, z up |
| Camera optical | x right, y down, z forward |

The 200 × 200 BEV grid covers 100 × 100 metres. In ego coordinates, row = 100 − 2x and column = 100 + 2y. Forward maps up and right maps right. [Camera bounds](../camera_design/space.py) use metres and degrees, with zero roll.

The two-task vehicle mask contains non-ego NPC footprints. An independent overhead teacher provides semantic paint and calibrated depth for the [lane-marking decoder](../data_collection/diser_annotations.py). Cells without reliable evidence remain unknown. RGB and calibration are the only model inputs. The earlier [signal association](labels.py) uses ego-lane geometry independently of camera visibility.

## Implementation and verification

- [carla.py](carla.py) and [scene.py](scene.py) manage traffic, spawn attempts, private Traffic Manager cache, frame synchronization and cleanup. Do not remove the cache while its native owner is alive.
- [provider.py](provider.py) admits exclusive worlds and matches captured geometry. [contracts.py](contracts.py) checks frame, rig, partition and label identities.
- [fresh.py](fresh.py) implements TRAIN capture, development bank creation and matched replay. [vehicle_bank.py](vehicle_bank.py), [vehicle_bank_long.py](vehicle_bank_long.py) and [vehicle_bank_replay.py](vehicle_bank_replay.py) preserve finite-bank experiments.

Run the offline geometry, synchronization and recovery tests from the repository root. The fixtures do not launch CARLA or verify live rendering.

```bash
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests/simulation -t .
```
