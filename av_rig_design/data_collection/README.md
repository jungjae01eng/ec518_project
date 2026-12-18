# CARLA data collection

The final supervised experiment uses **B+C**, two separately indexed collections of synchronized six-camera trajectories. [Recollect B+C from the pinned revisions](../../docs/diser_six_collection.md) or [prepare the original inputs](../../datasets/README.md) for training. Online PPO uses the [fresh-scene provider](../simulation/README.md) and a separate development bank.

## Six-camera acquisition

| Module | Responsibility |
| --- | --- |
| [diser_dataset.py](diser_dataset.py) | Validate the acquisition plan, manage CARLA, publish complete trials and verify saved NPZs. |
| [diser_capture.py](diser_capture.py), [diser_rigs.py](diser_rigs.py) | Sample mounts, run each trajectory and pair synchronized RGB, camera poses, boxes and annotation sensors. |
| [diser_annotations.py](diser_annotations.py), [six_view_format.py](six_view_format.py) | Construct NPC and lane-marking BEV targets, signal evidence and shared format definitions. |
| [diser_25k_launcher.py](diser_25k_launcher.py), [diser_25k_review.py](diser_25k_review.py) | Check acquisition identity, supervise TRAIN workers and review saved prefixes. |

Each committed trial contains one NPZ and a `trial.json` receipt. Verification checks payload hashes, frame timing, sample order and actor cleanup against the recorded protocol. The final training reader also checks independent manifest hashes. An interrupted trajectory retains its original seed on recovery.

## Earlier three-task workflow

The [variable-camera plan](../configs/multitask_dataset.yaml) and [frozen reference assets](../configs/multitask_reference/README.md) define dataset A. Static layouts have 15 nearby NPCs and a stationary ego. Targets include static map vehicles. Each ten-scene block contains three red, three yellow, three green and one absent-signal case across distinct scenes. A valid governing signal remains eligible outside the camera views.

| Split | Map | Approaches | Target scenes |
| --- | --- | ---: | ---: |
| TRAIN | Town03_Opt | 8 | 25,000 |
| VAL | Town05_Opt | 4 | 1,500 |
| TEST | Town04_Opt | 4 | 1,500 |

[workflow.py](workflow.py) initializes and serializes the splits. [collector.py](collector.py) owns the writer lease, sampling, atomic publication and bounded recovery. [capture.py](capture.py) aligns RGB, calibration, actor poses and annotation frames. [admit_preserved.py](admit_preserved.py) and [lane_amendment.py](lane_amendment.py) retain the provenance of specifically reviewed historical records.

To collect a new A cohort, run from the repository root with a new destination and the [project environment](../../README.md) active. The workflow starts its own rendering-enabled server on ports 2040–2042.

```bash
export EC518_CARLA_ROOT="${CARLA_ROOT:-$PWD/assets/carla/0.9.15}"
export DATASET="$PWD/datasets/ec518_multitask"
python -B -m av_rig_design.data_collection.workflow --new \
  --config av_rig_design/configs/multitask_dataset.yaml --output "$DATASET" --port 2040
```

For an existing raw directory, set `DATASET` to its path. Use `--status` to read progress, `--resume` to continue an interrupted run, or `--verify` to write validation reports after all writers stop.

```bash
python -B -m av_rig_design.data_collection.workflow --status --output "$DATASET"
```

Verification returns 1 for a valid but incomplete dataset. Preserve the original configuration, logs, review evidence and recovery counters. The [release utility](release.py) produces a separate publication view. Only raw directories support recovery. See the [historical architecture](../../docs/architecture.mmd) for the three-task pipeline.
