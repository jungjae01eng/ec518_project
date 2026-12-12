# Early collection, perception and PPO results

Read these runs in date order. The vehicle IoUs below pool foreground intersection and union across each run's validation panel. Datasets, checkpoints and update budgets changed between experiments.

| Date in 2026 | Experiment | Outcome and report evidence |
|---|---|---|
| Nov 15 | Development vehicle CVT | The run paused with a durable checkpoint at 76,000 of 100,000 scheduled updates. Both logged VAL IoUs were zero at step 69,999. [Pause receipt](01-paused-vehicle-run/pause.json) |
| Nov 17 | Live capture and resume check | Two TRAIN samples from one town produced seven synchronized RGB images across two worker invocations. Both workers exited successfully and the first saved sample kept its hash through resume. Both native CARLA servers segfaulted during teardown after the stop request. [Pipeline verification](../../docs/verification.md#live-scratch-check) |
| Nov 17–18 | Vehicle-only Stage 1 | The nuScenes donor reached 2.71% VAL IoU at 0.4 on 1,500 scenes. The first 25,000 CARLA updates brought this to 7.22%. The saved epoch series peaks at epoch 2 (9.11%) and ends at epoch 16 (5.20%). [Pilot comparisons](02-vehicle-stage1/pilot16.csv) · [25k update comparison](02-vehicle-stage1/step25000-validation.csv) · [Epochs](02-vehicle-stage1/epochs.csv) |
| Nov 18 | First joint Stage 2 | After 5,000 updates, the joint arm reached 0.15% vehicle IoU at 0.4, the vehicle-only control reached 5.92%, and their donor scored 9.11% on the same 1,500 scenes. The full first joint epoch retained lane IoU of 34.34% and signal accuracy of 33.33% with 1,350 eligible signals. [Matched controls](03-multitask-stage2/matched-5000-updates.csv) · [Joint epoch](03-multitask-stage2/epoch1.csv) |
| Nov 20 | BatchNorm and learning-rate controls | Starting from epoch 2, the original OneCycle schedule was tested with native BatchNorm (native) or fixed donor running statistics (A). B and C also fixed the statistics and used constant learning rates of 0.0001 and 0.00004. Arm B scored 10.46% vehicle IoU at 0.4 after 2,500 more updates. [Validation metrics](04-normalization-and-lr/validation.csv) |
| Nov 21 | Randomized six-camera collection | Seeds 42–2,089 produced 2,048 unique rigs and zero invalid mounts in a metadata check. The separate one-frame acquisition pilot produced 16 records in 16 trials. [Sampling and capture checks](05-random-rig-collection/checks.json) |
| Dec 5 | Distributed PPO attempt | The local 120-second-deadline preflight received all 756 expected sensor messages. A distributed 18-decision attempt stopped on a missing teacher frame. The available log does not establish which sensor missed the frame or how many decisions completed. [Failure and local preflight](06-distributed-ppo/attempt.json) |

## Configuration and diagnostic evidence

- **Vehicle Stage 1.** The two archived runtime configurations record the original donor, training split, optimizer schedule and continuation source. The saved epoch series extends through the sixteenth overall epoch. [First epoch](02-vehicle-stage1/first-epoch-config.yaml) · [Continuation](02-vehicle-stage1/continuation-config.yaml)
- **Multi-task Stage 2.** The joint and vehicle-only runs used the same epoch-2 vehicle donor. A separate SCC preparation kit passed a one-update desktop CPU check. Its receipt records the donor hash, 435 matched CVT tensors and supervision on eligible and ineligible signal samples. The kit documents local preparation only. [Joint run](03-multitask-stage2/joint-config.yaml) · [Vehicle-only control](03-multitask-stage2/vehicle-control-config.yaml) · [Kit receipt](03-multitask-stage2/scc-kit-cpu-smoke.json)
- **Normalization and capacity.** The saved fixed-BatchNorm preflight and checkpoint replay checks are separate from the batch-size and camera-count capacity trials. Replay precision and recall refer to fixed checkpoints on the recorded split. Capacity trials include out-of-memory outcomes. [Control checks](04-normalization-and-lr/control-checks.json) · [Checkpoint replay](04-normalization-and-lr/checkpoint-replay.csv) · [GPU capacity trials](04-normalization-and-lr/memory-measurements.csv)
- **Data and geometry.** The Nov 17 lane-review frame fell short of the 4,000 valid-cell minimum with 3,910 valid cells. Its 483 proposed additions stayed unapproved. The Nov 20 six-camera pilot has a separate geometry receipt. The earlier multiple-frame sampling protocol produced 18 eligible signals in 500 frames, all red. These three records describe different acquisitions. [Label, parity and geometry evidence](05-random-rig-collection/historical-annotation-controls.json)

The YAML files retain resolved hyperparameters. Angle-bracket prefixes replace machine-specific data, asset and output roots. The digest in each file identifies the archived original.

## Local source records

The historical run names below are relative to `outputs/archive/runs/`, except the Nov 15 pause, which is relative to `outputs/`. CSV results retain the recorded numeric precision.

| Evidence | Original run or diagnostic |
|---|---|
| Nov 15 pause | `archive/training/20261115_042652_vehicle-cvt-development/pause.json` |
| Nov 17–18 vehicle | `diagnostics/20261117_220026_stage1-panel16-nuscenes-init/evaluation/comparison.csv`, `training/stage1/20261117_232711_nuscenes-vehicle/evaluation/fresh-step-25000/metrics.csv`, `training/stage1/20261118_011918_vehicle-epochs02-40/metrics.csv` |
| Nov 18 joint and control | `training/stage2/bu-runs/20261118_122827_multitask/metrics.csv`, `training/stage2/bu-runs/20261118_140001_vehicle-only-5k/val-comparison.csv` |
| Nov 20 controls | `diagnostics/20261120_160100_stage1-vehicle-recovery/lr_trials/{plan.json,val-milestones.csv}` |
| Nov 21 capture pilot | `diagnostics/20261121_123959_diser-randomized-six-validation/diversity/receipt.json`, `diagnostics/20261121_133742_diser-one-frame-validation/benchmark.json` |
| Dec 5 distributed attempt | `camera_design/experiment_b/20261205_distributed/{desktop2-smoke18-analysis.json,deadline120-verification.json}` |
