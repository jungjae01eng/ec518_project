# Camera optimization pipeline

[experiment.py](experiment.py) loads a profile, checks the inputs and dispatches the selected operation. [environment.py](environment.py) applies camera actions and coordinates perception updates. [fresh_experiment.py](fresh_experiment.py) owns the MuCaR V3 settings, online loop, development evaluation and recovery. Run commands from the repository root after [environment setup](../../README.md#environment-setup).

## MuCaR V3 fresh-scene protocol

The reported `diser_aligned_vehicle_lane_v1` comparison crosses two Stage 1 initializers with two camera rewards. The perception model (PM) and the policy's separate encoder both load the same completed Stage 1 checkpoint. Online supervision always weights vehicle and lane losses 1.0 and 1.0. Traffic-signal supervision and reward are disabled.

| Stage 1 loss weights | Vehicle IoU reward | Mean vehicle and masked lane IoU reward |
| --- | --- | --- |
| 70/30 (1.4, 0.6) | [Vehicle](../configs/mucar_v3_diser_vehicle_lane_vehicle_reward.yaml) | [Joint](../configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml) |
| 90/10 (1.8, 0.2) | [Vehicle](../configs/mucar_v3_diser_vehicle_lane_vehicle_reward_90_10.yaml) | [Joint](../configs/mucar_v3_diser_vehicle_lane_joint_reward_90_10.yaml) |

The YAML headers retain their original pre-run status for source verification. See the [recorded outcomes](../../outputs/mucar_v3/README.md) for completed runs.

Each episode has six [camera decisions](../camera_design/README.md). An empty rig receives zero reward and triggers no capture or PM update. Otherwise, the runner captures a fresh Town03_Opt TRAIN scene, evaluates the current PM before fitting, then updates twice over the last six nonempty observations. Development (DEV) uses a separate bank of four Town05_Opt layouts. It supplies neither reward nor training data.

### Required external inputs

- Keep each Stage 1 run's `completion.json`, `validation-step-00075000.json` and `checkpoint-00075000/{training.pt,checkpoint.json}` together. The [donor loader](../perception/stage1_donor.py) checks the original training source, dataset, architecture, progress and validation evidence. Both published donors use the same [52-file training manifest](../configs/mucar_stage1_bc30k_70_30_source.json).
- The published 70/30 and 90/10 payload SHA-256 values are `52457e5b151d69346315d5a306fd29463766dc0ac199b65845681cd22061e8ed` and `98252419ff85ebf42d4ed774f76479f034f6bed638fc9e3e27c7927ac0ec23e1`, respectively. The 90/10 loader requires the exact published payload. Newly trained weights have their own provenance and may fail these checks.
- The policy constructor requires `$TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth`. The [scene profile](../configs/mucar_v3_diser_vehicle_lane_scene.yaml) uses the repository calibration files and reserves ports 2070 (TRAIN), 2080 (DEV, supplied on the command line) and 8070 (Traffic Manager).
- A DEV bank contains `manifest.json`, `complete.json` and four `layout-*.npz` files. The manifest records absolute calibration paths. For a new experiment on a different host, prepare one bank locally and reuse it across all arms. Regenerating a bank changes its identity and prevents continuation from an earlier checkpoint.

### Prepare and run one arm

The commands below use Bash. For live operations, allocate exclusive rendering-enabled CARLA 0.9.15 worlds as described in the [root workflow](../../README.md#running-the-pipeline). Prepare DEV **once** with Town05_Opt loaded. If you already have a compatible bank, point `BANK` to its manifest and omit the capture command.

```bash
: "${DONOR:?Set DONOR to the published 70/30 checkpoint-00075000/training.pt}"
PROFILE=av_rig_design/configs/mucar_v3_diser_vehicle_lane_vehicle_reward.yaml
SCENE=av_rig_design/configs/mucar_v3_diser_vehicle_lane_scene.yaml
mkdir -p outputs/archive/runs/camera_design
BASE=$(mktemp -d "$PWD/outputs/archive/runs/camera_design/ppo.XXXXXXXX")
python -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-lane-development "$BASE/dev" --scene-config "$SCENE" --validation-port 2080
BANK="$BASE/dev/manifest.json"
```

Set a distinct `ARM` for every profile and use its matching donor. The stop below reproduces the common decision budget. The full profile allows 5,004 decisions. Preparing settings and admitting the run use no simulator calls. Only `--execute` starts the live training loop.

```bash
ARM="$BASE/70-vehicle"
python -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$ARM.json" --scene-config "$SCENE" --bank "$BANK" \
  --checkpoint "$DONOR" --output "$ARM" --device cuda \
  --stop-timesteps 1296 --validation-port 2080
python -B -m av_rig_design.pipeline.experiment "$PROFILE" --run-settings "$ARM.json"
python -B -m av_rig_design.pipeline.experiment "$PROFILE" --run-settings "$ARM.json" --execute
```

Admission prints `admitted_without_rpc`. Successful execution publishes `summary.json` with `completed_bounded_run`, a verified final checkpoint, and no `INCOMPLETE` marker. A fresh run with the same budget can produce a different trajectory because simulator rendering and optimization are stochastic.

### Development evaluation and recovery

The runner freezes the current PM for [reference evaluation](../evaluation/README.md) at the start of every segment, every 108 decisions and at the stop. Inspect `analysis.jsonl` for DEV scores, `transitions.jsonl` for individual actions and pre-update TRAIN scores, and `rollouts.jsonl` for PPO metrics and terminal rigs.

```bash
tail -n 1 "$ARM/analysis.jsonl" | python -m json.tool
```

Every 18 decisions the runner saves `policy.zip`, `training.pt` and `checkpoint.json` **before** any scheduled DEV evaluation. A valid pair can survive a later DEV failure. Review `failure.json`, the transition ledger and checkpoint hashes before reusing such a pair. An incomplete segment cannot establish a completed comparison.

To continue an accepted 1,296-decision run to 5,004 decisions, use its original settings and a fresh destination. Keep the exact training source, profile, scene and bank identities, donor, device configuration and PM schedule. CUDA checkpoints require the original number of visible CUDA devices for RNG restoration, including during `--verify-restore`.

```bash
NEXT="$ARM-to-5004"
python -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$NEXT.json" --original-settings "$ARM.json" \
  --resume-checkpoint "$ARM/checkpoint-00001296" \
  --output "$NEXT" --stop-timesteps 5004
python -B -m av_rig_design.pipeline.experiment "$PROFILE" --run-settings "$NEXT.json" --verify-restore
python -B -m av_rig_design.pipeline.experiment "$PROFILE" --run-settings "$NEXT.json" --execute
```

The paired state includes both optimizers, the PM scheduler, observation buffer, camera and provider state, and software random number generators. CARLA physics and rendered frames are outside the checkpoint. The 150 runner source files match revision `aec12b7` for the original 70/30 deployment and `3cd6d7c` for the 90/10 deployment. Resume each run with its matching source snapshot and original inputs. Do not edit stored hashes to make a new checkout pass.

## Other protocols

[vehicle_baseline.py](vehicle_baseline.py) retains the DISeR vehicle baseline. The [historical three-task design](../../docs/architecture.mmd) uses separate design-validation and TRAIN captures. The [finite-bank results](../../outputs/vehicle_bank/README.md), historical V3 vehicle-only profile and earlier eight-anchor two-task profiles each have distinct target, acquisition and checkpoint contracts. The C/D templates remain unvalidated. For details, see the [comparison with DISeR](../../docs/research/diser_vs_mucar_v3_ppo.md).

The original [scheduler launcher](../../scripts/scc_mucar_v3.sh) and [continuation controller](../../scripts/scc_joint_ppo.py) bind specific deployments, settings and receipts. Both expect the original deployed profile filenames and an external source manifest. The suffixed 90/10 files above work through the direct Python CLI.
