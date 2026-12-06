# Pipeline

## Purpose

Connect camera decisions, CARLA capture, perception fitting and PPO execution. The shared runner keeps TRAIN fitting separate from design-validation rewards and reserves TEST for the final comparison.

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
    class LOOP focus
```
<!-- END EC518 ARCHITECTURE -->

## Files

| File | Responsibility |
| --- | --- |
| [environment.py](environment.py) | Shared Gym steps, split contracts and environment state |
| [experiment.py](experiment.py) | A/B profile checks, CPU admission, bounded execution and paired resume |
| [vehicle_baseline.py](vehicle_baseline.py) | Separate vehicle-only DISeR entry point and legacy modes |

## Workflow

Each nonempty-rig step runs DV capture → TRAIN capture → frozen DV score and reward → TRAIN fitting with all three losses → transition.
PPO updates after a rollout, PM state persists across episodes, and an empty rig skips capture and fitting.

## Usage

Run commands from the repository root after the [project setup](../../README.md). These commands only describe the shipped profiles and do not build models or contact CARLA:

```bash
python -B -m av_rig_design.pipeline.experiment av_rig_design/configs/shared_experiment_a.yaml --objective vehicle
python -B -m av_rig_design.pipeline.experiment av_rig_design/configs/shared_experiment_b.yaml --objective joint
```

Both profiles accept `vehicle`, `signal`, `joint`, and a lane-only `lane` objective on known cells. A research run needs a common PM checkpoint, a search budget, and a final adaptation budget.

Bounded development execution requires a separate version-1 JSON file with these required keys:

| Required keys | Meaning |
| --- | --- |
| `version` | Integer `1` |
| `dataset_root`, `panels` | Absolute dataset directory and panel JSON file containing nonempty `train` and `design_validation` lists |
| `canonical_annotations` | Absolute verified annotation manifest, or `null` for strict fresh same-frame labels |
| `perception_checkpoint`, `policy_initializer` | Absolute Stage 2 PM checkpoint and matching Stage 1 policy initializer |
| `pm_schedule` | `max_lr`, `weight_decay`, and integer `total_steps` covering every possible TRAIN update through the stop |
| `chunk_timesteps`, `stop_timesteps` | Whole-rollout chunk size and cumulative PPO decision stop, with the same chunk size across resume |
| `perception_device`, `policy_device` | Explicit `cpu`, `cuda` or `cuda:N` |
| `output` | Absolute fresh directory outside the dataset and resume bundle, including for resumed execution |
| `resume` | Absolute completed paired checkpoint directory, or `null` |
| `server` | `host`, `port` and `owned: true` for an exclusively allocated CARLA server outside the collection ports; optional `validation_port` selects a second exclusively allocated server |

The optional top-level `sensor_receive_timeout` sets a shared sensor-receive budget in seconds after each synchronous tick. Exact frame matching remains required. See the [distributed guide](../../docs/distributed_ppo.md#bounded-waits-on-a-slow-connection) for the 120-second transport setting.

See [load_run_settings](experiment.py) for the exact checks and [disposable settings fixtures](../../tests/pipeline/test_experiment.py) for examples. Input hashes, profile, PM schedule and capture protocol must agree on resume.

After replacing the example path with your own JSON file, this command checks files and CPU construction without capture, fitting or run-output writes:

```bash
python -B -m av_rig_design.pipeline.experiment av_rig_design/configs/shared_experiment_b.yaml --objective joint --run-settings /absolute/path/run-settings.json
```

Adding `--execute` runs only the declared chunks against the allocated server. Each invocation writes `run.json`, `transitions.jsonl`, paired `checkpoint-*` directories and `summary.json` under its fresh output. `INCOMPLETE` marks the run until the summary and capture cleanup succeed.

The separate vehicle-only command is `python -B -m av_rig_design.pipeline.vehicle_baseline av_rig_design/configs/vehicle_baseline_224x400.yaml`, which starts live capture and learning. Its fresh-run profile stores config, monitor, policy and optional figures together, but it is not the shared three-task runner or a held-out TEST comparison.

No final optimized-rig selection, equal-adaptation comparison or TEST result is produced by the bounded runner. See the [environment tests](../../tests/pipeline/test_environment.py), [runner tests](../../tests/pipeline/test_experiment.py) and [output conventions](../../docs/output_conventions.md).
