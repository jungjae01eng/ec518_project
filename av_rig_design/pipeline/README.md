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

## Vehicle-only diverse-layout smoke

This isolated profile corrects the repeated single-layout PM fitting in the completed canonical-panel experiment. It uses six independently seeded TRAIN arrangements in Town03_Opt and three disjoint design-validation arrangements in Town05_Opt. All nine nonempty NPC-only vehicle-mask hashes must differ. Acquisition requests 15 NPCs using the existing randomized spawn/blueprint, weather and ordinary autopilot behavior; actual successful spawn counts are recorded. Candidate rigs replay each retained vehicle snapshot with physics disabled, preserving its targets, ego pose, weather and natural signal states. This matched-snapshot bank is an intentional adaptation, not DISeR's continuously redrawn online distribution.

The native CVT and focal loss train vehicles only; no lane/signal heads or fabricated auxiliary targets are used. Every nonempty decision scores all three design-validation layouts before fitting each of the six TRAIN examples once. There is no replay buffer or discarded batch loss. PM uses AdamW, max LR 0.0004, weight decay 0.01 and a 108-update schedule. Empty rigs skip fitting, so the schedule may not finish. BatchNorm runs in training mode during fitting and evaluation mode during scoring. PPO retains the optional placement gate, six decisions per episode, no camera penalty, vehicle IoU at prediction threshold **0.4**, rollout 18, minibatch 6, ten optimization epochs and LR 0.0003.

**External inputs:** CARLA 0.9.15 with both towns, an exclusively allocated idle server on localhost:2070 (streaming ports 2071/2072), free Traffic Manager ports 8070/8080, native Python environment, cached EfficientNet weights, and the vehicle checkpoint below. This workstation path is not provided by a clean checkout. The donor is the teammate's scratch-initialized 10k Stage 1 epoch-28 checkpoint, 17,500 updates, SHA-256 `6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676`. It is neither the nuScenes-initialized frozen4500 experiment nor a PPO-adapted checkpoint; historical DISeR initialization equivalence is not claimed.

**Working directory and configuration inspection — no simulator contact:**

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCH_HOME="$PWD/.cache/torch"
PY="$PWD/.venv/bin/python"
PROFILE=av_rig_design/configs/vehicle_bank_smoke18.yaml
DONOR="$PWD/outputs/diagnostics/20261205_011201_tesu-ppo-vehicle-lane/assets/checkpoints/stage1.ckpt"
BASE="$PWD/outputs/camera_design/vehicle_bank_$(TZ=America/New_York date +%Y%m%d_%H%M%S)"
printf 'Output: %s\n' "$BASE"
printf '%s  %s\n' 6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676 "$DONOR" | sha256sum -c -
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE"
```

**Launch CARLA manually in a separate terminal only when the diagnostic ports/GPU are free.** Do not reuse a collection server. The Python commands do not launch CARLA.

```bash
cd /home/jungjae/project/ec518_project
./assets/carla/0.9.15/CarlaUE4.sh -RenderOffScreen -nosound -unattended -carla-rpc-port=2070
```

**Launch bounded bank acquisition, then verify it:**

```bash
nice -n 10 "$PY" -B -u -m av_rig_design.simulation.vehicle_bank capture \
  --output "$BASE/bank" --host 127.0.0.1 --port 2070 \
  --tm-port 8070 --timeout 120 --exclusive-server
"$PY" -B -m av_rig_design.simulation.vehicle_bank verify --manifest "$BASE/bank/manifest.json"
```

Success requires `bank/complete.json`, raw-file/source hashes, synchronized RGB/calibration/labels, and nine distinct reconstructed vehicle targets. Incomplete acquisitions are preserved and rejected, not silently resumed or redrawn.

**Prepare settings and inspect CPU admission — no capture or fitting:**

The profile-only display may show `configuration_complete: false`: it describes missing final-research adaptation/qualification, not failed bounded-smoke admission. The settings command supplies the actual donor. This smoke explicitly declares an empty TEST partition; it neither collects nor evaluates final TEST scenes.

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$BASE/settings.json" --bank "$BASE/bank/manifest.json" \
  --checkpoint "$DONOR" --output "$BASE/smoke18" \
  --host 127.0.0.1 --port 2070 --device cpu
nice -n 10 "$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/settings.json"
```

**Launch frozen controls before PPO.** Each one-camera input is the first view of its six-camera capture, guaranteeing identical first-view RGB, calibration and targets. The receipt binds both roles, camera rigs, bank, checkpoint and profile; parameters and buffers must remain unchanged.

```bash
nice -n 10 "$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/settings.json" --baselines
python3 -m json.tool "$BASE/smoke18-baselines.json"
```

**Launch the 18-decision smoke manually after reviewing the controls:**

```bash
nice -n 10 "$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/settings.json" --execute
```

This command performs CPU PM/PPO training and CARLA rendering. It never launches a longer search. The baseline gate checks integrity, not a universal minimum useful-IoU threshold; poor controls still limit the scientific value of search.

**Read-only monitoring:** from a new terminal set `BASE` to the printed output path. Per-decision progress is flushed before the rollout finishes; `transitions.jsonl` is the completed rollout ledger. PPO optimizer diagnostics are in `progress.json`/`progress.csv`.

```bash
BASE=/absolute/path/to/the/printed/vehicle_bank_output
tail -n 1 "$BASE/smoke18/progress.jsonl" | python3 -m json.tool
test ! -f "$BASE/smoke18/INCOMPLETE" && python3 -m json.tool "$BASE/smoke18/summary.json"
```

Completion requires 18 decisions, ten PPO optimization epochs / 30 action-head optimizer steps, all six distinct TRAIN masks actually used, actual PM update counts, camera-count/placement logs, final fixed-six design-validation vehicle IoU, paired checkpoint checksums and successful cleanup. `checkpoint-00000018/` contains the policy and native PM/optimizer/scheduler state. Design-validation is selection data, not independent final TEST. The `vehicle_bank_20261207_084145/smoke18` run completed manually with 78 PM updates; its first PPO optimization reported approximate KL 0.379 and clip fraction 47.2%. The updated policy's placement behavior remains unobserved until the continuation runs.

### Decision 19–36 continuation from the completed bank smoke

The manually completed `vehicle_bank_20261207_084145/smoke18` run stopped at decision 18 with 78 of 108 PM OneCycle updates used. The bounded continuation retains the saved scheduler and PPO settings. At update 108 it switches the PM to evaluation mode, disables parameter gradients, checks every parameter and buffer hash during later scoring, and continues PPO to decision 36. This is an explicit PM freeze after the original schedule, not an extended or restarted LR cycle. No new scene bank or frozen baseline is collected.

From the repository root, set the same Python environment used above. **Prepare settings and verify restoration without CARLA RPC:**

```bash
BASE="$PWD/outputs/camera_design/vehicle_bank_20261207_084145"
PROFILE=av_rig_design/configs/vehicle_bank_smoke18.yaml
PY="$PWD/.venv/bin/python"

"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-continuation "$BASE/continue36-settings.json" \
  --original-settings "$BASE/settings.json" --output "$BASE/continue36"
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/continue36-settings.json"
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/continue36-settings.json" --verify-restore
```

The prepared settings file is fresh and points to `smoke18/checkpoint-00000018/`. Offline verification checks both checkpoint hashes and restores the policy, PM, optimizer, scheduler and RNG state in a disposable CPU process. It should report 18 policy timesteps, 30 PPO action-head optimizer steps, 78 PM updates and scheduler epoch 78/108.
For the recorded `vehicle_bank_20261207_084145` run, `continue36-settings.json` has already been prepared; skip the `--prepare-continuation` command when using that directory.

**Launch manually** against the same exclusively allocated CARLA server after reviewing the restore receipt:

```bash
nice -n 10 "$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/continue36-settings.json" --execute
```

The command stops at decision 36 and writes only to `continue36/`. Existing `smoke18/` and `bank/` remain intact. `continue36/progress.jsonl` flushes each global decision (19–36) with camera count, action, reward, cumulative PM updates, and frozen status. `continue36/summary.json` compares the two rollouts' counts, gate actions, vehicle IoUs, rewards, KL, clip fraction and entropy; reports the PM freeze decision and per-layout update counts; checks fixed-six TRAIN/design-validation IoU and prediction-mask variation across layouts; and verifies the new paired checkpoint. Placement-gate action probabilities are unavailable from the saved transition interface; the normalized gate action is recorded.

The first manual continuation wrote progress for decisions 19–26 and then encountered a CARLA RPC timeout before completing the rollout. Keep its `INCOMPLETE` output as evidence. The separately prepared `continue36-retry1-settings.json` starts from the unchanged decision-18 checkpoint and writes to a fresh `continue36-retry1/` directory. Verify exclusive simulator health before launching that retry; the interrupted rollout has no resumable decision-26 checkpoint.

The subsequent manually launched `continue36-retry1/` run **completed** decisions 19–36. It performed 30 additional PM updates (five per TRAIN layout), reached the original 108-update horizon at decision 23, and made no further PM updates from decision 24. It finished three episodes with two, three, and two cameras and saved a hash-verified paired checkpoint at decision 36. Fixed-six design-validation vehicle IoU at threshold 0.4 changed from 13.8586% before the continuation to 13.7813% afterward. This is a bounded camera-behavior diagnostic, not final TEST evaluation or a qualified camera-design result.

```bash
tail -n 1 "$BASE/continue36/progress.jsonl" | python3 -m json.tool
test ! -e "$BASE/continue36/INCOMPLETE" && python3 -m json.tool "$BASE/continue36/summary.json"
```
