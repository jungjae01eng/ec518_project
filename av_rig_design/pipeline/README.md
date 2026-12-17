# Experiment pipeline

## Overview

The canonical entry point is `python -B -m av_rig_design.pipeline.experiment`. Select a profile explicitly: historical panel/finite-bank runs and V3 fresh-scene runs have different reward and acquisition protocols. The historical V3 control is vehicle-only. The separate vehicle+lane profiles below implement two-task integration with strict final-Stage-1 and lane-development admission; three-task C/D profiles remain blocked.

## DISeR-aligned vehicle + lane integration

The opt-in protocol `diser_aligned_vehicle_lane_v1` uses the `mucar_v3_diser_vehicle_lane_{vehicle,joint}_reward.yaml` profiles and `mucar_v3_diser_vehicle_lane_scene.yaml`. It restores broad Town03 road sampling, NPC-only vehicle supervision and native B+C lane masks. Both arms train both perception losses at 1.0/1.0; only PPO reward differs. The selected donor is the completed 70/30 Stage 1 checkpoint, `vehicle_lane_stage1_bc30k_70_30_v1`, SCC job 9262641, step 75,000, with `training.pt` SHA-256 `52457e5b151d69346315d5a306fd29463766dc0ac199b65845681cd22061e8ed`. Stage 1 used vehicle/lane losses of 1.4/0.6. The historical completed-A and V2 exploratory donor contracts remain separate.

The completed local qualification is under the ignored path `outputs/archive/runs/camera_design/diser-vl-qualification-20261217.W9lTAbXW/`. The two-capture check produced different vehicle masks from 15/15 NPC scenes with synchronized RGB and finite calibration. Four frozen Town05 DEV layouts were prepared separately. Both reward arms completed live CARLA PPO18, fresh-process checkpoint restore and PPO36 on CPU: each reached 36 decisions, 22 distinct TRAIN targets, 44 PM updates and a hash-verified paired checkpoint. Fixed-six DEV vehicle/lane IoU@0.4 after decision 36 was 0.03225/0.55684 for vehicle reward and 0.02961/0.58134 for joint reward. These are development reference scores with each arm's adapted PM, not a frozen common-scorer comparison or TEST performance. The ignored SCC handoff under `outputs/archive/handoffs/diser-vl-scc-20261217/` records the immutable bundle. On SCC CUDA, vehicle jobs 9281900/9282023 and joint jobs 9282104/9282209 each passed PPO18→PPO36 with hash-verified pairs, two rendered RGB probes, 58 cumulative PM updates and 29 fresh TRAIN targets by decision36. The 5,004-decision runs remain pending; the [method report](../../docs/research/diser_vs_mucar_v3_ppo.md) describes scope and limits. The profile permits all-unknown lane support with zero-support accounting and no scene redraw. The earlier reviewed-anchor contract below remains separate.

## Historical eight-anchor vehicle + lane integration

The explicitly separate `mucar_v3_vehicle_lane_fresh_v1` protocol is implemented for CPU/offline qualification. Live two-task acquisition and PPO18/PPO36 remain pending. The historical vehicle-only V3 profile and three-task C/D templates retain their original behavior. Traffic-signal training is deferred in this experiment.

| Condition | PM supervision | Camera reward | Acquisition |
| --- | --- | --- | --- |
| Historical `mucar_v3_vehicle.yaml` | Vehicle only | Vehicle IoU | Original moving traffic/random ego waypoint; NPC-only target |
| [Two-task control](../configs/mucar_v3_vehicle_lane_vehicle_reward.yaml) | Vehicle + lane, coefficients 1/1 | Vehicle IoU | Reviewed static ego anchors; fresh seeded NPCs/weather; NPC + static vehicle targets |
| [Two-task joint](../configs/mucar_v3_vehicle_lane_joint_reward.yaml) | Identical two-task PM | 0.5 vehicle + 0.5 valid-cell lane IoU | Identical to two-task control |

Only the two new profiles form the controlled reward-objective comparison. Comparing them to historical vehicle-only V3 also changes architecture, supervision, donor and acquisition. There is no camera penalty. The camera space, PPO settings, six-observation FIFO and two full-buffer PM updates per nonempty decision remain unchanged. Each example contributes vehicle focal loss plus masked lane loss; actual 1–6-view examples are processed separately, without invented PM cameras. Reward uses the pre-update model and threshold 0.4. Missing/zero-valid lane supervision fails closed even in the vehicle-reward control; a known empty union retains the evaluator's zero-IoU rule.

The model keeps native Stage 1 output keys `bev` and `lane` (logits `[B,1,200,200]`). Inputs are only RGB, intrinsics and extrinsics. Targets are `vehicle_bev`, `lane_bev`, and Boolean `lane_valid`. No signal head or signal target placeholder is required. Acquisition can still control nuisance traffic lights and retain their simulator metadata; those are not model inputs or losses.

The provider reuses `capture_dataset_sample`, its semantic/depth/overhead teacher sensors, and `replay_saved_lane`. The reviewed negative ROIs are valid only at eight TRAIN and four VAL ego anchors. Both new profiles therefore freeze actors at these reviewed poses with the collector's **0.30 m clearance**, not the historical random-waypoint V3 0.10/0.05 m protocol. This is an explicit static acquisition distribution change. NPC placement/identity and weather are freshly seeded on each nonempty decision. The fixed overhead teacher keeps scoring targets independent of the candidate rig; mismatched reconstruction, frames, static geometry or insufficient NPC count are rejected. No Traffic Manager is used in this static collector path.

**Production donor admission** requires the completed 25k Stage 1 native checkpoint (100,000 updates, four epochs), its native integrity receipt, exact TRAIN/VAL manifests and original nuScenes initialization. The pinned [training-source snapshot](../configs/mucar_stage1_vehicle_lane_25k_source.json) identifies the original Stage 1 source including its uncommitted corrections. PPO has its own source fingerprint. Production admission rejects 10k donors and two-step preflight fixtures.

**Exploratory V2 donor admission** requires explicit selection of `v2_scc9120376_vehicle_lane_exploratory_v1` and SCC job 9120376's exact `last.ckpt` with SHA-256 `f7537b0071e7b0e45980bcfae1a3534a0efb2a9a20e386ec4b2ab826031a0ebd`. V2 trained for 25,000 updates on 10,000 six-view TRAIN scenes with NPC-only vehicle labels. Its 100-scene VAL scores do not establish performance on the current static-inclusive, variable-view protocol. The native receipt pins the dataset manifests and initializer. The archived prepared source tarball is a separate provenance reference because V2 did not embed per-file training source hashes.

Both paths strictly restore the PM, including the trained lane head. The policy independently loads every `backbone.cvt.encoder.*` tensor. Both reward objectives must use the same donor within a comparison. The exploratory protocol and checkpoint digest persist in the settings, checkpoint provenance and run summary. Resume uses the original settings and rejects mismatching provenance.

**Development data:** the old nine-layout vehicle-only bank is inadmissible here. The following manual preparation captures four reviewed VAL anchors, retains raw synchronized annotation evidence and pins actual NPC geometry/targets. Later fixed-one, fixed-six and random-six references replay recorded NPCs, and reject changed geometry or any target hash. The one-view baseline slices the same six-view RGB capture. These are development reference scores, not learned-rig TEST scores. The saved 1,500-scene VAL dataset is useful for fixed-input supervised evaluation, not arbitrary-camera replay. TEST is not read by this workflow.

### Two-task manual qualification and launch

Do not run these while Stage 1 occupies the GPU. Use the isolated integration source until the active training checkout can be reconciled safely. The temporary checkout is a local handoff, not an installed release; preserve it and its patch before removing `/tmp` contents. After an approved source reconciliation, use that repository root instead. Every operation requires fresh output paths. The following blocks are launch recipes, not evidence of live qualification.

For production, set `DONOR` to the completed native 25k Stage 1 checkpoint and set `DONOR_ARGS=()` in Bash. For the exploratory V2 experiment only, set both variables as follows on bu-desktop.

```bash
DONOR=/home/jungjae/project/ec518_project/outputs/archive/scc/scc-job-9120376/run/checkpoints/last.ckpt
DONOR_ARGS=(--donor-protocol v2_scc9120376_vehicle_lane_exploratory_v1)
```

Run the remaining steps from the same Bash shell. The control profile is `av_rig_design/configs/mucar_v3_vehicle_lane_vehicle_reward.yaml`. Use a fresh output root per objective and the same verified DEV bank.

```bash
cd /tmp/ec518-v3-vehicle-lane-integration
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCH_HOME=/home/jungjae/project/ec518_project/.cache/torch
PY="$PWD/.venv/bin/python"
PROFILE=av_rig_design/configs/mucar_v3_vehicle_lane_joint_reward.yaml
: "${DONOR:?Select a native Stage 1 checkpoint as described above}"
test -f "$DONOR"
BASE=$(mktemp -d /home/jungjae/project/ec518_project/outputs/archive/runs/camera_design/vehicle_lane.XXXXXXXX)
printf '%s\n' '{"protocol":"mucar_v3_vehicle_lane_fresh_v1","seed":2022,"host":"127.0.0.1","port":2070,"tm_port":8070,"timeout":120.0}' > "$BASE/scene.json"
```

First, after resource clearance and sequential CARLA 0.9.15 startup, verify preloaded empty asynchronous rendering-enabled Town03_Opt:2070 and Town05_Opt:2080. Do not use a server owned by collection. Prepare the new DEV bank **manually**; this operation renders four scenes but does not fit a model:

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-lane-development "$BASE/lane-dev" \
  --scene-config "$BASE/scene.json" --validation-port 2080
BANK="$BASE/lane-dev/manifest.json"
```

Prepare/admit offline, then manually check two synchronized fresh captures with the same fixed rig. Both masks are reconstructed and validated, vehicle targets must differ, and failures are preserved. Use a separate settings/output pair for PPO18:

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$BASE/capture-settings.json" "${DONOR_ARGS[@]}" \
  --scene-config "$BASE/scene.json" --bank "$BANK" --checkpoint "$DONOR" \
  --output "$BASE/capture" --device cpu --stop-timesteps 18 --validation-port 2080
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/capture-settings.json"
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/capture-settings.json" --capture-check

"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$BASE/ppo18-settings.json" "${DONOR_ARGS[@]}" \
  --scene-config "$BASE/scene.json" --bank "$BANK" --checkpoint "$DONOR" \
  --output "$BASE/ppo18" --device cpu --stop-timesteps 18 --validation-port 2080
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/ppo18-settings.json"
"$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/ppo18-settings.json" --execute
```

Normal BN is the default. If explicitly selecting the optional mode, add `--pm-bn-mode frozen_running_stats` only to fresh settings preparation and keep it fixed on resume. Passing CPU BN tests does not establish live frozen-BN superiority.

After inspecting PPO18, prepare and verify restoration before a manual PPO36 continuation. `--verify-restore` is offline; it verifies paired payload hashes and restores policy/PM optimizers, scheduler, ordered FIFO targets/validity, scene state and RNG. No schedule is extended:

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$BASE/ppo36-settings.json" \
  --original-settings "$BASE/ppo18-settings.json" \
  --resume-checkpoint "$BASE/ppo18/checkpoint-00000018" \
  --output "$BASE/ppo36" --stop-timesteps 36
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/ppo36-settings.json" --verify-restore
"$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/ppo36-settings.json" --execute
```

Only after live PPO18 and recovery36 pass, continue to exactly 5,004 decisions. Every 18-decision rollout retains a verified paired checkpoint before optional DEV. A DEV or cleanup failure leaves `INCOMPLETE` and does not invalidate an already verified pair. Recovery requires a fresh output and the original matching source, donor, objective, acquisition, BN mode and device.

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$BASE/full5004-settings.json" \
  --original-settings "$BASE/ppo36-settings.json" \
  --resume-checkpoint "$BASE/ppo36/checkpoint-00000036" \
  --output "$BASE/full5004" --stop-timesteps 5004
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/full5004-settings.json" --verify-restore
"$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/full5004-settings.json" --execute
```

For the vehicle-reward control, start again from the same Stage 1 donor with `PROFILE=av_rig_design/configs/mucar_v3_vehicle_lane_vehicle_reward.yaml` and a new `BASE`. The qualified DEV bank may be shared unchanged. Do not resume a joint-reward checkpoint under the control profile. If budgets differ, report actual completed decisions.

```bash
RUN="$BASE/full5004"
tail -n 1 "$RUN/progress.jsonl" | python3 -m json.tool
tail -n 1 "$RUN/rollouts.jsonl" | python3 -m json.tool
tail -n 1 "$RUN/analysis.jsonl" | python3 -m json.tool
du -sh "$RUN"
test ! -e "$RUN/INCOMPLETE" && python3 -m json.tool "$RUN/summary.json"
```

`progress.jsonl` records reward components, per-task losses, FIFO occupancy/scene IDs and target hashes. `rollouts.jsonl` records policy updates/KL/clipping/entropy and camera actions/rigs. `analysis.jsonl` records independent reference vehicle/lane IoU and the declared weighted objective; it is never PM training or PPO reward data.

A full run retains **278 paired checkpoints** across smoke/recovery/continuation directories. Persistent storage is approximately `278 × measured real paired-checkpoint bytes`, plus DEV annotation payloads, capture-check files and JSON logs. The four-layout DEV bank holds roughly 0.1 GB of uncompressed arrays by dimensions; actual compressed size is unmeasured. FIFO RGB/targets are serialized in each pair; do not estimate from a tiny synthetic checkpoint. Measure real PPO18 disk use and `timing_seconds`, including initial/periodic DEV capture, before estimating full-run time/storage. No two-task CARLA runtime or GPU capacity estimate is established yet. The real CPU fixture's 1/3/6-view forward timing is not an end-to-end PPO throughput estimate.

Selected-rig matched-scene development rendering is available through `FreshVehicleLaneDevelopmentProvider.capture(rig, 'design_validation')` and `evaluate_cases(..., supervision='vehicle_lane')`; it uses the same checked bank. The CLI runs fixed/random reference evaluation automatically. There is no standalone selected-rig/equal-adaptation TEST CLI, no automatic TEST selection, and no claim of final research evaluation completion. A fair selected-rig comparison still needs a declared equal-adaptation budget and untouched final cohort.


## Files

| File | Responsibility |
| --- | --- |
| [experiment.py](experiment.py) | CLI, profile validation, historical execution, shared construction |
| [fresh_experiment.py](fresh_experiment.py) | V3 settings, execution, frozen development references and recovery |
| [environment.py](environment.py) | Camera decisions, observations, reward, PM fitting and environment state |
| [vehicle_baseline.py](vehicle_baseline.py) | Historical DISeR vehicle-only implementation and CLI |
| [V3 vehicle profile](../configs/mucar_v3_vehicle.yaml) | Executable vehicle control, fixed/random references and budgets |
| [V3 C](../configs/mucar_v3_c_unvalidated.yaml) / [V3 D](../configs/mucar_v3_d_unvalidated.yaml) | Unvalidated multi-task configurations; execution is deliberately rejected |

## Implementation

| Protocol | PPO reward and next observation | Perception fitting | Evaluation |
| --- | --- | --- | --- |
| Historical shared panels | Separate design-validation capture | TRAIN panel, configured task losses | Development selection data |
| Historical vehicle banks | Replayed design-validation scenes | Replayed TRAIN vehicle targets | Fixed references and separate analysis layouts |
| `mucar_v3_fresh_v1` | Current fresh TRAIN capture, scored **before** fitting | Two mean-loss passes through a six-observation FIFO | Separate frozen development bank; never reward, PPO observation or FIFO |

V3 uses one learner, six decisions per episode, rollout 18/minibatch 6/10 PPO epochs, LR 0.0003, seed 2022 and vehicle foreground IoU@0.4 without a camera penalty. Empty rigs receive zero reward, no capture and no PM update. A nonempty rig draws one scene even if the action skips adding another camera. Its synchronized RGB/intrinsics/extrinsics become the next policy observation; labels only supervise/score the PM.

The vehicle CVT PM and policy encoder are separate donor-initialized models. Every retained FIFO example contributes `loss / FIFO_length` before each optimizer step. AdamW/OneCycle keeps max LR 0.0004, weight decay 0.01 and a 10,008-update horizon from the first smoke; resume does not extend it. Normal BN is the default. `--pm-bn-mode frozen_running_stats` retains donor running means, variances and counters during PM fitting while affine weights remain trainable. The mode is checkpoint provenance and cannot change on resume.

V3 reserves whole maps: TRAIN Town03_Opt, development Town05_Opt, TEST Town01_Opt. Each fresh capture requests 15 NPCs, records actual counts, scene seed, poses/boxes, frame IDs, calibration and target hash. The current protocol uses ego clearance 0.10 m, NPC clearance 0.05 m and at most eight ego attempts; only spawn collisions resample a waypoint on the same scene RNG. The historical 24-scene admission diagnostic allowed 12 attempts (23 first-attempt successes, one second-attempt success). Private Traffic Manager cache preparation and exact-frame validation are described in [simulation](../simulation/README.md).

This is an EC518 vehicle control, not an exact DISeR reproduction. Its donor, corrected coordinates/synchronization, reward source, next observation, FIFO loss and schedule differ from historical protocols. Changing finite-bank to fresh-scene execution does not isolate scene diversity alone.

## MuCaR V3 fresh-scene protocol

Run from the repository root on branch **`mucar_v3`**, after [environment and sequential CARLA setup](../../README.md). Commands here are source/parser-checked; preparation/CPU restoration and earlier normal-BN live 18/36 runs have separate recorded evidence. The finalized checkpoint/cleanup ordering is CPU-regression-verified, not a new live run. SCC CUDA and a long V3 run remain unverified.

### Required external inputs

| Input | Requirement |
| --- | --- |
| Stage 1 donor | Teammate scratch 10k vehicle checkpoint, epoch 28 / 17,500 updates; SHA256 `6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676` |
| Development bank | Manifest SHA256 `de37a124708c28d8a59ee5559f3357ab692918a8f0e809122c3daa60114a4e3d`, original completion receipt and all nine `analysis_validation` NPZ payloads |
| Constructor weights | EfficientNet-B4 cache under `$TORCH_HOME/hub/checkpoints/` |
| Simulator | Exclusive, empty, asynchronous, rendering-enabled TRAIN 2070/Town03_Opt and DEV 2080/Town05_Opt; free TM 8070 |

These ignored artifacts are not delivered by Git; obtain them separately. See the [dataset inventory](../../datasets/README.md). Do not substitute another Stage 1 checkpoint or regenerate the pinned development manifest under the same identity.

### Prepare settings and admit offline

Use the activated Python environment; change `DONOR` and `BANK` to provisioned absolute paths. Each settings file and run output must be new. This preparation does not contact CARLA.

```bash
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCH_HOME="$PWD/.cache/torch"
PY="$(command -v python)"
PROFILE=av_rig_design/configs/mucar_v3_vehicle.yaml
DONOR="$PWD/outputs/archive/deployments/vehicle_bank_long5004/assets/stage1.ckpt"
BANK="$PWD/outputs/archive/runs/camera_design/vehicle_bank_long_20261207/bank/manifest.json"
BASE="$PWD/outputs/archive/runs/camera_design/mucar_v3_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BASE"
printf '%s  %s\n' 6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676 "$DONOR" | sha256sum -c -
cat > "$BASE/scene.json" <<'JSON'
{
  "map_name": "Town03_Opt", "development_map": "Town05_Opt", "test_map": "Town01_Opt",
  "seed": 2022, "host": "127.0.0.1", "port": 2070, "tm_port": 8070,
  "timeout": 120.0, "warmup_frames": 0,
  "spawn_clearance": 0.05, "ego_spawn_clearance": 0.10, "max_spawn_attempts": 8
}
JSON
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$BASE/smoke18-settings.json" \
  --scene-config "$BASE/scene.json" --bank "$BANK" --checkpoint "$DONOR" \
  --output "$BASE/smoke18" --device cpu --stop-timesteps 18 --validation-port 2080
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/smoke18-settings.json"
```

Omitting `--pm-bn-mode` keeps normal BN; add `--pm-bn-mode normal` or `--pm-bn-mode frozen_running_stats` to **fresh preparation only** for an explicit control. Frozen BN has offline validation only, not a completed live V3 PPO trajectory. Profile-only inspection may show incomplete final-research requirements; settings admission checks the actual bounded execution inputs.

### Optional two-capture check and bounded execution

Prepare a separate output for capture validation, then launch only after checking simulator ownership/readiness. `--capture-check` loads no perception model and captures two fresh TRAIN scenes at the same fixed six-camera rig.

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$BASE/capture-settings.json" \
  --scene-config "$BASE/scene.json" --bank "$BANK" --checkpoint "$DONOR" \
  --output "$BASE/capture-check" --device cpu --stop-timesteps 18 --validation-port 2080
"$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/capture-settings.json" --capture-check
python -m json.tool "$BASE/capture-check/capture-check.json"

# Launch only after inspecting the two captures; this runs real PM/PPO fitting.
"$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/smoke18-settings.json" --execute
```

Check actual vehicle arrangements/target content, not just distinct scene IDs. Successful smoke evidence includes 18 decisions, three episodes, one rollout, ten PPO epochs/30 minibatch steps, two PM updates per nonempty decision, finite metrics and a verified `checkpoint-00000018`. Zero-camera decisions are valid. Passing mechanics does not establish useful camera-design performance.

### Development evaluation and recovery

`--execute` evaluates frozen fixed-one, fixed-six and three seeded random-six rigs on nine development layouts before training, every 108 decisions and at a bounded stop. The fixed-one baseline uses the first view of the six-camera capture. All valid random rigs are retained, not best-of-random selected. PM parameters/buffers, training counters and software RNG are preserved. These scores are reference-rig development results, not learned-rig TEST results. There is no standalone V3 evaluation-only CLI.

After each completed rollout and optimization, accounting/transition flush precedes paired save and payload-hash verification; optional development evaluation comes **after** that checkpoint. The pair retains policy/optimizer, PM/optimizer/scheduler, FIFO/order, provider scene RNG, observation/cameras/counters and source/configuration identity. A DEV failure leaves a valid checkpoint inside an `INCOMPLETE` run, records failure and attempts both logger/environment cleanup. No successful summary or automatic DEV retry is produced. Success is published only after mandatory cleanup succeeds.

Resume from a verified complete pair in a fresh output, including when its parent run is incomplete. Preserve the original source, scene specification, donor, device, BN mode and scheduler horizon; historical source fingerprints are not bypassed. A native crash mid-rollout does not create a checkpoint. At terminal 5004 a valid pair may have missing final DEV metrics; there is no evaluation-only recovery command.

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$BASE/continue36-settings.json" \
  --original-settings "$BASE/smoke18-settings.json" \
  --resume-checkpoint "$BASE/smoke18/checkpoint-00000018" \
  --output "$BASE/continue36" --stop-timesteps 36
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/continue36-settings.json" --verify-restore
# Separately launch after reviewing the offline restore receipt and simulator readiness.
"$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$BASE/continue36-settings.json" --execute
```

Software-state restoration does not serialize live CARLA physics or guarantee pixel-identical recapture. Do not use current source to resume a historical source-pinned pair without its matching deployment.

### Monitoring and evidence

```bash
RUN="$BASE/smoke18" # use "$BASE/continue36" for continuation
 tail -n 1 "$RUN/progress.jsonl" | python -m json.tool
 test ! -f "$RUN/rollouts.jsonl" || tail -n 1 "$RUN/rollouts.jsonl" | python -m json.tool
 test ! -f "$RUN/analysis.jsonl" || tail -n 1 "$RUN/analysis.jsonl" | python -m json.tool
 test ! -e "$RUN/INCOMPLETE" && python -m json.tool "$RUN/summary.json"
```

Progress records actual rigs, sampled normalized gates (not placement probabilities), fresh scene/target hashes, prefit reward, FIFO fitting losses and scheduler counts. Rollouts add PPO KL/clipping/entropy and timing. Postfit TRAIN IoU and development references use different inputs/rigs and are not a matched generalization contrast.

| Recorded local evidence (ignored archive) | Outcome and limitation |
| --- | --- |
| `outputs/archive/runs/camera_design/mucar_v3_two_capture.57rqigfb/` | Two valid different targets; fixed rig, synchronized RGB; different ego locations as well as NPCs |
| `outputs/archive/runs/diagnostics/v3-spawn-admission.ern96q5b/` |24/24 admitted,15NPCs each,24 distinct targets; diagnostic limit12, observed maximum2 |
| `outputs/archive/runs/camera_design/mucar_v3_ppo18.0d2orbsz/` | Failed at ego spawn during decision15;14 decisions/22PM updates, no rollout checkpoint |
| `outputs/archive/runs/camera_design/mucar_v3_ppo18_retry.jww7zp26/` | Normal-BN PPO18:15 fresh scenes,30PM updates, final rigs3/3/3; fixed-six DEV IoU@.4 .1294→.1364 |
| `outputs/archive/runs/camera_design/mucar_v3_ppo36_recovery.cMt2V9Qb/` | Normal-BN continuation:7 new scenes,14PM updates; cumulative22 scenes/44PM; final rigs1/0/5; within-run fixed-six DEV .1341→.1260 |
| `outputs/archive/runs/diagnostics/v3-frozen-bn-offline-20261213/` |12 saved TRAIN observations/24 updates per arm; six saved DEV scenes: normal .1212 vs frozen .1566 fixed-six IoU@.4; offline ablation, not live PPO or TEST |

Earlier private-TM-cache and ego-clearance failures remain in the archive. Simulation acquisition/collision recovery passed live checks; cleanup success reporting and checkpoint-before-DEV ordering passed CPU regressions. Long V3 training, SCC CUDA, selected-rig TEST, multi-task V3 PPO and long-run frozen-BN superiority remain unestablished.

## Verification

Run these offline checks from the repository root after setup. They use synthetic CPU fixtures, not CARLA or research training:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -B -m unittest tests.pipeline.test_fresh_experiment tests.pipeline.test_checkpoint -v
```

The checkpoint-order correction passed 18 focused tests. Full CPU discovery recorded 580 passes, one GPU-reservation skip and two existing historical additional-5k protocol-hash errors (583 total). Those guards remain strict; do not modify historical manifests to make current acquisition source match an old protocol.

## Historical protocols and procedures

The following procedures are retained for historical inspection and separately prepared reproductions. They are not prerequisites for V3. Saved settings can contain original absolute paths; use matching archived source/provenance for old checkpoints.

<details>
<summary>Historical shared-panel implementation and usage</summary>

## Workflow

In the historical panel profiles, each nonempty-rig step runs DV capture → TRAIN capture → frozen DV score and reward → TRAIN fitting with all three losses → transition.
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


</details>

<details>
<summary>Historical six-layout vehicle smoke and completed recovery</summary>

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
DONOR="$PWD/outputs/archive/runs/diagnostics/20261205_011201_tesu-ppo-vehicle-lane/assets/checkpoints/stage1.ckpt"
BASE="$PWD/outputs/archive/runs/camera_design/vehicle_bank_$(TZ=America/New_York date +%Y%m%d_%H%M%S)"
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

Completion requires 18 decisions, ten PPO optimization epochs / 30 action-head optimizer steps, all six distinct TRAIN masks actually used, actual PM update counts, camera-count/placement logs, final fixed-six design-validation vehicle IoU, paired checkpoint checksums and successful cleanup. `checkpoint-00000018/` contains the policy and native PM/optimizer/scheduler state. Design-validation is selection data, not independent final TEST. The `vehicle_bank_20261207_084145/smoke18` run completed manually with 78 PM updates; its first PPO optimization reported approximate KL 0.379 and clip fraction 47.2%. The completed continuation below records placement behavior after that first optimization.

### Decision 19–36 continuation from the completed bank smoke

The manually completed `vehicle_bank_20261207_084145/smoke18` run stopped at decision 18 with 78 of 108 PM OneCycle updates used. The bounded continuation retains the saved scheduler and PPO settings. At update 108 it switches the PM to evaluation mode, disables parameter gradients, checks every parameter and buffer hash during later scoring, and continues PPO to decision 36. This is an explicit PM freeze after the original schedule, not an extended or restarted LR cycle. No new scene bank or frozen baseline is collected.

For a new smoke experiment, keep `BASE` set to the fresh bank directory from the preceding steps. Its `settings.json` must identify a completed 18-decision predecessor by its actual path. Historical settings embed their original absolute paths. To read those with the original software use the archived replay layout documented in the [output index](../../outputs/README.md).

**Prepare and check the fresh continuation without CARLA RPC.**

```bash
: "${BASE:?Set BASE to the fresh bank run that completed its first rollout}"
PROFILE=av_rig_design/configs/vehicle_bank_smoke18.yaml
PY="$PWD/.venv/bin/python"
NEXT="$BASE/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_continue36"

"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-continuation "$NEXT-settings.json" \
  --original-settings "$BASE/settings.json" --output "$NEXT"
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$NEXT-settings.json" --verify-restore
```

Offline verification checks the checkpoint hashes and restores the policy, PM, optimizers, scheduler and RNG state on CPU. On the historical step-18 checkpoint the counts were 18 policy timesteps, 30 PPO action-head optimizer steps and 78 PM updates on the 108-step schedule.

**Manual launch** uses the new settings and an exclusively allocated CARLA server.

```bash
nice -n 10 "$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$NEXT-settings.json" --execute
```

The continuation stops at decision 36. Its `progress.jsonl` records each action, camera count, reward, cumulative PM updates and freeze status. Its `summary.json` records both rollouts, optimizer metrics, fixed-six TRAIN/design-validation IoU and final checkpoint verification. The ledger contains normalized gate actions. Placement probabilities were unavailable in the saved interface.

The first manual continuation wrote progress for decisions 19–26 and then encountered a CARLA RPC timeout before completing the rollout. Keep its `INCOMPLETE` output as evidence. The separately prepared `continue36-retry1-settings.json` starts from the unchanged decision-18 checkpoint and writes to a fresh `continue36-retry1/` directory. The interrupted rollout produced no decision-26 checkpoint.

The subsequent manually launched `continue36-retry1/` run **completed** decisions 19–36. It performed 30 additional PM updates (five per TRAIN layout), reached the original 108-update horizon at decision 23, and made no further PM updates from decision 24. It finished three episodes with two, three, and two cameras and saved a hash-verified paired checkpoint at decision 36. Fixed-six design-validation vehicle IoU at threshold 0.4 changed from 13.8586% before the continuation to 13.7813% afterward. This is a bounded camera-behavior diagnostic, not final TEST evaluation or a qualified camera-design result.

```bash
RECORDED=outputs/archive/runs/camera_design/vehicle_bank_20261207_084145/continue36-retry1
tail -n 1 "$RECORDED/progress.jsonl" | python3 -m json.tool
test ! -e "$RECORDED/INCOMPLETE" && python3 -m json.tool "$RECORDED/summary.json"
```



</details>

<details>
<summary>Historical shared-panel architecture (not V3 reward flow)</summary>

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
</details>

### Proposed SCC handoff and research comparisons

Do not submit the historical `scc_vehicle_bank_long.sh` unchanged for V3: its finite-bank validation/recovery assumptions belong to the historical protocol. After reviewing live capture, smoke and decision 36 receipts:

1. Freeze the reviewed V3 source in a new, separately hashed deployment. Include the vendored PPO/CVT, corrected rasterizer, calibration assets, profile and byte-identical scene JSON. Transfer only necessary source, donor, verified development bank and paired V3 checkpoint; use the existing SCC environment after import verification. Never overwrite the prior deployment or SCC job9143720.
2. Prepare SCC settings with CUDA from their first smoke. Device identity is part of checkpoint provenance: a local CPU checkpoint cannot silently become a CUDA resume. Perform a separate SCC CUDA 18 → CUDA 36 qualification from the same donor, with the same source, scene specification and full scheduler horizon. Preserve two exclusive worlds at TRAIN2070/development2080 and TRAIN Traffic Manager8070 with matching maps and GPU/Vulkan assignment. Restore qualification happens inside its allocated GPU job before RPC.
3. Prepare a cumulative5004 stop from the verified V3 checkpoint, keeping18-decision chunks, fixed10,008 PM horizon and 108-decision analyses. The generic shared experiment CLI performs the bounded run; the prepared `scripts/scc_mucar_v3.sh` owns two servers and requires separate scheduler qualification before production. No V3 cluster job or deployment is claimed ready from CPU tests alone.
4. Use measured live capture/rollout/update/reference timings to estimate wall time and memory. No estimate is inferred from the old fixed-bank throughput. Preserve incomplete receipts and paired checkpoints; only complete rollout checkpoints support recovery.

A remains the archived 60-layout vehicle protocol. B is the implemented fresh-scene vehicle control. C is the planned multi-task-capable vehicle-reward control, and D the planned vehicle+lane reward. C/D must share supervised objectives, initialization and adaptation budget, varying reward only; valid-cell lane masks and task admission remain required. Signal PPO is excluded here.

For final camera comparisons, preserve the actual selected rig separately from fixed references. Prepare several seeded random rigs with its camera count, hold each rig fixed on matched independent scenes, and report all samples; random-search selection is a different comparison. Record a nuScenes rig separately with its calibration provenance rather than relabeling the existing mixed fixed-six reference. Equal-adaptation budgets from a common TRAIN-only initializer and untouched TEST are still required before final camera-quality claims.

V3 is not an exact DISeR published-result reproduction. It uses the local donor, corrected coordinates/synchronization, explicit scoring mode, a corrected mean FIFO loss, disjoint whole-map splits, one worker and an EC518 AdamW/OneCycle schedule. The paper describes 18/6/10 with two workers; the released active script instead uses 2/2 with two workers. Its buffer appends observations despite the supplement's “episodes” wording, and its final-example-only loss defect is intentionally not reproduced. The bank-to-V3 change also alters reward source, next observation and fitting schedule; it does not isolate scene diversity. A later ablation should hold those components constant and vary only finite versus fresh scene sampling.


The SCC wrapper checks source and cache hashes, the assigned L40S/Vulkan device, fresh outputs and bounded settings before starting its two owned servers. It probes rendered RGB, runs the requested bound, verifies the paired checkpoint and writes `job-$JOB_ID/passed.json`. It accepts18 from the donor,36 from18, or5004 from a completed boundary of at least36. It does not launch a subsequent job or retry a failure. Live SCC PPO18/PPO36 execution passed for both DISeR-aligned reward arms; 5,004-decision execution remains unverified.

**Proposed deployment commands — only after source review and a separately authorized commit.** These commands transfer a fresh source snapshot, not historical datasets/checkpoints. The clean-tree requirement prevents omitting the new untracked V3 modules from `git archive`.

```bash
# bu-desktop; do not run until the V3 source commit is approved and complete.
cd /home/jungjae/project/ec518_project
(
  set -e
  test -z "$(git status --porcelain)"
  test "$(git branch --show-current)" = mucar_v3
  STAMP=$(date +%Y%m%d_%H%M%S)
  SNAPSHOT="$PWD/outputs/archive/deployments/mucar_v3_$STAMP"
  REMOTE="/projectnb/rlvn/projects/jungjae/ec518/experiments/mucar_v3_$STAMP"
  mkdir -p "$SNAPSHOT/source" "$SNAPSHOT/inputs"
  git archive HEAD | tar -x -C "$SNAPSHOT/source"
  cp "$BASE/scene.json" "$SNAPSHOT/inputs/scene.json"
  python3 - "$SNAPSHOT/source" <<'PYHASH'
import hashlib,sys
from pathlib import Path
root=Path(sys.argv[1])
paths=sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink()
             and p != root/'SOURCE_SHA256SUMS')
with (root/'SOURCE_SHA256SUMS').open('w') as out:
    for path in paths:
        out.write(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(root))+'\n')
PYHASH
  (cd "$SNAPSHOT/source" && sha256sum --quiet -c SOURCE_SHA256SUMS)
  ssh jungjae@scc1.bu.edu "mkdir '$REMOTE' '$REMOTE/source' '$REMOTE/inputs'"
  rsync -av --partial "$SNAPSHOT/source/" "jungjae@scc1.bu.edu:$REMOTE/source/"
  rsync -av --partial "$SNAPSHOT/inputs/" "jungjae@scc1.bu.edu:$REMOTE/inputs/"
  printf 'SCC deployment: %s\n' "$REMOTE"
)
```

On SCC set `DEPLOY_ROOT` to that printed directory. This reuses existing SCC donor, bank, CARLA and cache **read-only**. Preparation verifies the exact donor and development payloads, and stops if the historical inputs are missing.

```bash
# SCC login terminal: prepare only, then inspect settings.
PROJECT=/projectnb/rlvn/projects/jungjae/ec518
DEPLOY_ROOT=/absolute/path/printed/by/the/transfer
OLD="$PROJECT/experiments/20261207_vehicle_bank_long5004"
export EC518_DEPLOY="$DEPLOY_ROOT/source"
export EC518_PYTHON="$PROJECT/envs/ppo-vehicle-lane/bin/python"
export EC518_CARLA_ROOT="$PROJECT/experiments/20261205_ppo_vehicle_lane_504/assets/carla"
export EC518_OUTPUT_ROOT="$PROJECT/outputs/$(basename "$DEPLOY_ROOT")"
export EC518_TORCH_HOME="$OLD/.cache/torch"
export EC518_VULKAN_SELECTOR="$EC518_DEPLOY/external/select_carla_vulkan_gpu.py"
mkdir -p "$EC518_OUTPUT_ROOT"
cd "$EC518_DEPLOY"
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export TORCH_HOME="$EC518_TORCH_HOME"
PROFILE=av_rig_design/configs/mucar_v3_vehicle.yaml
(cd "$EC518_DEPLOY" && sha256sum --quiet -c SOURCE_SHA256SUMS)
export EC518_SETTINGS="$EC518_OUTPUT_ROOT/smoke18-settings.json"
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$EC518_SETTINGS" --scene-config "$DEPLOY_ROOT/inputs/scene.json" \
  --bank "$OLD/bank/manifest.json" --checkpoint "$OLD/assets/stage1.ckpt" \
  --output "$EC518_OUTPUT_ROOT/smoke18" --device cuda --stop-timesteps 18 --validation-port 2080
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" --run-settings "$EC518_SETTINGS"

# MANUAL SUBMISSION ONLY, after review. No job is submitted by preparation.
VARS=EC518_DEPLOY,EC518_PYTHON,EC518_CARLA_ROOT,EC518_SETTINGS,EC518_OUTPUT_ROOT,EC518_TORCH_HOME,EC518_VULKAN_SELECTOR
qsub -terse -P rlvn -pe omp 8 \
  -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=06:00:00,mem_per_core=8G \
  -o "$EC518_OUTPUT_ROOT" -v "$VARS" "$EC518_DEPLOY/scripts/scc_mucar_v3.sh"
```

After verifying that job's scheduler exit and `passed.json`, prepare36 and manually submit the same command with `EC518_SETTINGS` changed. After CUDA 36 passes, prepare5004 in the same way and submit only after choosing wall time from the measured smoke costs:

```bash
# Prepare CUDA 18 -> CUDA 36. Submit separately only after review.
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$EC518_OUTPUT_ROOT/continue36-settings.json" \
  --original-settings "$EC518_OUTPUT_ROOT/smoke18-settings.json" \
  --resume-checkpoint "$EC518_OUTPUT_ROOT/smoke18/checkpoint-00000018" \
  --output "$EC518_OUTPUT_ROOT/continue36" --stop-timesteps 36
export EC518_SETTINGS="$EC518_OUTPUT_ROOT/continue36-settings.json"

# Prepare CUDA 36 -> CUDA 5004 only after the separate36 job passes.
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$EC518_OUTPUT_ROOT/full5004-settings.json" \
  --original-settings "$EC518_OUTPUT_ROOT/continue36-settings.json" \
  --resume-checkpoint "$EC518_OUTPUT_ROOT/continue36/checkpoint-00000036" \
  --output "$EC518_OUTPUT_ROOT/full5004" --stop-timesteps 5004
export EC518_SETTINGS="$EC518_OUTPUT_ROOT/full5004-settings.json"
```

The future final-comparison plan is also preparation only. Supply two reviewed JSON documents, each with `rig` (native `[x,y,z,pitch,yaw,FoV]` rows) and nonempty `provenance`: the actually selected policy rig and the independently sourced nuScenes rig. The plan records three random rigs matched to the selected camera count, fixed references and unresolved common-initialization/equal-adaptation/TEST requirements without rendering:

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-comparison-plan "$BASE/final-comparison-plan.json" \
  --selected-rig /absolute/path/to/reviewed-selected-rig.json \
  --nuscenes-rig /absolute/path/to/reviewed-nuscenes-rig.json
```

Profiles [`mucar_v3_vehicle.yaml`](../configs/mucar_v3_vehicle.yaml), [`mucar_v3_c_unvalidated.yaml`](../configs/mucar_v3_c_unvalidated.yaml) and [`mucar_v3_d_unvalidated.yaml`](../configs/mucar_v3_d_unvalidated.yaml) separate B/C/D. The C/D coefficients are provisional; both profiles are deliberately rejected by execution admission. They preserve multi-task loss/reward separation and identify missing synchronized task labels. They are not validated experiments.

## Related documentation

- [Project setup and primary workflow](../../README.md)
- [Camera actions and policy features](../camera_design/README.md)
- [Perception training](../perception/README.md)
- [Simulation contracts](../simulation/README.md)
- [Evaluation scope](../evaluation/README.md)
- [Historical long-bank SCC run](../../docs/vehicle_bank_long_scc.md)
- [Chronological research results](../../outputs/README.md)
