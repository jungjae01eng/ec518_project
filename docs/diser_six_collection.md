# Six-camera CARLA pretraining collection

## Historical source compatibility

The commands below describe the recorded v2 acquisition procedure. Current source at `312a12b` fails the production launcher's frozen protocol check because `data_collection/capture.py` and `simulation/carla.py` changed during distributed PPO work. The gate also applies to `start --check` and `resume --check`.

Revision `583f017` matches all 15 inventoried acquisition-file hashes. This is a source match pending a disposable interrupted-prefix resume test. Before further historical acquisition, qualify that revision's recovery and retain the existing protocol, records and counters. Changing the pinned hash alone does not establish equivalent collection behavior.

| Protocol identity | SHA-256 |
| --- | --- |
| Saved production protocol | `9316fff8db0d904ba65e4f28960156eafa0a1199dcb4c561f9929ba1685598c4` |
| Reconstructed with source at `312a12b` | `7b7c23df05235b88807a1df38d9baa9256c957d680e44b823ca513a7ffea58e3` |

The BU archive `outputs/archive/runs/diagnostics/20261121_133742_diser-one-frame-validation/expected-production-protocol.json` retains the original protocol. This ignored artifact must be obtained separately from a clean checkout. Existing-data verification uses the dataset's saved protocol. Run from the repository root with the pinned environment activated and set `DATASET` to the actual collection root.

```bash
DATASET="/absolute/path/to/20261121_multitask_pretrain_25k_v2"
python -B -m av_rig_design.data_collection.diser_25k_launcher status --output "$DATASET"
python -B -m av_rig_design.data_collection.diser_dataset --verify --output "$DATASET"
```

Status reads progress. Verification prints hash-verified TRAIN/VAL counts and manifest status; a verified partial prefix still has work remaining. The historical launcher commands in the next section require the source/resume qualification above. Creating another frozen prefix also checks acquisition source identity, while verifying an existing frozen snapshot uses its retained receipt.

## Acquisition procedure and targets

The desktop launcher targets **one record from each of 25,000 separately seeded TRAIN trajectories**. Each record contains six synchronized RGB images, calibration and three-task labels. At the configured target, TRAIN contains 150,000 rig RGB images for perception and 25,000 separate overhead RGB witnesses for lane-label review.

| Setting | Randomized protocol |
| --- | --- |
| Splits | TRAIN uses Town03_Opt with all map layers and seeds 42–25,041. Optional VAL uses 1,500 separate trajectories in Town05_Opt with seeds 1,000,042–1,001,541. |
| Scene | Released road-waypoint and weather draws, two requested nearby NPCs, ego and NPC Autopilot, 5 cm spawn clearance. |
| Cadence | Run 150 synchronous 0.05 s ticks. Save only loop step 50, at snapshot `trial_start_frame + 51`. The remaining ticks preserve the time elapsed between trials on the natural traffic-light clock. |
| Rig | Six independent uniform mounts per trial in ego coordinates. x ±2.090605 m, y ±0.997059 m, z 1.385296–1.885296 m. Pitch ±20°, yaw ±180°, horizontal FoV 50–120°, roll 0°. |
| Record | Six real 400 × 224 RGB views, measured intrinsics and extrinsics, vehicle BEV, lane BEV with validity, and a governing-signal state with eligibility and per-view visibility evidence. |

The DISeR paper describes randomized rigs. The public disk scraper chooses among 700 catalog entries with only three distinct layouts. Six independent uniform mounts are our reconstruction of the published objective using the released design bounds. The historical sampling distribution is unknown. Camera count remains variable in PPO. The released catalog and the earlier ten-record randomized pilot are documented in the desktop verification archive. [Paper §4.2.1](https://openaccess.thecvf.com/content/ICCV2023/papers/Klinghoffer_DISeR_Designing_Imaging_Systems_with_Reinforcement_Learning_ICCV_2023_paper.pdf#page=7) · [Released camera search space](https://github.com/tzofi/diser/blob/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655/av_rig_design/env.py#L180-L201)

## Additional 5,000 TRAIN scenes on bu-desktop2

The [additional5k profile](../av_rig_design/configs/diser_random_six_additional5k_v2.yaml) keeps the original v2 acquisition procedure. It draws ordinary random scenes with natural signal phases, without signal quotas, eligibility screening or scheduled pauses. It does not guarantee 5,000 usable signal examples. Vehicle, lane and lane-validity targets remain present for joint training.

| Difference | Original 25k | Additional 5k |
| --- | --- | --- |
| TRAIN target | 25,000 trajectories | 5,000 trajectories |
| TRAIN seeds | 42–25,041 | 25,042–30,041 |
| Sample IDs | `train-0000000`–`train-0024999` | `train-0025000`–`train-0029999` |
| Local trial directory indices | 0–24,999 | 0–4,999, with sample index offset 25,000 |
| Destination | `datasets/20261121_multitask_pretrain_25k_v2` | `datasets/20261205_multitask_pretrain_5k_v2` |
| tmux session | `ec518-diser-random-25k` | `ec518-diser-random-5k` |
| Provenance | Historical source/config hashes | New pinned profile/source hashes, including offset-aware writer and loader |

Town03_Opt, all map layers, waypoint/weather/NPC sampling, Autopilot, randomized six-camera bounds, natural phases, 150 ticks, retained tick 51, sensor resolutions and format version 3 are unchanged. The optional VAL definition is retained to satisfy the native protocol; this launcher collects TRAIN only and leaves VAL empty. Different seeds avoid repeated indexed draws, not repeated junctions.

No new signal metadata is needed. `annotations.signal` records controller identity, state/frame, association status and per-view visibility. `auxiliary_evidence.light_records` retains OpenDRIVE IDs and world head corners. Each projected head hull gives a rectangle by floor/ceil of its pixel bounds, clipped to 400×224. Raw semantics/depth, calibration and frame IDs retain the visibility evidence. Missing/out-of-view projections are not fabricated. Absence and unresolved association remain distinct. These annotation-only inputs never become PM prediction inputs.

Transfer the prepared code once from bu-desktop, before starting the new collection. The bundle contains the reviewed uncommitted source, not datasets, checkpoints or an environment. Do not update that deployment while it owns a collection.

```bash
rsync -av --progress \
  "$HOME/project/ec518_project/outputs/archive/runs/diagnostics/20261205_additional5k-preparation/code/" \
  bu-desktop2:~/ec518_additional5k_v2/
```

The prepared source bundle runs separately from the workstation checkout, using its existing Python environment and CARLA assets. After transferring the bundle, run this setup on bu-desktop2. Override `CARLA_ROOT` if its installation is elsewhere. These commands do not install dependencies.

```bash
CODE="$HOME/ec518_additional5k_v2"
PROJECT="$HOME/project/ec518_project"
cd "$CODE"
sha256sum --quiet -c SOURCE_SHA256SUMS
export PYTHONPATH="$CODE"
PY="$PROJECT/.venv/bin/python"
CONFIG="$CODE/av_rig_design/configs/diser_random_six_additional5k_v2.yaml"
DATASET="$PROJECT/datasets/20261205_multitask_pretrain_5k_v2"
CARLA_ROOT="$PROJECT/assets/carla/0.9.15"
LAUNCHER=av_rig_design.data_collection.diser_25k_launcher
```

Use an idle GPU on bu-desktop2; inspect `nvidia-smi` before launching. Preflight is read-only. It checks pinned source/configuration, existing simulator/collector ownership, required CARLA files, port availability and disk space. It requires approximately **80.3 GiB free** initially, including 15% size margin and an 8 GiB reserve. Space checks adapt to observed record sizes. Remote host availability is verified by this command, not by the preparation on bu-desktop.

```bash
"$PY" -B -m "$LAUNCHER" start --config "$CONFIG" --output "$DATASET" \
  --server-root "$CARLA_ROOT" --check
```

Launch starts CARLA and a detached worker supervised by the existing bounded recovery mechanism. It targets all 5,000 records continuously. RPC/streaming ports 2076–2078 and Traffic Manager port 8176 are unchanged. Leave any existing owner running and launch only after preflight passes.

```bash
"$PY" -B -m "$LAUNCHER" start --config "$CONFIG" --output "$DATASET" \
  --server-root "$CARLA_ROOT"
```

Status is read-only; resume verifies existing records and preserves retry history. Run resume only after an interrupted collection has stopped.

```bash
"$PY" -B -m "$LAUNCHER" status --config "$CONFIG" --output "$DATASET"
"$PY" -B -m "$LAUNCHER" resume --config "$CONFIG" --output "$DATASET" \
  --server-root "$CARLA_ROOT"
```

Final verification must report 5,000 complete TRAIN records. Expect 30,000 rig RGB images and 5,000 overhead RGB witnesses within the NPZ files. Logs and crash history remain under the dataset's `launcher/` and `server-episodes/`; `launcher/verified-train.json` records completion. Keep the deployed source bundle unchanged for later resume. Historical 25k resume still requires its original source qualification; this new profile does not bypass that gate.

```bash
"$PY" -B -m av_rig_design.data_collection.diser_dataset --verify --output "$DATASET"
```

## Run on the BU desktop

From the repository root, check the inputs and then start the detached collection. These historical shell wrappers require the Python environment at `.venv/bin/python`; they do not use `EC518_PYTHON`. The second command starts CARLA and writes records. The source/resume qualification above must pass first.

```bash
./scripts/start_diser_25k.sh --check
./scripts/start_diser_25k.sh
```

| Command | Purpose |
| --- | --- |
| `./scripts/status_diser_25k.sh` | Print the committed TRAIN count, next index, tmux status and latest log. |
| `tmux -L default attach -t ec518-diser-random-25k` | Watch live output. Press **Ctrl-b**, then **d** to detach. |
| `./scripts/resume_diser_25k.sh` | Verify the one-frame cohort under its writer lease and retry the first unpublished trajectory. |
| `.venv/bin/python -B -m av_rig_design.data_collection.diser_dataset --verify --output datasets/20261121_multitask_pretrain_25k_v2` | Hash-check published records against the manifests. |

The default destination is `datasets/20261121_multitask_pretrain_25k_v2`. Set `DISER_25K_OUTPUT` to a new directory under an existing parent to use another disk. Keep the same value on resume. The launcher uses the repository environment, `CARLA_ROOT` (default `assets/carla/0.9.15`), RPC ports 2076–2078 and Traffic Manager port 8176. Override the latter with `--port` and `--tm-port`.

A manual start accepts a new name or a matching prepared, unstarted directory. The worker runs to 25,000 TRAIN trials with no scheduled approval stop. Signal class, visibility and lane coverage do not affect admission. Each record and its trial receipt are published together. Recovery verifies hashes and reconciles any published trial ahead of its manifest before deriving the next seed. An unpublished trial retries its own seed. Independent CARLA renders may differ.

The launcher automatically retries a capture timeout only when that attempt's server records confirm SIGSEGV before cleanup began. Each attempt uses a fresh Python worker because Traffic Manager can retain its listener after CARLA crashes. The supervisor waits for that worker to exit, waits 60 seconds, checks process/port ownership and disk space, then reuses native recovery. At most three retries are allowed without committed progress and six within one hour. Reservations and crash evidence persist in `launcher/crash-recovery.json` and `server-episodes/`; restarting the launcher does not reset them. `status_diser_25k.sh` reports the totals. Retry exhaustion requires investigation before another run. Do not delete history to bypass the limit.

Before exiting after a verified CARLA crash, the worker saves `launcher/retry-decision-<attempt-token>.json` atomically. It binds the decision to that worker, dataset, protocol, episode and crash-record hashes. The supervisor checks it again after exit, allowing recovery even if the worker subsequently aborts during native shutdown. An abort without that matching decision is not retryable. Keep these decision files with the crash history.

Integrity errors, uncertain crash evidence, shutdown-only CARLA faults, occupied resources and disk failures stop collection. Ctrl-C in the attached tmux session, SIGTERM and SIGHUP stop the supervisor without retrying. Detaching with Ctrl-b then d leaves it running. Automatic retries apply to the desktop start/resume launcher, not the separate native VAL command below.

`protocol.json` binds the plan, bounds and capture sources. `train/manifest.json` indexes `train/trials/trial-NNNNNN/<sample-id>.npz`. Trial receipts record SHA-256 and actor cleanup. Attempt logs live in `launcher/`, simulator logs in `server-episodes/`. Full verification writes `launcher/verified-train.json`. The TRAIN launcher also prepares an empty VAL manifest. The separate 1,500 VAL records require an explicit run with the same [production plan](../av_rig_design/configs/diser_random_six_collection_v2.yaml).

To collect VAL later, finish TRAIN and release the simulator first. Use the same data root and protocol.

```bash
.venv/bin/python -B -m av_rig_design.data_collection.diser_dataset --resume \
  --config av_rig_design/configs/diser_random_six_collection_v2.yaml \
  --output "${DISER_25K_OUTPUT:-$PWD/datasets/20261121_multitask_pretrain_25k_v2}" \
  --split val --server-root "${CARLA_ROOT:-$PWD/assets/carla/0.9.15}"
```

## Run a bounded randomized pilot

```bash
export CARLA_ROOT="$PWD/assets/carla/0.9.15"
export PILOT="$PWD/outputs/archive/runs/diagnostics/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_diser-one-frame-pilot"
plan=av_rig_design/configs/diser_random_six_pilot_v2.yaml
.venv/bin/python -B -m av_rig_design.data_collection.diser_dataset --new \
  --config "$plan" --output "$PILOT" --split train --trial-limit 1 --server-root "$CARLA_ROOT"
.venv/bin/python -B -m av_rig_design.data_collection.diser_dataset --resume \
  --config "$plan" --output "$PILOT" --split train --server-root "$CARLA_ROOT"
.venv/bin/python -B -m av_rig_design.data_collection.diser_dataset --resume \
  --config "$plan" --output "$PILOT" --split val --server-root "$CARLA_ROOT"
.venv/bin/python -B -m av_rig_design.data_collection.diser_dataset --verify --output "$PILOT"
```

The first command saves one TRAIN record. Resuming verifies its hash and starts with the next trial. The [pilot plan](../av_rig_design/configs/diser_random_six_pilot_v2.yaml) sets the bounded split sizes. A changed acquisition protocol requires a new directory.

## Read the labels

| Field | Interpretation |
| --- | --- |
| `image`, `intrinsics`, `extrinsics` | Six RGB views, intrinsics from each sensor’s horizontal FoV and image dimensions, and ego-to-optical extrinsics from its measured pose. Array index pairs each RGB with its own calibration and measured mount. Historical camera names are slot aliases in randomized records. |
| `vehicle_boxes_ego_carla`, `bev` | Measured non-ego box corners and footprints on the CVT grid. At 0.5 m per cell, +10 m forward/+4 m right is row 80, column 108. |
| `bev_released` | Diagnostic output of the historical rasterizer. Per-frame metadata distinguishes literal output, a bounded float-roundoff repair, or an unavailable reference. Training reads `bev`. |
| `lane_bev`, `lane_valid` | Depth-observed RoadLines plus buffered, fully supported non-road ground negatives. Visible conflicting road layers veto negative labels. Missing or occluded cells stay unknown. |
| `signal_state`, `signal_eligible` | Red=0, yellow=1, green=2. An unambiguous same-lane stop can govern the ego before a later fork. Junction starts and unresolved matches retain unknown targets. Metadata records absent, unresolved or uniquely associated signals and per-view visibility. |

Use the same saved records for vehicle-only and three-task training. Switching supervision on those records preserves the RGB, calibration and vehicle targets byte-for-byte. Physically removing sensors and rendering a new world can change RGB even when the camera poses and vehicle masks agree.

The label decoder reads saved evidence after the trial. Auxiliary sensors observe the same ticks. Lane coverage, signal presence, visibility and class do not govern scene selection. The overhead teacher and per-camera semantic/depth are saved as evidence outside the perception inputs. Optimized and regular towns use the same installed OpenDRIVE road definitions here. Their visuals can differ.

See the [perception guide](diser_six_training.md) for the CPU DataLoader check and the separate A100 smoke test.

## Previous protocols

The retired catalog run saved 500 records from 50 trajectories. Its signal review and hash-bound annotation overlay remain under `outputs/archive/runs/diagnostics/20261121_123959_diser-randomized-six-validation/` on the BU desktop. Recomputing the overlay from scratch requires the retired raw NPZs.

The randomized v1 pilot in the same archive also saved ten frames per trajectory. Its counts, timings and manifests describe that earlier protocol. Production begins with a new empty one-record-per-trajectory cohort.
