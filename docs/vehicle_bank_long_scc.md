# Vehicle bank long PPO on SCC

SCC job `9143720` completed the 5,004-decision vehicle-only finite-bank experiment on December 7, 2026. Scheduler accounting recorded `failed=0` and `exit_status=0`. The job resumed the paired checkpoint at decision 36 from preflight `9143458` and verified the final `checkpoint-00005004`. The run used all 60 TRAIN masks across 29,526 cumulative perception optimizer steps. Both CARLA children reported segmentation faults during shutdown after the checkpoint verification.

The SCC records are under `/projectnb/rlvn/projects/jungjae/ec518/outputs/vehicle_bank_long5004`. See `job-9143720/job.log` for execution and `full5004-replayfix1/{summary.json,rollouts.jsonl,analysis.jsonl}` for results. The source for that run is pinned by [SOURCE_SHA256SUMS](../SOURCE_SHA256SUMS), SHA-256 `7c25607deb6d6befdeb289ac01da7bb7dadfb095644e254f4049ad065ab2f9be`. From the baseline checkout root, `sha256sum --quiet -c SOURCE_SHA256SUMS` checks all 277 deployed source entries, including the [Vulkan selector](../external/select_carla_vulkan_gpu.py). The source manifest includes five generated CVT package metadata files. This baseline tracks those exact files because the SCC launcher checks their bytes. The bank, model weights, and run outputs are provisioned separately.

### Replay correction after failed preflight 9141097

Preflight 9141097 rendered RGB and reached PPO, then CARLA rejected an ego spawn at its retained-frame pose. The [replay helper](../av_rig_design/simulation/vehicle_bank_replay.py) tries the saved pose, then bounded vertical clearances on collision. It moves each registered, physics-disabled actor back to its recorded pose before the synchronized tick and verifies poses, boxes, and vehicle masks. Job 9143458 verified this correction through decision 36, including recovery in a fresh process and RGB on both servers.

On **bu-desktop**, transfer only the fresh 20 MiB corrected source bundle. Keep the previously transferred bank, donor, EfficientNet file and failed job artifacts intact:

```bash
cd /home/jungjae/project/ec518_project
DEPLOY="$PWD/outputs/deploy/vehicle_bank_long5004_replayfix1/source"
REMOTE=/projectnb/rlvn/projects/jungjae/ec518/experiments/20261207_vehicle_bank_long5004_replayfix1
(cd "$DEPLOY" && sha256sum --quiet -c SOURCE_SHA256SUMS)
ssh jungjae@scc1.bu.edu "mkdir '$REMOTE' '$REMOTE/source'"
rsync -av --partial "$DEPLOY/" "jungjae@scc1.bu.edu:$REMOTE/source/"
```

In a **new SCC terminal**, prepare a fresh settings and output path. Admission is CPU only; it does not contact CARLA. The bank and asset paths point to the already verified first transfer:

```bash
PROJECT=/projectnb/rlvn/projects/jungjae/ec518
OLD="$PROJECT/experiments/20261207_vehicle_bank_long5004"
NEW="$PROJECT/experiments/20261207_vehicle_bank_long5004_replayfix1"
export EC518_DEPLOY="$NEW/source"
export EC518_PYTHON="$PROJECT/envs/ppo-vehicle-lane/bin/python"
export EC518_CARLA_ROOT="$PROJECT/experiments/20261205_ppo_vehicle_lane_504/assets/carla"
export EC518_TORCH_HOME="$OLD/.cache/torch"
export EC518_VULKAN_SELECTOR="$EC518_DEPLOY/external/select_carla_vulkan_gpu.py"
export EC518_OUTPUT_ROOT="$PROJECT/outputs/vehicle_bank_long5004"
export EC518_SETTINGS="$EC518_OUTPUT_ROOT/preflight18-replayfix1-settings.json"
cd "$EC518_DEPLOY"
sha256sum --quiet -c SOURCE_SHA256SUMS
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export TORCH_HOME="$EC518_TORCH_HOME" CUDA_VISIBLE_DEVICES=''
PROFILE=av_rig_design/configs/vehicle_bank_long5004.yaml
"$EC518_PYTHON" -B -m av_rig_design.simulation.vehicle_bank_long verify \
  --manifest "$OLD/bank/manifest.json"
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$EC518_SETTINGS" \
  --bank "$OLD/bank/manifest.json" --checkpoint "$OLD/assets/stage1.ckpt" \
  --output "$EC518_OUTPUT_ROOT/preflight18-replayfix1" \
  --host 127.0.0.1 --port 2070 --validation-port 2080 \
  --device cuda --stop-timesteps 18
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$EC518_SETTINGS"
```

Submit only this new live preflight. It is a separate job with a fresh output; no part of job 9141097 is resumed:

```bash
VARS=EC518_DEPLOY,EC518_PYTHON,EC518_CARLA_ROOT,EC518_SETTINGS,EC518_OUTPUT_ROOT,EC518_TORCH_HOME,EC518_VULKAN_SELECTOR
PREFLIGHT_JOB=$(qsub -terse -P rlvn -pe omp 8 \
  -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=06:00:00,mem_per_core=8G \
  -o "$EC518_OUTPUT_ROOT" -v "$VARS" \
  "$EC518_DEPLOY/scripts/scc_vehicle_bank_long.sh" preflight)
export PREFLIGHT_JOB
printf 'Corrected preflight job: %s\n' "$PREFLIGHT_JOB"
```

Use the monitoring and pass-receipt checks in section 3 below. For section 4, use this new job's receipt and its `recovery36/checkpoint-00000036` with `--original-settings "$EC518_OUTPUT_ROOT/preflight18-replayfix1-settings.json"`. The original failed job is never an eligible resume source.

The long bank contains 60 TRAIN layouts, the original three design-validation layouts, and nine additional Town05 analysis layouts. PPO samples six distinct TRAIN layouts at each nonempty decision. The original optional placement gate, six-decision episodes, vehicle IoU reward at threshold 0.4, PPO `n_steps=18`, minibatch 6, ten epochs, and learning rate 0.0003 remain explicit in [`vehicle_bank_long5004.yaml`](../av_rig_design/configs/vehicle_bank_long5004.yaml). The PM OneCycle horizon is 30,024 sampled-case updates. Fixed one- and six-camera scores on matched captures are required before PPO. The first full job resumes from a separately verified decision-36 checkpoint.

**Current bank recovery:** the first manual capture stopped after 60 TRAIN and six of nine added validation layouts because one natural-night RGB view failed an overly strict brightness cutoff. The saved view is spatially nonconstant and its frame and vehicle target pass. A revised blank-frame check and one-time migration preserve the 66 accepted layouts and the rejected raw evidence. On bu-desktop, before any transfer, run this offline migration and then resume only the missing three validation layouts against an exclusive, empty, asynchronous CARLA server on port 2070:

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
BANK="$PWD/outputs/camera_design/vehicle_bank_long_20261207/bank"
ORIGIN="$PWD/outputs/camera_design/vehicle_bank_20261207_084145/bank/manifest.json"
mkdir -p "$BANK/quarantine"
mv -n "$BANK/vehicle-analysis_validation-006.npz" "$BANK/quarantine/"
.venv/bin/python -B -m av_rig_design.simulation.vehicle_bank_long migrate --output "$BANK"
nice -n 10 .venv/bin/python -B -u -m av_rig_design.simulation.vehicle_bank_long capture \
  --origin-manifest "$ORIGIN" --output "$BANK" \
  --host 127.0.0.1 --port 2070 --tm-port 8070 --timeout 120 \
  --exclusive-server --resume
.venv/bin/python -B -m av_rig_design.simulation.vehicle_bank_long verify \
  --manifest "$BANK/manifest.json"
```

The migration command is offline and validates the exact interrupted manifest and source hash. The capture command alone contacts CARLA. Transfer the bank only after `complete.json` exists and `verify` reports 60/3/9 distinct masks.

## 1. Stage immutable inputs from bu-desktop

Run these commands in a **new bu-desktop terminal** after the expanded bank's `complete.json` exists. Set `BANK` to its actual output location; the command fails if the bank is incomplete or its source code differs. The source and model assets have already been staged locally; this block verifies them before transfer.

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export CUDA_VISIBLE_DEVICES=''
PY="$PWD/.venv/bin/python"
BANK="$PWD/outputs/camera_design/vehicle_bank_long_20261207/bank"
ASSETS="$PWD/outputs/deploy/vehicle_bank_long5004/assets"
SELECTOR="$PWD/external/select_carla_vulkan_gpu.py"
DEPLOY="$PWD/outputs/deploy/vehicle_bank_long5004/source"

test -f "$BANK/complete.json"
"$PY" -B -m av_rig_design.simulation.vehicle_bank_long verify --manifest "$BANK/manifest.json"
(cd "$ASSETS" && sha256sum --quiet -c SHA256SUMS)
test -f "$SELECTOR"
printf '%s  %s\n' \
  39a3428f69b8fed811fae397129fb655fc117ee896c38cc97604390ef79ac6ca \
  "$SELECTOR" | sha256sum -c -
test -f "$DEPLOY/SOURCE_SHA256SUMS"
(cd "$DEPLOY" && sha256sum --quiet -c SOURCE_SHA256SUMS)
cmp "$SELECTOR" "$DEPLOY/external/select_carla_vulkan_gpu.py"
```

Use a **fresh** SCC experiment directory. These are project-account example paths; inspect storage permissions and choose the real `BANK` path before pasting. `scc1.bu.edu` will request authentication.

```bash
REMOTE=/projectnb/rlvn/projects/jungjae/ec518/experiments/20261207_vehicle_bank_long5004
ssh jungjae@scc1.bu.edu "mkdir '$REMOTE' '$REMOTE/source' '$REMOTE/assets' '$REMOTE/bank'"
rsync -av --partial "$DEPLOY/" "jungjae@scc1.bu.edu:$REMOTE/source/"
rsync -av --partial "$ASSETS/" "jungjae@scc1.bu.edu:$REMOTE/assets/"
rsync -av --partial "$BANK/" "jungjae@scc1.bu.edu:$REMOTE/bank/"
```

CARLA 0.9.15 is an additional large asset. On SCC, use an existing **verified** CARLA root if one is available. The older deployment at `/projectnb/rlvn/projects/jungjae/ec518/experiments/20261205_ppo_vehicle_lane_504/assets/carla` is a candidate, not a confirmed installation. The required file is `$EC518_CARLA_ROOT/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping`. If it is absent, transfer the local 0.9.15 tree into `$REMOTE/assets/carla/0.9.15` from bu-desktop:

```bash
ssh jungjae@scc1.bu.edu "mkdir -p '$REMOTE/assets/carla/0.9.15'"
rsync -av --partial --exclude='*.log' \
  /home/jungjae/project/ec518_project/assets/carla/0.9.15/ \
  "jungjae@scc1.bu.edu:$REMOTE/assets/carla/0.9.15/"
```

## 2. Verify SCC paths and prepare preflight settings

In an **SCC login terminal**, set `EC518_CARLA_ROOT` to the existing verified root or the transferred root. The SCC Python path is the environment used in earlier PPO work; its version and actual CUDA device are checked again inside the allocated job. The two CARLA servers use disjoint RPC/streaming port blocks 2070–2072 and 2080–2082. The bank's traffic-manager ports must remain disjoint (historically 8070 and 8080). The wrapper verifies all ports before launching servers.

```bash
export PROJECT=/projectnb/rlvn/projects/jungjae/ec518
export EC518_DEPLOY="$PROJECT/experiments/20261207_vehicle_bank_long5004/source"
export EC518_ASSETS="$PROJECT/experiments/20261207_vehicle_bank_long5004/assets"
export EC518_BANK="$PROJECT/experiments/20261207_vehicle_bank_long5004/bank/manifest.json"
export EC518_PYTHON="$PROJECT/envs/ppo-vehicle-lane/bin/python"
export EC518_CARLA_ROOT="$PROJECT/experiments/20261207_vehicle_bank_long5004/assets/carla/0.9.15"
export EC518_TORCH_HOME="$PROJECT/experiments/20261207_vehicle_bank_long5004/.cache/torch"
export EC518_VULKAN_SELECTOR="$EC518_DEPLOY/external/select_carla_vulkan_gpu.py"
export EC518_OUTPUT_ROOT="$PROJECT/outputs/vehicle_bank_long5004"

test -x "$EC518_CARLA_ROOT/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
test -x "$EC518_PYTHON"
(cd "$EC518_DEPLOY" && sha256sum --quiet -c SOURCE_SHA256SUMS)
(cd "$EC518_ASSETS" && sha256sum --quiet -c SHA256SUMS)
mkdir -p "$EC518_TORCH_HOME/hub/checkpoints" "$EC518_OUTPUT_ROOT"
cp -n "$EC518_ASSETS/efficientnet-b4-6ed6700e.pth" \
  "$EC518_TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth"
printf '%s  %s\n' \
  6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959 \
  "$EC518_TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth" | sha256sum -c -

cd "$EC518_DEPLOY"
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export TORCH_HOME="$EC518_TORCH_HOME"
export CUDA_VISIBLE_DEVICES=''
PROFILE=av_rig_design/configs/vehicle_bank_long5004.yaml
"$EC518_PYTHON" -B -m av_rig_design.simulation.vehicle_bank_long verify \
  --manifest "$EC518_BANK"
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$EC518_OUTPUT_ROOT/preflight18-settings.json" \
  --bank "$EC518_BANK" \
  --checkpoint "$EC518_ASSETS/stage1.ckpt" \
  --output "$EC518_OUTPUT_ROOT/preflight18" \
  --host 127.0.0.1 --port 2070 --validation-port 2080 \
  --device cuda --stop-timesteps 18
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$EC518_OUTPUT_ROOT/preflight18-settings.json"
```

The final command is a CPU file/model admission. It makes no CARLA RPC calls. Confirm the bank reports 60 distinct TRAIN, three historical design-validation, and nine analysis-validation vehicle masks before submission. The bank's origin directory and source manifest are carried byte-for-byte; do not regenerate the bank on SCC.

## 3. Submit one live rendering and PPO recovery preflight

Submit only the preflight job. It starts two CARLA 0.9.15 servers on the allocated L40S, loads Town03_Opt and Town05_Opt, checks one 400×224 nonuniform RGB frame from each, records combined GPU memory, runs the frozen one/six-camera baseline, executes 18 PPO decisions and a real PPO optimization, then restores the paired checkpoint in a fresh process and executes decisions 19–36. Failure stops the job and its owned servers without an automatic retry.

```bash
export EC518_SETTINGS="$EC518_OUTPUT_ROOT/preflight18-settings.json"
VARS=EC518_DEPLOY,EC518_PYTHON,EC518_CARLA_ROOT,EC518_SETTINGS,EC518_OUTPUT_ROOT,EC518_TORCH_HOME,EC518_VULKAN_SELECTOR
PREFLIGHT_JOB=$(qsub -terse -P rlvn -pe omp 8 \
  -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=06:00:00,mem_per_core=8G \
  -o "$EC518_OUTPUT_ROOT" -v "$VARS" \
  "$EC518_DEPLOY/scripts/scc_vehicle_bank_long.sh" preflight)
export PREFLIGHT_JOB
printf 'Preflight job: %s\n' "$PREFLIGHT_JOB"
```

Read-only monitoring:

```bash
qstat -j "$PREFLIGHT_JOB" 2>&1 | head -n 25
PREFLIGHT_DIR="$EC518_OUTPUT_ROOT/job-$PREFLIGHT_JOB"
tail -n 40 "$PREFLIGHT_DIR/job.log"
tail -n 5 "$PREFLIGHT_DIR/gpu-telemetry.log"
test -f "$PREFLIGHT_DIR/preflight-passed.json" && python3 -m json.tool "$PREFLIGHT_DIR/preflight-passed.json"
```

The pass receipt appears only after both RGB probes, the frozen baseline, a complete decision-18 checkpoint, and a fresh-process decision-36 recovery. Check scheduler accounting as well: `qacct -j "$PREFLIGHT_JOB" | grep -E '^(failed|exit_status)'` should show two zeros. If `preflight-passed.json` is absent, inspect `job.log`, `carla-2070.log`, `carla-2080.log`, `unreal-*.log`, `rgb-*.json`, `ppo.log`, and `recovery36.log`. A socket listener alone is insufficient evidence of a working renderer.

## 4. Submit the full run manually after preflight passes

The command below creates a **new** settings file and output directory. It retains the original 30,024-step PM scheduler and all donor, bank, source, action, and PPO provenance. Its checkpoint is the preflight's complete decision-36 pair. This is a new job allocation; it starts its own two CARLA servers, verifies restored state, and continues to cumulative decision 5,004. Expected complete boundaries are analysis checkpoints every 108 decisions and rolling recovery checkpoints every 18 decisions (latest two), with a final `checkpoint-00005004`.

```bash
export EC518_PREFLIGHT_MARKER="$EC518_OUTPUT_ROOT/job-$PREFLIGHT_JOB/preflight-passed.json"
test -f "$EC518_PREFLIGHT_MARKER"
RECOVERY_CKPT="$EC518_OUTPUT_ROOT/job-$PREFLIGHT_JOB/recovery36/checkpoint-00000036"
test -f "$RECOVERY_CKPT/checkpoint.json"

"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$EC518_OUTPUT_ROOT/full5004-settings.json" \
  --original-settings "$EC518_OUTPUT_ROOT/preflight18-settings.json" \
  --resume-checkpoint "$RECOVERY_CKPT" \
  --output "$EC518_OUTPUT_ROOT/full5004" --stop-timesteps 5004

export EC518_SETTINGS="$EC518_OUTPUT_ROOT/full5004-settings.json"
VARS=EC518_DEPLOY,EC518_PYTHON,EC518_CARLA_ROOT,EC518_SETTINGS,EC518_OUTPUT_ROOT,EC518_TORCH_HOME,EC518_VULKAN_SELECTOR,EC518_PREFLIGHT_MARKER
TRAIN_JOB=$(qsub -terse -P rlvn -pe omp 8 \
  -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=48:00:00,mem_per_core=8G \
  -o "$EC518_OUTPUT_ROOT" -v "$VARS" \
  "$EC518_DEPLOY/scripts/scc_vehicle_bank_long.sh" train)
export TRAIN_JOB
printf 'Full job: %s\n' "$TRAIN_JOB"
```

For a checkpoint saved on a GPU, do not run `--verify-restore` from a CPU-only SCC login shell or with `CUDA_VISIBLE_DEVICES=''`: its saved CUDA RNG state requires one visible CUDA device. The `train` wrapper performs the exact restore check on its assigned L40S **before** starting either CARLA server or executing PPO. A failed login-shell restore check leaves the prepared settings intact; verify the output directory is still absent, then submit using those settings. This occurred after preflight job 9143458 passed (`failed 0`, `exit_status 0`): `full5004-replayfix1-settings.json` was prepared, but the CPU-only restore command stopped at `CUDA RNG device count differs`. No full job was submitted by that command.

Read-only status:

```bash
qstat -j "$TRAIN_JOB" 2>&1 | head -n 25
tail -n 40 "$EC518_OUTPUT_ROOT/job-$TRAIN_JOB/job.log"
tail -n 3 "$EC518_OUTPUT_ROOT/full5004/rollouts.jsonl"
tail -n 1 "$EC518_OUTPUT_ROOT/full5004/analysis.jsonl"
ls -ld "$EC518_OUTPUT_ROOT/full5004"/checkpoint-* | tail -n 5
```

The score logs record sampled TRAIN target hashes, per-layout exposure, camera counts, placement gates, reward, fixed one/six reference IoU, PM update counts, PPO approximate KL, clip fraction, entropy, update time, and GPU telemetry. The analysis gate may stop a run before decision 5,004 if fixed-six validation degrades; inspect its `summary.json` and complete checkpoint instead of treating it as a pass. Design-validation remains development selection data, not untouched TEST evidence.

Compare completed analysis checkpoints without loading a model or contacting CARLA:

```bash
RUN="$EC518_OUTPUT_ROOT/full5004"
python3 - "$RUN/analysis.jsonl" <<'PY'
import json
import sys
from pathlib import Path
for line in Path(sys.argv[1]).read_text().splitlines():
    row = json.loads(line)
    ref = row['reference']
    historical = ref['historical_design_validation']
    independent = ref['independent_design_validation']
    print(row['timestep'],
          'historical six:', historical['fixed_six']['scores']['vehicle'],
          'independent one:', independent['fixed_one']['scores']['vehicle'],
          'independent six:', independent['fixed_six']['scores']['vehicle'],
          'health:', row['health'],
          'checkpoint:', row['checkpoint'])
PY
```

If an allocation ends early, never reuse its output path or relaunch blindly. Inspect `INCOMPLETE`, `rollouts.jsonl`, `analysis.jsonl`, `job.log`, and the newest checkpoint containing both `policy.zip` and `training.pt` plus `checkpoint.json`. For a scheduler interruption or server failure, prepare a fresh output path from that complete checkpoint using the original `preflight18-settings.json` and `--prepare-long-resume ... --stop-timesteps 5004`; the submitted wrapper performs `--verify-restore` on its allocated GPU. If `summary.json` says `stopped_health_gate`, review the fixed-six validation evidence before deciding whether to resume. The wrapper checks the preflight receipt and the checkpoint boundary again. Preserve prior outputs for analysis.

For example, after verifying a complete decision-108 checkpoint, manually submit a fresh recovery job:

```bash
RECOVERY_CKPT="$EC518_OUTPUT_ROOT/full5004/checkpoint-00000108"
test -f "$RECOVERY_CKPT/checkpoint.json"
NEXT="$EC518_OUTPUT_ROOT/recovery-from-108"
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$NEXT-settings.json" \
  --original-settings "$EC518_OUTPUT_ROOT/preflight18-settings.json" \
  --resume-checkpoint "$RECOVERY_CKPT" \
  --output "$NEXT" --stop-timesteps 5004
export EC518_SETTINGS="$NEXT-settings.json"
VARS=EC518_DEPLOY,EC518_PYTHON,EC518_CARLA_ROOT,EC518_SETTINGS,EC518_OUTPUT_ROOT,EC518_TORCH_HOME,EC518_VULKAN_SELECTOR,EC518_PREFLIGHT_MARKER
RECOVERY_JOB=$(qsub -terse -P rlvn -pe omp 8 \
  -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=48:00:00,mem_per_core=8G \
  -o "$EC518_OUTPUT_ROOT" -v "$VARS" \
  "$EC518_DEPLOY/scripts/scc_vehicle_bank_long.sh" train)
printf 'Recovery job: %s\n' "$RECOVERY_JOB"
```

The wrapper requires at least **16 GiB free** under the output path after source, bank, CARLA, and constructor weights are staged. That includes room for retained analysis checkpoints, rolling recovery checkpoints, and an 8 GiB reserve. Confirm free space with `df -h "$EC518_OUTPUT_ROOT"` before submission; a transferred CARLA tree needs roughly 20 GiB additional space at the asset location.

The previous local 18-decision run took about 356 seconds in total on CPU, including roughly 222 seconds of capture and 101 seconds of PPO optimization. That suggests a many-hour full run even with faster SCC GPU inference. SCC preflight 9143458 verified rendering on both servers. Use the SCC rollout timing for estimates on the SCC hardware.

## Bu-desktop fallback if SCC rendering fails

This uses one manually started, exclusively owned local CARLA server on port 2070 and CPU fitting. The server must render usable RGB and have no unrelated task actors; switching between Town03_Opt and Town05_Opt makes this slower than the two-server SCC plan. The expanded bank must already have passed `verify`. These commands do not reuse the exhausted historical 36-decision checkpoint.

In a separate bu-desktop terminal, after confirming port 2070 and the simulator GPU are free, start only this server and leave its terminal open:

```bash
cd /home/jungjae/project/ec518_project
./assets/carla/0.9.15/CarlaUE4.sh \
  -RenderOffScreen -nosound -unattended -carla-rpc-port=2070
```

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TORCH_HOME="$PWD/.cache/torch"
PY="$PWD/.venv/bin/python"
PROFILE=av_rig_design/configs/vehicle_bank_long5004.yaml
LONG="$PWD/outputs/camera_design/vehicle_bank_long_20261207"
BANK="$LONG/bank/manifest.json"
DONOR="$PWD/outputs/deploy/vehicle_bank_long5004/assets/stage1.ckpt"
"$PY" -B -m av_rig_design.simulation.vehicle_bank_long verify --manifest "$BANK"
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-settings "$LONG/local18-settings.json" --bank "$BANK" \
  --checkpoint "$DONOR" --output "$LONG/local18" \
  --host 127.0.0.1 --port 2070 --device cpu --stop-timesteps 18
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$LONG/local18-settings.json" --baselines
nice -n 10 "$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$LONG/local18-settings.json" --execute
```

After `local18/summary.json` says `completed_bounded_run`, exercise recovery and then launch the long segment manually. Each segment has a fresh output directory and the same original 30,024-step PM horizon.

```bash
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$LONG/local36-settings.json" \
  --original-settings "$LONG/local18-settings.json" \
  --resume-checkpoint "$LONG/local18/checkpoint-00000018" \
  --output "$LONG/local36" --stop-timesteps 36
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$LONG/local36-settings.json" --verify-restore
nice -n 10 "$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$LONG/local36-settings.json" --execute
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$LONG/local5004-settings.json" \
  --original-settings "$LONG/local18-settings.json" \
  --resume-checkpoint "$LONG/local36/checkpoint-00000036" \
  --output "$LONG/local5004" --stop-timesteps 5004
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$LONG/local5004-settings.json" --verify-restore
nice -n 10 "$PY" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$LONG/local5004-settings.json" --execute
```
