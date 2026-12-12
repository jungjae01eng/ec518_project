# Two-workstation vehicle/lane PPO smoke

`bu-desktop` renders Town03_Opt on 2050 and Town05_Opt on 2060. `bu-desktop2` runs the existing native PM/PPO learner against an explicit server address. Machine paths and addresses are CLI arguments and generated run settings.

The current smoke stops at 18 decisions. It preserves the 504-decision profile, 1512-update PM schedule, PPO rollout 18, minibatch 6 and 10 epochs, PM batch size 1, up to six 224 × 400 inputs, three PM updates per nonempty rig, and CD reward vehicle/lane/signal 0.5/0.5/0. Supervised PM loss weights remain 1/.01/.001. The native checkpoint and canonical-label checks stay enabled.

## Verified status

Local CPU admission loaded the copied Stage 1/Stage 2 checkpoint pair. Both desktop servers passed RPC and actual RGB, including the first server after the second started. Exact recorded-NPC replay passed all three prescribed TRAIN and three design-validation captures locally and remotely from desktop2. The first remote learner attempt then timed out receiving an overhead annotation frame. The operator’s terminal reported completion of the subsequent 18-decision learner retry. [Attempt evidence](../outputs/ppo_diagnostics/05-distributed-attempts.json)

Evidence is under the local `outputs/archive/runs/camera_design/experiment_b/20261205_distributed/` directory. `geometry-mismatch/comparison.json` preserves the original seed-only replay rejection. `replay-preflight/preflight.json` records the successful six-case replay. The capture now recreates the ordered NPC blueprints, colors and full poses recorded in the canonical scene, with physics disabled. It fails without resampling if a prescribed actor cannot spawn. Ordinary dataset collection retains its original sampler. Canonical masks, geometry tolerance and exact vehicle-target checks are unchanged.

## Required inputs and machine-specific setup

Work from the checkout root on each machine with the EC518 environment active. The simulator machine needs CARLA 0.9.15 with both towns, a free NVIDIA GPU and ports 2050–2052/2060–2062. The learner needs an allocated GPU, the EfficientNet-B4 constructor cache under `TORCH_HOME`, and this separately provisioned workspace:

```text
workspace/
├── INPUT_SHA256SUMS
├── assets/checkpoints/
│   ├── stage1.ckpt
│   └── stage2.ckpt
└── inputs/
    ├── scenes/
    ├── panels.json
    └── canonical_original/
```

`prepare` validates the retained canonical evidence and creates local `inputs/canonical/`, `inputs/distributed_profile.yaml`, and `inputs/distributed-relocation.json`. `check` then admits the models and inputs on CPU. These commands write receipts under their explicit output directories. A clean checkout needs the original workspace from an authorized artifact source; the private BU transfer command below is one existing source. The checkpoints must be the matching retained donor pair, not arbitrary Stage 1/2 weights.

The BU `VK_ICD_FILENAMES` value is installation-specific. Confirm the installed NVIDIA ICD path before using it. Pass the simulator address through `--host`; RPC and camera streaming must be reachable from the learner. Allocate one learner for these worlds across both workstations.

## Simulator workstation

The examples below use the BU workstation paths. On the learner, set `CARLA_HOST` to the simulator workstation’s reachable address. Both machines need the same source revision and pinned environment. Inspect existing simulator ownership before launching a new exclusive session. The historical session was named `ec518-distributed-carla`; its recorded state is not a current process check. Use fresh output directories, such as a new `ATTEMPT` value, for each invocation.

```bash
cd "$HOME/project/ec518_project"
BASE="$PWD/outputs/archive/runs/camera_design/experiment_b/20261205_distributed"
ATTEMPT="$BASE/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_smoke18"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  bash scripts/distributed_ppo.sh servers \
  --workspace "$BASE/workspace" --output "$ATTEMPT/servers" \
  --carla-root "$PWD/assets/carla/0.9.15"
```

The launcher checks free ports and GPU availability, starts each server in its own process group, verifies its map and RGB, and waits. Its interruption handler stops only its servers. Exactly one learner owns ticks and capture actors. Other clients must not advance these worlds during a run.

CARLA listens on TCP 2050/2051/2052 and 2060/2061/2062. Learner RPC and camera streaming require 2050/2051 and 2060/2061. The additional endpoints are simulator internal services. No router forwarding or firewall expansion is part of this launcher. Peer reachability is verified by the actual capture preflight, not a successful ping. Check peer reachability from the designated learner workstation.

## Learner workstation

Run on `bu-desktop2` with the existing EC518 environment. Synchronize the source revision before running, then copy immutable experiment inputs. Source weights and canonical raw/target bytes are verified with the supplied manifest. Preparation rebuilds local paths without modifying those source files.

```bash
cd "$HOME/project/ec518_project"
BASE="$PWD/outputs/archive/runs/camera_design/experiment_b/20261205_distributed"
ATTEMPT="$BASE/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_smoke18"
# bu-desktop is the SSH alias in rsync. Use the simulator address reachable from the learner for RPC.
: "${CARLA_HOST:?Set CARLA_HOST to the simulator host address}"
mkdir -p "$BASE/workspace"
rsync -av --exclude='/inputs/canonical/' \
  --exclude='/inputs/distributed_profile.yaml' --exclude='/inputs/distributed-relocation.json' \
  'bu-desktop:project/ec518_project/outputs/archive/runs/camera_design/experiment_b/20261205_distributed/workspace/' \
  "$BASE/workspace/"
(cd "$BASE/workspace" && sha256sum -c INPUT_SHA256SUMS)
export EC518_PYTHON="$(command -v python)"
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh prepare \
  --workspace "$BASE/workspace" --output "$ATTEMPT/prepare" --host "$CARLA_HOST"
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh check \
  --workspace "$BASE/workspace" --output "$ATTEMPT/cpu-check" --host "$CARLA_HOST"
```

Use a fresh `--output` for each invocation. The following preflight tests both remote maps, streaming, synchronization and strict canonical matching with CPU model admission. It never performs PPO training. Stop if any command fails.

```bash
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh preflight \
  --workspace "$BASE/workspace" --output "$ATTEMPT/remote-preflight" --host "$CARLA_HOST"
```

After the remote preflight passes, this command starts GPU learning on desktop2. It repeats admission and preflight before executing 18 decisions. It cannot progress to 36 or 504.

```bash
bash scripts/distributed_ppo.sh learn \
  --workspace "$BASE/workspace" --output "$ATTEMPT/smoke18" --host "$CARLA_HOST"
```

### Bounded waits on a slow connection

The recorded simulator workstation link was 100 Mb/s during the failed attempt. To allow delayed delivery, pass `--sensor-receive-timeout 120` to both preflight and learning. This gives all sensors for one simulation frame a shared 120-second receive budget starting after its synchronous tick returns. It changes neither the frozen dataset configuration nor the selected frames, camera resolution, annotations, or training schedule. A missing or future frame still fails the run, with no automatic decision retry.

For a fresh attempt from the original checkpoint pair, use new output directories. The following block stops if preflight fails and starts GPU learning only after it succeeds.

```bash
(
set -e
cd "$HOME/project/ec518_project"
BASE="$PWD/outputs/archive/runs/camera_design/experiment_b/20261205_distributed"
ATTEMPT="$BASE/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_smoke18"
# bu-desktop is the SSH alias in rsync. Use the simulator address reachable from the learner for RPC.
: "${CARLA_HOST:?Set CARLA_HOST to the simulator host address}"
export EC518_PYTHON="$(command -v python)"
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh preflight \
  --workspace "$BASE/workspace" --output "$ATTEMPT/remote-preflight-deadline120" \
  --host "$CARLA_HOST" --sensor-receive-timeout 120
bash scripts/distributed_ppo.sh learn \
  --workspace "$BASE/workspace" --output "$ATTEMPT/smoke18-deadline120" \
  --host "$CARLA_HOST" --sensor-receive-timeout 120
)
```

Sensor timings and failures are flushed to `sensor-waits.jsonl` beside preflight logs and under `run/` during learning. Records identify the scene, sensor, requested frame, warmup iteration and elapsed wait. The deadline is also recorded in run settings and checkpoint provenance. Omitting the option retains the existing receive behavior. Do not edit the generation configuration to change a transport timeout.

The 120-second path passed a local live check of all six cases, with 36 synchronized frames and 756 successful sensor receives. The operator’s terminal recorded 18 decisions, 36 perception updates, 72 capture queries and 4,874.994 s for the remote retry. The local archive lacks its final learner receipt. See the local `outputs/archive/runs/camera_design/experiment_b/20261205_distributed/deadline120-verification.json` receipt for timings and regression results.

## Results and measurement

Successful preflight writes `preflight.json` with `status: canonical_capture_passed`, `cases.train: 3` and `cases.design_validation: 3`. CPU admission writes `admission.json` with `admitted_without_rpc`. Neither receipt establishes a completed training rollout.

For the learner, inspect all of the following under the selected smoke output:

| Artifact | Completion check |
| --- | --- |
| `invocation-end.json` | `status` is `completed` |
| `run/summary.json` | `status` is `completed_bounded_run`, `timesteps` is 18, and the chunk records PPO update timing |
| `run/transitions.jsonl` | 18 rows, with PM updates for nonempty rigs |
| `run/checkpoint-00000018/` | `policy.zip`, `training.pt` and checksum manifest `checkpoint.json` exist |
| `INCOMPLETE` markers in run/checkpoint directories | Removed after successful publication and cleanup |

The transition ledger is flushed after a complete rollout and checkpoint. An empty ledger during capture cannot establish that no decisions have occurred. `sensor-waits.jsonl` and the launcher log provide earlier progress evidence.

Each invocation saves its command/runtime identity, five-second GPU samples in `gpu.csv`, logs and `invocation-end.json` with total elapsed time. The learner's native `run/` directory contains transitions, summary, and paired checkpoints. Completed 18-decision evidence requires a successful native summary, 18 transition rows, PM updates for nonempty rigs, PPO optimization and a complete `checkpoint-00000018` directory.

`transitions.jsonl` reports each decision's seconds and TRAIN/design-validation `capture_seconds`, including transport, annotations and provider checks. Per-chunk `summary.json` timing includes rollout and PPO update wall time. PPO update timing includes native progress bookkeeping and excludes checkpoint writing. GPU synchronization occurs at measured phase boundaries. These metrics describe measured software execution, not perception accuracy or camera-design gains.

Copy the actual simulator invocation directory onto desktop2 to keep the final experiment group together. Replace the source path below with that run's absolute directory on bu-desktop.

```bash
rsync -av 'bu-desktop:/absolute/path/to/simulator-attempt/servers/' \
  "$ATTEMPT/simulator-evidence/"
```

## SCC L40S diagnostic

This section preserves the SCC diagnostic route referenced by the root README. It requires BU SCC access and the existing `experiments/20261205_ppo_vehicle_lane_504/` deployment under the SCC EC518 project root. The corrected script overlay and hash manifests are local artifacts under `outputs/archive/runs/diagnostics/scc-job-9111190/corrected/`; provision them separately from an authorized source. `bu-scc` is the operator's SSH alias. These commands are machine-specific and require that original deployment. Local checks passed, but live L40S startup, RGB rendering and PPO completion remain unverified.

Job 9111190 ran on scc-j03 with an L40S. CPU admission and the Vulkan UUID check passed. The original polling loop reached get_server_version after confirming its own listening socket on 2050, then exhausted its 180-second deadline. The validation server never reached its readiness check. Both native logs show exit requests before signal 11, consistent with a cleanup fault. The original logs cannot establish the exact crash time or native initialization cause.

The downloaded tesu_ppo scripts match the archived local originals byte for byte. The supplied L40S job differs from the A100 wrapper in GPU selection. Original downloaded evidence remains in the parent directory, with EVIDENCE_SHA256SUMS.

The update changes startup orchestration only. It uses fresh clients after the owned listener appears, accepts a standard shell launcher's child only within the owned session and process group, records shutdown chronology, and requires RPC plus a real 400x224 RGB witness before starting the second server. The existing 180-second deadline remains. The original direct launch stays the training default. The current development profile remains vehicle/lane reward 0.5/0.5, signal reward 0, PPO minibatch6 and rollout18, PM horizon1512, total budget504.

### Install from BU desktop

Transfer only the corrected scripts and instructions into a staging directory. This command submits no job.

```bash
FIX="$HOME/project/ec518_project/outputs/archive/runs/diagnostics/scc-job-9111190/corrected"
REMOTE=/projectnb/rlvn/projects/jungjae/ec518/experiments/20261205_ppo_vehicle_lane_504
rsync -av "$FIX/" "bu-scc:$REMOTE/rpc-diagnostic-update/"
```

On SCC, confirm the previous job has ended with `qstat -u "$USER"`. Then apply the verified update once. The original scripts and bundle manifest are archived before replacement. All existing output directories and experimental inputs stay in place.

```bash
(
set -euo pipefail
cd /projectnb/rlvn/projects/jungjae/ec518/experiments/20261205_ppo_vehicle_lane_504
sha256sum -c rpc-diagnostic-update/SOURCE_SHA256SUMS
(cd rpc-diagnostic-update && sha256sum -c SHA256SUMS)
BACKUP=outputs/scc/before-rpc-update-9111190
mkdir "$BACKUP"
cp -a scripts BUNDLE_SHA256SUMS "$BACKUP/"
cp rpc-diagnostic-update/scripts/tesu_ppo.py scripts/tesu_ppo.py
cp rpc-diagnostic-update/scripts/tesu_ppo.sh scripts/tesu_ppo.sh
cp rpc-diagnostic-update/scripts/scc_ppo_l40s.sh scripts/scc_ppo_l40s.sh
python3 - <<'PY'
import hashlib
from pathlib import Path
changed = {'scripts/tesu_ppo.py', 'scripts/tesu_ppo.sh', 'scripts/scc_ppo_l40s.sh'}
p = Path('BUNDLE_SHA256SUMS')
rows = []
for row in p.read_text().splitlines():
    old_hash, name = row.split('  ', 1)
    if name in changed:
        continue
    rows.append(row)
for name in sorted(changed):
    rows.append(hashlib.sha256(Path(name).read_bytes()).hexdigest() + '  ' + name)
p.write_text('\n'.join(rows) + '\n')
PY
sha256sum --quiet -c BUNDLE_SHA256SUMS
)
```

A second application intentionally fails the original-source check. Inspect the saved backup and installed hashes instead of replacing the original evidence.

### Submit only the startup diagnostic

```bash
cd /projectnb/rlvn/projects/jungjae/ec518/experiments/20261205_ppo_vehicle_lane_504
qsub -P rlvn -N ec518_rpc_diag -o outputs/scc \
  -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=01:00:00,mem_per_core=8G \
  -v COMPUTE_MODE=Default scripts/scc_ppo_l40s.sh diagnostic
```

The job reuses the existing PPO environment, eight CPU slots and scheduler-assigned GPU checks. It tests standard-shell single startup, direct-binary single startup, then a serial pair using a successful method. Direct is preferred if both singles succeed. Each isolated trial is cleaned up before the next starts. The first server is checked again while the second is resident. No PPO executes in this mode.

`outputs/scc/job-JOB_ID/diagnostic.log` gives the attempt directory. In that directory, inspect `diagnostic-status.log`, each trial's `launch.log`, `lifecycle.log`, `check-*.log`, `carla-*.stdout.log`, `carla-*.stderr.log`, any `unreal-*.log`, and `rgb-*/rgb-*.ppm` with JSON frame/statistics receipts. An absent Unreal log is evidence to retain. A first-image timeout or uniform image is a failed rendering check, with no conclusion about hardware support.

### Submit the 18-decision smoke after inspection

Require status0 for both `direct-single` and `direct-serial-pair`, inspect the RGB witnesses and shutdown records, then submit this separate job. If only shell startup succeeds, review that difference before changing the training launch method.

```bash
qsub -P rlvn -N ec518_ppo_smoke18 -o outputs/scc \
  -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=02:00:00,mem_per_core=8G \
  -v COMPUTE_MODE=Default scripts/scc_ppo_l40s.sh smoke
```

Success requires the existing native `verify-stage` checks and `outputs/scc/job-JOB_ID/checkpoint-18.txt`. The smoke mode exits at18. Review it before considering36 and504. No live L40S RPC, rendering, or PPO success is claimed by the local tests.
