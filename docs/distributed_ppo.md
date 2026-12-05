# Two-workstation vehicle/lane PPO smoke

`bu-desktop` renders Town03_Opt on 2050 and Town05_Opt on 2060. `bu-desktop2` runs the existing native PM/PPO learner against an explicit server address. Machine paths and addresses are CLI arguments and generated run settings.

The current smoke stops at 18 decisions. It preserves the 504-decision profile, 1512-update PM schedule, PPO rollout 18, minibatch 6 and 10 epochs, PM batch size 1, up to six 224 × 400 inputs, three PM updates per nonempty rig, and CD reward vehicle/lane/signal 0.5/0.5/0. Supervised PM loss weights remain 1/.01/.001. The native checkpoint and canonical-label checks stay enabled.

## Verified status

Local CPU admission loaded the copied Stage 1/Stage 2 checkpoint pair. Both desktop servers passed RPC and actual RGB, including the first server after the second started. Exact recorded-NPC replay passed all three prescribed TRAIN and three design-validation captures locally and remotely from desktop2. The first remote learner attempt then timed out receiving an overhead annotation frame. No complete live PPO rollout has passed yet.

Evidence is under the local `outputs/camera_design/experiment_b/20261205_distributed/` directory. `geometry-mismatch/comparison.json` preserves the original seed-only replay rejection. `replay-preflight/preflight.json` records the successful six-case replay. The capture now recreates the ordered NPC blueprints, colors and full poses recorded in the canonical scene, with physics disabled. It fails without resampling if a prescribed actor cannot spawn. Ordinary dataset collection retains its original sampler. Canonical masks, geometry tolerance and exact vehicle-target checks are unchanged.

## Simulator workstation

For a new exclusive simulator session, use a fresh output directory. An existing `ec518-distributed-carla` tmux session already started by this task owns the current servers. Inspect that session before launching another.

```bash
cd "$HOME/project/ec518_project"
BASE="$PWD/outputs/camera_design/experiment_b/20261205_distributed"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  bash scripts/distributed_ppo.sh servers \
  --workspace "$BASE/workspace" --output "$BASE/servers" \
  --carla-root "$PWD/assets/carla/0.9.15"
```

The launcher checks free ports and GPU availability, starts each server in its own process group, verifies its map and RGB, and waits. Its interruption handler stops only its servers. Exactly one learner owns ticks and capture actors. Other clients must not advance these worlds during a run.

CARLA listens on TCP 2050/2051/2052 and 2060/2061/2062. Learner RPC and camera streaming require 2050/2051 and 2060/2061. The additional endpoints are simulator internal services. No router forwarding or firewall expansion is part of this launcher. Peer reachability is verified by the actual capture preflight, not a successful ping. Inspect host firewall policy before adding any narrowly scoped allow rules for 10.210.31.208.

## Learner workstation

Run on `bu-desktop2` with the existing EC518 environment. Pull the source commit, then copy only immutable experiment inputs. Source weights and canonical raw/target bytes are verified with the supplied manifest. Preparation rebuilds local paths without modifying those source files.

```bash
cd "$HOME/project/ec518_project"
git pull --ff-only
BASE="$PWD/outputs/camera_design/experiment_b/20261205_distributed"
mkdir -p "$BASE/workspace"
rsync -av --exclude='/inputs/canonical/' \
  --exclude='/inputs/distributed_profile.yaml' --exclude='/inputs/distributed-relocation.json' \
  'jungjae@10.210.31.213:/home/jungjae/project/ec518_project/outputs/camera_design/experiment_b/20261205_distributed/workspace/' \
  "$BASE/workspace/"
(cd "$BASE/workspace" && sha256sum -c INPUT_SHA256SUMS)
export EC518_PYTHON="$PWD/.venv/bin/python"
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh prepare \
  --workspace "$BASE/workspace" --output "$BASE/prepare" --host 10.210.31.213
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh check \
  --workspace "$BASE/workspace" --output "$BASE/cpu-check" --host 10.210.31.213
```

Use a fresh `--output` for each invocation. The following preflight tests both remote maps, streaming, synchronization and strict canonical matching with CPU model admission. It never performs PPO training. Stop if any command fails.

```bash
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh preflight \
  --workspace "$BASE/workspace" --output "$BASE/remote-preflight" --host 10.210.31.213
```

After the remote preflight passes, this command starts GPU learning on desktop2. It repeats admission and preflight before executing 18 decisions. It cannot progress to 36 or 504.

```bash
bash scripts/distributed_ppo.sh learn \
  --workspace "$BASE/workspace" --output "$BASE/smoke18" --host 10.210.31.213
```

### Bounded waits on a slow connection

The simulator workstation's current Ethernet link is 100 Mb/s. To allow delayed delivery, pass `--sensor-receive-timeout 120` to both preflight and learning. This gives all sensors for one simulation frame a shared 120-second receive budget starting after its synchronous tick returns. It changes neither the frozen dataset configuration nor the selected frames, camera resolution, annotations, or training schedule. A missing or future frame still fails the run, with no automatic decision retry.

For a fresh attempt from the original checkpoint pair, use new output directories. The following block stops if preflight fails and starts GPU learning only after it succeeds.

```bash
(
set -e
cd "$HOME/project/ec518_project"
git pull --ff-only
BASE="$PWD/outputs/camera_design/experiment_b/20261205_distributed"
export EC518_PYTHON="$PWD/.venv/bin/python"
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh preflight \
  --workspace "$BASE/workspace" --output "$BASE/remote-preflight-deadline120" \
  --host 10.210.31.213 --sensor-receive-timeout 120
bash scripts/distributed_ppo.sh learn \
  --workspace "$BASE/workspace" --output "$BASE/smoke18-deadline120" \
  --host 10.210.31.213 --sensor-receive-timeout 120
)
```

Sensor timings and failures are flushed to `sensor-waits.jsonl` beside preflight logs and under `run/` during learning. Records identify the scene, sensor, requested frame, warmup iteration and elapsed wait. The deadline is also recorded in run settings and checkpoint provenance. Omitting the option retains the existing receive behavior. Do not edit the generation configuration to change a transport timeout.

The 120-second path passed a local live check of all six cases, with 36 synchronized frames and 756 successful sensor receives. The remote retry over the 100 Mb/s link remains pending. See the local `outputs/camera_design/experiment_b/20261205_distributed/deadline120-verification.json` receipt for timings and regression results.

## Results and measurement

Each invocation saves its command/runtime identity, five-second GPU samples in `gpu.csv`, logs and `invocation-end.json` with total elapsed time. The learner's native `run/` directory contains transitions, summary, and paired checkpoints. Completed 18-decision evidence requires a successful native summary, 18 transition rows, PM updates for nonempty rigs, PPO optimization and a complete `checkpoint-00000018` directory.

`transitions.jsonl` reports each decision's seconds and TRAIN/design-validation `capture_seconds`, including transport, annotations and provider checks. Per-chunk `summary.json` timing includes rollout and PPO update wall time. PPO update timing includes native progress bookkeeping and excludes checkpoint writing. GPU synchronization occurs at measured phase boundaries. These metrics describe measured software execution, not perception accuracy or camera-design gains.

Copy the simulator logs onto desktop2 to keep the final experiment group together.

```bash
rsync -av 'jungjae@10.210.31.213:/home/jungjae/project/ec518_project/outputs/camera_design/experiment_b/20261205_distributed/servers/' \
  "$BASE/simulator-evidence/"
```
