# Multi-Task Camera Configuration Design for Autonomous Driving (MuCaR)

MuCaR studies how camera position, orientation, field of view and count affect vehicle BEV segmentation, lane-marking BEV segmentation and governing traffic-signal recognition. It extends [DISeR](https://github.com/tzofi/diser) with multi-task perception and diagnostics, using CARLA, a calibration-aware CVT Perception Model (PM), and a PPO camera designer.

The **DISeR-aligned vehicle and lane PPO** experiments use randomized TRAIN roads, NPC-only vehicle targets and masked lane-marking supervision. With the 70/30 Stage 1 donor, the vehicle-only run reached 5,004 decisions and our joint run stopped at 1,296 accepted decisions. The [matched comparison](paper_support/ppo_matched_1296/README.md) uses the first 1,296 decisions of both. A [second pair](#december-17-scc-9010-vehicle-and-joint-runs) starts from the completed 90/10 donor. Both pairs use equal online supervision. The two-task runs omit signal recognition and do not establish learned-rig performance on held-out TEST scenes. [Pipeline guide](av_rig_design/pipeline/README.md#diser-aligned-vehicle--lane-integration) · [Historical results](outputs/README.md)

## Requirements

| Component | Verified specification / qualification |
|---|---|
| Platform | Linux x86-64; POSIX shell/process support required |
| Python / installer | CPython 3.10.22 / pip 24.0 |
| Simulator | CARLA server **and Python client 0.9.15**, Town03_Opt and Town05_Opt for V3 |
| Learning libraries | PyTorch 1.11.0+cu113, torchvision 0.12.0+cu113, Lightning 1.6.2 |
| Other pinned dependencies | NumPy 1.23.5, Gym 0.23.1, Hydra 1.1.1; [complete lockfile](av_rig_design/requirements-baseline.lock.txt) |
| GPU hardware used | RTX A2000 **12 GB** for desktop CARLA; L40S **48 GB** on SCC for finite-bank and fresh-scene PPO with two off-screen CARLA servers and verified CUDA/Vulkan binding. |
| GPU runtime | NVIDIA driver/Vulkan support for CARLA; CUDA 11.3-compatible driver for the pinned Torch wheel when training on GPU |
| Host memory | No minimum RAM/VRAM established. Two-server startup has encountered host OOM; start sequentially and check available RAM/swap. |

## Environment setup

Run from the repository root after cloning. The lockfile describes the verified runtime; an isolated clean-install reproduction is still pending.

```bash
git clone --branch mucar_v3 https://github.com/jungjae01eng/ec518_project.git
cd ec518_project
conda env create -f environment.yaml
conda activate ec518
python -m pip install --no-deps -r av_rig_design/requirements-baseline.lock.txt
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export TORCH_HOME="$PWD/.cache/torch"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -B -c "import carla, torch, pytorch_lightning, gym; print(torch.__version__, pytorch_lightning.__version__)"
```

For an existing checkout, explicitly select `mucar_v3`. Install the official [CARLA 0.9.15 Linux release](https://carla.readthedocs.io/en/0.9.15/start_quickstart/) separately at `assets/carla/0.9.15/`, including required maps. The Python wheel is in the lockfile; it does not install the server. Off-screen rendering still requires a working graphics device. [Simulator setup](av_rig_design/simulation/README.md)

## Required external assets

Large data, binaries, caches and checkpoints are **not in Git**. Obtain project-specific releases from the authors; no public download is provided. Provision the following layout or change the explicit path variables below.

```text
datasets/<prepared-release>/{train,val}/   # native manifests and sample payloads
assets/carla/0.9.15/                       # server and maps
.cache/torch/hub/checkpoints/              # efficientnet-b4-6ed6700e.pth
outputs/archive/deployments/vehicle_bank_long5004/assets/stage1.ckpt
outputs/archive/runs/camera_design/vehicle_bank_long_20261207/bank/
```

The historical V3 vehicle-only workflow below uses the V1 **vehicle Stage 1** checkpoint and nine analysis-validation NPZs. The [two-task SCC continuation](#december-17-scc-joint-continuation) uses the completed 70/30 donor and four frozen Town05 DEV layouts. Both generate TRAIN scenes online. See [dataset preparation and integrity](datasets/README.md) and [V3 input contracts](av_rig_design/pipeline/README.md#mucar-v3-fresh-scene-protocol). Native Stage 1 training also needs the official nuScenes donor identified by [URL and SHA-256](assets/checkpoints/cvt_nuscenes_vehicles_50k.json) at `assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt`.

## Main workflow

Commands below are **source-checked launch recipes**, not an instruction to run every stage. Use existing verified data and weights when available. V3 uses the vehicle donor directly; Stage 2 is a separate multi-task workflow.

### 1. Prepare inputs and runtime

Use the activated environment and exports above. Select the provisioned V3 inputs and verify the donor:

```bash
PROFILE=av_rig_design/configs/mucar_v3_vehicle.yaml
DONOR="$PWD/outputs/archive/deployments/vehicle_bank_long5004/assets/stage1.ckpt"
BANK="$PWD/outputs/archive/runs/camera_design/vehicle_bank_long_20261207/bank/manifest.json"
printf '%s  %s\n' 6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676 "$DONOR" | sha256sum -c -
```

### 2. Start CARLA sequentially

Reserve the two worlds exclusively; do not reset another workload. Start TRAIN in terminal 1, then load/verify its map from the control terminal. Start DEV in terminal 2 **only after TRAIN is ready**. Keep both server terminals open.

```bash
# Terminal 1: TRAIN
./assets/carla/0.9.15/CarlaUE4.sh -RenderOffScreen -nosound -unattended -carla-rpc-port=2070
# Terminal 2: DEV, after the TRAIN check below succeeds
./assets/carla/0.9.15/CarlaUE4.sh -RenderOffScreen -nosound -unattended -carla-rpc-port=2080
```

In the activated control terminal, run this first with `2070 Town03_Opt`, then with `2080 Town05_Opt` after DEV starts. Map arguments at server startup did not select the map reliably on our installation.

```bash
python -B - 2070 Town03_Opt <<'PY'
import sys, carla
client = carla.Client('127.0.0.1', int(sys.argv[1])); client.set_timeout(120)
world = client.get_world()
assert not any(a.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for a in world.get_actors())
if world.get_map().name.split('/')[-1] != sys.argv[2]: world = client.load_world(sys.argv[2])
assert client.get_server_version() == '0.9.15'
assert not any(a.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for a in world.get_actors())
s = world.get_settings()
assert not s.synchronous_mode and not s.no_rendering_mode
print(client.get_server_version(), world.get_map().name, 'ready')
PY
ss -H -ltn | grep -E ':(2070|2080|8070)[[:space:]]' || true
```

TM port 8070 must be free before capture. RPC readiness alone does not verify usable images; run the [bounded capture check](av_rig_design/pipeline/README.md#optional-two-capture-check-and-bounded-execution) before learning. It also verifies cleanup and target/calibration evidence.

### 3. Use prepared data or collect it

Existing releases need their original manifests, protocol and checksums. The following managed collector is for the **reviewed variable-camera three-task** protocol; it owns its own separate server port. Fixed-six datasets use the separately pinned [historical collection protocol](docs/diser_six_collection.md).

```bash
export EC518_CARLA_ROOT="$PWD/assets/carla/0.9.15"
python -B -m av_rig_design.data_collection.workflow --config av_rig_design/configs/multitask_dataset.yaml --output "$PWD/datasets/my_multitask_collection" --port 2040 --new
# Verify while collection is stopped; incomplete target counts return nonzero.
python -B -m av_rig_design.data_collection.workflow --output "$PWD/datasets/my_multitask_collection" --verify
```

[Collection formats, status and resume](av_rig_design/data_collection/README.md). Do not feed this variable-camera release to the fixed-six profiles below.

### 4. Train perception, when new weights are needed

The active Stage 1 experiment is **B+C: 30,000 unique scenes, vehicle + lane, 40 epochs, physical batch 16 and 75,000 AdamW/OneCycle updates**, initialized from the verified nuScenes CVT. Camera subsets of size 1–6 are sampled from the six recorded views. This is a DISeR-aligned multi-task extension. The earlier November 15 dataset run completed 100,000 batch-one updates but reached only approximately **0.054% vehicle validation IoU**; its profile and evidence remain historical. See the [B+C implementation, qualification and SCC instructions](docs/research/diser_vs_mucar_v3_stage1.md). Existing PPO protocols are unchanged.

SCC jobs9253112/9255169 retain their failed numerical-equivalence results. The final review supported production under separately identified exact-integrity and functional-recovery admission; GPU numerical trajectory equivalence remains unqualified. See the [final evidence review and production decision](docs/research/stage1_bc_implementation_verification.md#final-evidence-review-and-production-decision--december-15). The completed 50/50 Stage 1 job **9256412** serves as the comparison control. Research settings and the legacy strict gate remain unchanged.

Two opt-in Stage 1 task-weighting profiles, [70/30](av_rig_design/configs/vehicle_lane_stage1_bc30k_70_30_v1.yaml) and [90/10](av_rig_design/configs/vehicle_lane_stage1_bc30k_90_10_v1.yaml), retain the original data, sampler, architecture and 75,000-step schedule while changing only the vehicle/lane supervised loss coefficients. The completed 70/30 job **9262641** is the selected initializer for the first two-task PPO comparison: vehicle/lane Stage 1 losses were 1.4/0.6, while both PPO arms retain common online PM losses of 1.0/1.0 and differ only in camera reward weights. Neither Stage 1 profile changes PPO reward weights.

**Final Stage 1 results, December 17.** All three runs, including 90/10 job **9262642**, completed 75,000 updates. The final checkpoint and validation hashes match their completion receipts. At threshold 0.4, mean vehicle / masked lane IoU was **24.87% / 57.62%** for 50/50, **29.11% / 57.97%** for 70/30 and **33.74% / 58.36%** for 90/10. Each mean equally weights six camera counts after pooling 1,189 B development records per count. These are single-run observations. Use the [final figures and tables](paper_support/stage1_final_75000/README.md) and [verification record](paper_support/stage1_final_75000/provenance/verified.json) for this comparison. The earlier paper archive stops at 65,625 matched updates. Rebuild from the private local snapshots with `.venv/bin/python -B paper_support/scripts/publish_stage1.py --out paper_support/rebuilt_stage1_75000` using a new destination.

Both reward arms passed bounded SCC CUDA PPO18 and fresh-process PPO36 recovery with the **70/30 donor**, using vehicle jobs **9281900/9282023** and joint jobs **9282104/9282209**. Each PPO36 receipt verifies a paired checkpoint, 58 PM updates, 29 fresh TRAIN targets and two rendered RGB probes. Vehicle job 9289872 finished the final segment at 5,004 decisions with 4,904 fresh TRAIN captures and 9,808 PM updates. The two arms use separate ports and a shared four-layout DEV bank. See the [pipeline guide](av_rig_design/pipeline/README.md) and SCC output roots `diser_vl_ppo70_30_vehicle` and `diser_vl_ppo70_30_joint` for receipts.

These native **fixed-six** recipes require 25,000 TRAIN and 1,500 VAL records with task `ec518_diser_six_v1`. Stage 1 trains vehicle CVT; Stage 2 adds vehicle/lane/signal supervision with fresh optimizer state. They are not the teammate's exact 10k budgets. For variable-camera profiles and historical run reproduction, use the [perception guide](av_rig_design/perception/README.md).

```bash
export EC518_DATA_ROOT="/absolute/path/to/prepared-fixed-six-release"
export EC518_NUSCENES_CHECKPOINT="$PWD/assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt"
export EC518_TRAIN_OUT="$PWD/outputs/archive/runs/training/stage1"
export EC518_STAGE2_OUT="$PWD/outputs/archive/runs/training/stage2"
TRAINER=av_rig_design/cross_view_transformers/scripts/train.py
python -B "$TRAINER" +experiment=cvt_diser_six_stage1_v1 --cfg job --resolve # inspect only
python -B "$TRAINER" +experiment=cvt_diser_six_stage1_v1 # GPU training
export EC518_STAGE1_CHECKPOINT="/absolute/path/to/stage1/checkpoints/last.ckpt"
python -B "$TRAINER" +experiment=cvt_diser_six_stage2_v1 --cfg job --resolve # inspect only
python -B "$TRAINER" +experiment=cvt_diser_six_stage2_v1 # GPU training
```

Each run writes resolved configuration, logs and `checkpoints/last.ckpt` beneath its output root. Keep the original Stage 1 donor for Stage 2 restoration. [Schedules and recovery](docs/diser_six_training.md)

### 5. Run the historical V3 vehicle-only camera optimization

Create fresh settings/output. Normal BN is the default; choose `--pm-bn-mode frozen_running_stats` **only for an explicitly planned experimental comparison**. The full PM schedule remains 10,008 updates even for an 18-decision run.

```bash
BASE="$PWD/outputs/archive/runs/camera_design/mucar_v3_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BASE"
cat > "$BASE/scene.json" <<'JSON'
{"map_name":"Town03_Opt","development_map":"Town05_Opt","test_map":"Town01_Opt","seed":2022,"host":"127.0.0.1","port":2070,"tm_port":8070,"timeout":120,"warmup_frames":0,"spawn_clearance":0.05,"ego_spawn_clearance":0.10,"max_spawn_attempts":8}
JSON
export CUDA_VISIBLE_DEVICES=''
python -B -m av_rig_design.pipeline.experiment "$PROFILE" --prepare-settings "$BASE/settings.json" --scene-config "$BASE/scene.json" --bank "$BANK" --checkpoint "$DONOR" --output "$BASE/run" --device cpu --stop-timesteps 18 --validation-port 2080 --pm-bn-mode normal
python -B -m av_rig_design.pipeline.experiment "$PROFILE" --run-settings "$BASE/settings.json" # offline admission
python -B -u -m av_rig_design.pipeline.experiment "$PROFILE" --run-settings "$BASE/settings.json" --execute # live PPO
```

Success requires `run/summary.json`, a verified `run/checkpoint-00000018/` pair, and no run `INCOMPLETE` marker. A completed checkpoint is saved before optional development evaluation; failed evaluation or cleanup still leaves the run incomplete. [Protocol and detailed checks](av_rig_design/pipeline/README.md#mucar-v3-fresh-scene-protocol)

### 6. Evaluate and inspect

V3 execution evaluates the frozen PM on separate fixed/random reference rigs before training, every 108 decisions and at the bounded stop. Read the saved result without launching another experiment:

```bash
tail -n 1 "$BASE/run/analysis.jsonl" | python -m json.tool
```

The vehicle control rewards pre-update TRAIN vehicle IoU. The joint arm rewards the mean of pre-update vehicle and masked lane IoU. Fixed and random DEV references track the changing PM on those reference rigs. They do not evaluate PPO-selected rigs. The two-task CLI provides separate reference and selected-rig checks. Supported saved-model evaluations with their required checkpoints/data are in the [evaluation guide](av_rig_design/evaluation/README.md). Final equal-adaptation learned-rig TEST evaluation is not complete.

### 7. Recover from a verified checkpoint

Use a fresh continuation output and the latest complete **source/configuration-compatible** paired checkpoint. A native crash does not create a checkpoint automatically. Follow the [prepare → offline restore verification → execute sequence](av_rig_design/pipeline/README.md#development-evaluation-and-recovery); historical checkpoints require their original source fingerprints.

#### December 17 SCC 90/10 vehicle and joint runs

**Four-way comparison through decision 864.** Both 90/10 controllers accepted decision 864 on December 17. The [five-page review](paper_support/ppo_four_arm_864/review.pdf) and [figures, tables and reproduction notes](paper_support/ppo_four_arm_864/README.md) compare both donors under each reward at 144 episodes per run. Under vehicle-only reward, 90/10 versus 70/30 averaged 13.28% versus 9.60% vehicle IoU over nonempty TRAIN captures and 4.74 versus 3.19 cameras at episode end. The vehicle difference was +1.93 points after reweighting by the shared count distribution. These are observations from one seed with online adaptation. DEV only evaluates fixed and random reference rigs.

The new deployment is `/projectnb/rlvn/projects/jungjae/ec518/experiments/20261217_diser_vl_ppo90_10_v1`. Its profiles have the same filenames as those in the earlier deployment. Use the profiles inside this deployment. The repository defaults remain pinned to the 70/30 donor. The 90/10 model had Stage 1 loss coefficients 1.8/0.2. The PM and the independent policy encoder both start from job **9262642**, checkpoint 75,000, SHA-256 `98252419ff85ebf42d4ed774f76479f034f6bed638fc9e3e27c7927ac0ec23e1`. Both training runs use the same 52-file Stage 1 source manifest despite its 70/30 filename.

Both profiles match the archived 70/30 vehicle run apart from the donor identity and the requested reward. Each uses seed 2022, six decisions per episode, 18 per rollout, ten epochs of three minibatches, and up to 5,004 decisions. The online PM keeps normal BatchNorm, vehicle/lane loss 1/1, a six-observation FIFO, and two updates per nonempty decision on the fixed 10,008-step schedule. TRAIN uses fresh Town03_Opt scenes. Both arms use the original four-layout Town05_Opt DEV bank. TEST is untouched.

| Arm | Reward weights, vehicle / lane | TRAIN / DEV / TM ports | First job | Recovery job | Output under SCC project |
|---|---|---|---|---|---|
| Vehicle only | 1 / 0 | 2110 / 2120 / 8110 | 9293344 | 9293374 | `outputs/diser_vl_ppo90_10_vehicle` |
| Joint | 0.5 / 0.5 | 2130 / 2140 / 8130 | 9293348 | 9293373 | `outputs/diser_vl_ppo90_10_joint` |

Both arms passed the decision-36 restore check on CUDA with 60 PPO optimizer steps and 58 PM updates. SCC reported successful exits for all four initial and recovery jobs. CARLA logged segmentation faults during teardown after checkpoint verification. The controllers then submitted **9293457** (vehicle) and **9293465** (joint) for decisions 37–432. Check the live logs for later progress.

The original deployment is unchanged. The new archive, source checksums and exact one-time commands are saved on the workstation under `outputs/archive/handoffs/20261217_ppo90_pair_v1/` in `source.tar.gz`, `SHA256SUMS`, `source/SOURCE_SHA256SUMS` and `OPERATOR.md`. The [controller](scripts/scc_joint_ppo.py) runs once per arm in `chain90` mode from the new immutable source directory. It requires the initial job receipt, then verifies each successor before submitting another. The initial pair is in `smoke18/checkpoint-00000018`, followed by `recovery36/checkpoint-00000036` and bounded segments ending at `segment4590-5004/checkpoint-00005004` if all checks pass. Each contains `policy.zip`, `training.pt`, and `checkpoint.json`. The controllers stop on failed checks. Preserve the logs and use the last accepted checkpoint for any recovery review.

Monitor the existing runs from the SCC login shell. The accepted decision is the last verified boundary. A progress line may be newer.

```bash
(
  P=/projectnb/rlvn/projects/jungjae/ec518
  B="$P/experiments/20261217_diser_vl_ppo90_10_v1"
  date
  qstat -u "$USER"
  for arm in vehicle joint; do
    OP="$B/op-$arm"
    R="$P/outputs/diser_vl_ppo90_10_$arm"
    printf '\n90/10 %s\n' "$arm"
    grep -E ' Accepted | Submitted |Completed all|Error:' "$OP/chain.log" | tail -n 3 || true
    id=$(awk '$2=="Submitted" {id=$3} END {print id}' "$OP/chain.log")
    if test -z "$id"; then id=$(cat "$OP/job-18.id"); fi
    D="$R/job-$id"
    if test -s "$D/ppo.log"; then
      grep -E '^Decision [0-9]+:|^Traceback|Error:' "$D/ppo.log" | tail -n 2 || true
    elif test -s "$D/job.log"; then
      tail -n 2 "$D/job.log" | cut -c1-160
    fi
  done
)
```

#### December 17 SCC joint continuation

**Stopped at the user's request.** The 70/30 joint controller accepted job 9292333 at 1,296 decisions. The next job, 9293188, was cancelled at 20:43 EST to avoid duplicating a teammate's run. Its partial output is excluded. At 1,296 decisions, vehicle-only / joint mean TRAIN vehicle IoU was 9.70% / 10.30% and lane IoU was 59.01% / 60.71% over nonempty captures. Terminal rigs averaged 3.19 / 3.81 cameras. With pooled camera-count frequencies the vehicle IoUs were 10.00% / 9.92%. These single-run summaries describe sampled rigs and online adaptation together. See [matched results and captions](paper_support/ppo_matched_1296/README.md).

The [joint profile](av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml) uses 1.4/0.6 vehicle/lane losses for the Stage 1 donor, 1/1 online losses, and 0.5/0.5 reward. The [launcher](scripts/scc_mucar_v3.sh) requires one L40S, checks the assigned CUDA and Vulkan UUID, and starts owned CARLA 0.9.15 servers for Town03 TRAIN (2090) and Town05 DEV (2100), with TM port 8090. Preflight temporarily controls ticks, requires rendered RGB and destroys its camera before returning each world to asynchronous mode. The original training deployment stays under `experiments/20261217_diser_vl_ppo70_30/source`. The separate operator directory contains the launcher, qualification settings and checksums.

The original `chain` mode of the [serial driver](scripts/scc_joint_ppo.py) is specific to this archived joint run. It checks the decision-36 manifest, both CUDA restores, fresh TRAIN transitions, fixed/random DEV records, checkpoint hashes and SGE accounting. It releases one segment at a time, with at most 432 decisions per job, eight CPU slots and a two-hour limit. A failed job stops the chain for review. Each segment saves a new pair every 18 decisions. The accepted boundary comes from the last verified segment, even if a later failed job wrote checkpoint files.

Job **9291808** resumed joint decision 36 from job 9282209 and passed through decision 54 on an L40S. It added 14 fresh TRAIN scenes, 28 PM updates and 30 PPO optimizer steps. Both RGB probes passed sensor cleanup. Both servers logged segmentation faults at shutdown after the new checkpoint had reloaded successfully. SGE reported exit status 0. The driver accepted `qualify36-54/checkpoint-00000054` and submitted job **9291941** for decisions 55–432.

Inspect progress from the SCC login shell without resubmitting anything.

```bash
PROJECT=/projectnb/rlvn/projects/jungjae/ec518
OP="$PROJECT/experiments/20261217_diser_vl_ppo70_30/joint-cont-20261217-v1"
JOINT="$PROJECT/outputs/diser_vl_ppo70_30_joint"
qstat -u "$USER"
tail -n 6 "$OP/chain.log"
tail -n 1 "$OP/accepted.jsonl" | python3 -c 'import json,sys; r=json.load(sys.stdin); print("Accepted",r["stop"],r["checkpoint"],r["accounting"])'
read -r ID OUT < <(awk '$2=="Submitted" {id=$3; out=$NF} END {print id,out}' "$OP/chain.log")
if test -f "$JOINT/job-$ID/job.log"; then tail -n 5 "$JOINT/job-$ID/job.log"; fi
if test -f "$OUT/progress.jsonl"; then
  tail -n 1 "$OUT/progress.jsonl" | python3 -c 'import json,sys; d=json.load(sys.stdin); print({k:d[k] for k in ("decision","cameras","pm_updates","reward")})'
fi
```

A verified finish requires the driver to accept stop 5004 after the final CUDA reload and successful accounting. The final pair belongs under `segment4590-5004/checkpoint-00005004/` in the joint output directory. A queued job, a partial progress record or a saved pair alone cannot establish completion.

## Repository structure and further documentation

```text
av_rig_design/  # camera_design/, perception/, pipeline/, simulation/, data_collection/, evaluation/, configs/
scripts/       # diagnostics and deployment entry points
tests/        # CPU fixtures and opt-in GPU checks
datasets/     # formats and external local dataset releases
assets/       # external models and CARLA installation
outputs/      # compact research results; archive/ is local and ignored
docs/         # reproduction guides, proposal and historical protocols
```

| Guide | Purpose |
|---|---|
| [Source map](av_rig_design/README.md) | Component responsibilities and compatibility exports |
| [Dataset inventory](datasets/README.md) | Releases, labels, preparation and provenance |
| [V3 pipeline](av_rig_design/pipeline/README.md) | Capture, PPO, BN modes, recovery and separate SCC handoff |
| [Experiment index](outputs/README.md) | Chronological results, failures and attribution |
| [Tests](tests/README.md) | CPU commands and known historical protocol-hash errors |

<details>
<summary>Historical shared multi-task architecture (V3 reward flow differs)</summary>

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
```
<!-- END EC518 ARCHITECTURE -->

V3 uses fresh TRAIN pre-update reward and FIFO fitting; the panel-based diagram above describes the shared historical path.
</details>
