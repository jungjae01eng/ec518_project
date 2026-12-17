# Multi-Task Camera Configuration Design for Autonomous Driving (MuCaR)

MuCaR studies how camera position, orientation, field of view and count affect vehicle BEV segmentation, lane-marking BEV segmentation and governing traffic-signal recognition. It extends [DISeR](https://github.com/tzofi/diser) with multi-task perception and diagnostics, using CARLA, a calibration-aware CVT Perception Model (PM), and a PPO camera designer.

Stage 1/2 perception and historical camera-search experiments are implemented. The current **V3 vehicle-only fresh-scene** path has completed CPU PPO18 and PPO36 recovery with normal BatchNorm. Frozen BN is an offline-validated experiment. Finalized V3 CUDA execution, long V3 training, multi-task V3 PPO and learned-rig TEST evaluation remain unverified. V3 is an EC518 adaptation, not an exact DISeR reproduction. [Results and provenance](outputs/README.md)

The **DISeR-aligned vehicle+lane PPO** protocol is integrated in this checkout. It uses randomized TRAIN roads, NPC-only vehicle labels and native B+C masked lane supervision, with vehicle-only and joint reward controls. The selected Stage 1 donor is the completed 70/30 run (`vehicle_lane_stage1_bc30k_70_30_v1`, SCC job 9262641, update 75,000; `training.pt` SHA-256 `52457e5b151d69346315d5a306fd29463766dc0ac199b65845681cd22061e8ed`). Local strict loading, two fresh 15-NPC captures, a four-layout Town05 development bank, and PPO18→PPO36 recovery in both arms passed on CPU with live CARLA. The vehicle-only SCC PPO18 smoke (job 9281900) passed CUDA/Vulkan selection, two rendered-RGB probes, 18 decisions and paired checkpoint verification; SCC PPO36 recovery, the joint arm, and long runs remain pending. The 15-NPC development vehicle IoU is low and declined during the local first 36 decisions; this is an exploratory comparison, not a final TEST result. See the [pipeline guide](av_rig_design/pipeline/README.md#diser-aligned-vehicle--lane-integration). The ignored local SCC handoff is under `outputs/archive/handoffs/diser-vl-scc-20261217/`. The vehicle-only commands below describe the historical V3 workflow.

## Requirements

| Component | Verified specification / qualification |
|---|---|
| Platform | Linux x86-64; POSIX shell/process support required |
| Python / installer | CPython 3.10.22 / pip 24.0 |
| Simulator | CARLA server **and Python client 0.9.15**, Town03_Opt and Town05_Opt for V3 |
| Learning libraries | PyTorch 1.11.0+cu113, torchvision 0.12.0+cu113, Lightning 1.6.2 |
| Other pinned dependencies | NumPy 1.23.5, Gym 0.23.1, Hydra 1.1.1; [complete lockfile](av_rig_design/requirements-baseline.lock.txt) |
| GPU hardware used | RTX A2000 **12 GB** for desktop CARLA; L40S **48 GB** for completed historical finite-bank PPO. Two-task local PPO qualification used CPU with live CARLA; two-task SCC CUDA is not qualified. |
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

The V3 donor is the selected V1 **vehicle Stage 1** checkpoint, not a Stage 2 checkpoint. V3 development uses the pinned bank manifest/completion receipt and nine analysis-validation NPZs; its TRAIN scenes are generated online. See [dataset preparation and integrity](datasets/README.md) and [V3 input contracts](av_rig_design/pipeline/README.md#mucar-v3-fresh-scene-protocol). Native Stage 1 training also needs the official nuScenes donor identified by [URL and SHA-256](assets/checkpoints/cvt_nuscenes_vehicles_50k.json); provision it at `assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt`.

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

SCC jobs9253112/9255169 retain their failed numerical-equivalence results. The final review supported production under separately identified exact-integrity and functional-recovery admission; GPU numerical trajectory equivalence remains unqualified. See the [final evidence review and production decision](docs/research/stage1_bc_implementation_verification.md#final-evidence-review-and-production-decision--december-15). The user reports that the original 50/50 Stage 1 job **9256412** completed; its result remains a comparison control. Research settings and the legacy strict gate remain unchanged.

Two opt-in Stage 1 task-weighting profiles, [70/30](av_rig_design/configs/vehicle_lane_stage1_bc30k_70_30_v1.yaml) and [90/10](av_rig_design/configs/vehicle_lane_stage1_bc30k_90_10_v1.yaml), retain the original data, sampler, architecture and 75,000-step schedule while changing only the vehicle/lane supervised loss coefficients. The completed 70/30 job **9262641** is the selected initializer for the first two-task PPO comparison: vehicle/lane Stage 1 losses were 1.4/0.6, while both PPO arms retain common online PM losses of 1.0/1.0 and differ only in camera reward weights. The latest authenticated SCC check on December 17 showed 90/10 job **9262642** still running; its result has not been used for donor selection. Neither Stage 1 profile changes PPO reward weights.

Both DISeR-aligned PPO reward arms passed bounded SCC CUDA PPO18 and fresh-process PPO36 recovery with this donor: vehicle jobs **9281900/9282023** and joint jobs **9282104/9282209**. Each PPO36 receipt verifies a paired checkpoint, 58 PM updates, 29 fresh TRAIN targets and two rendered RGB probes. The 5,004-decision runs and untouched TEST comparison remain pending. See the [pipeline guide](av_rig_design/pipeline/README.md) and SCC output roots `diser_vl_ppo70_30_vehicle` and `diser_vl_ppo70_30_joint` for receipts.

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

### 5. Run V3 vehicle-only camera optimization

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

PPO reward is **pre-update TRAIN** vehicle IoU; reference scores are **development** metrics, not selected-rig TEST performance. There is no standalone V3 evaluation-only CLI. Supported saved-model evaluations with their required checkpoints/data are in the [evaluation guide](av_rig_design/evaluation/README.md). Final equal-adaptation learned-rig TEST evaluation is not complete.

### 7. Recover from a verified checkpoint

Use a fresh continuation output and the latest complete **source/configuration-compatible** paired checkpoint. A native crash does not create a checkpoint automatically. Follow the [prepare → offline restore verification → execute sequence](av_rig_design/pipeline/README.md#development-evaluation-and-recovery); historical checkpoints require their original source fingerprints.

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
