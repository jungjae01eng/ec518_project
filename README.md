# Multi-Task Camera Configuration Design for Autonomous Driving

EC518 extends [DISeR](https://github.com/tzofi/diser) to study how camera configurations affect vehicle bird’s-eye-view segmentation, lane-marking segmentation, and recognition of the governing traffic signal. A PPO Camera Designer selects camera rigs in CARLA, while a shared Perception Model built on [CVT](https://github.com/bradyz/cross_view_transformers) predicts these tasks from RGB images and camera calibration.

V1 used **Stage 1 vehicle-only CVT training**, with separate nuScenes-initialized frozen4500 and scratch 10k runs, followed on the 10k path by **Stage 2 supervised vehicle, lane, and signal training**. V2 evaluated joint vehicle/lane Stage 1 in SCC job 9120376. Its [checkpoint configuration and validation history](outputs/mucar_v2/scc-job-9120376/README.md) document the executed experiment. The [experiment index](outputs/README.md) follows the project in order and links the metrics, figures, failed attempts and SCC job records. See the [source guide](av_rig_design/README.md) and [project proposal](docs/papers/project_proposal.pdf) for the implementation and research objectives.

Commands below distinguish **Inspect**, **Launch**, and **Verify**. Saved results are labeled separately. Unless stated otherwise, work from the repository root with the environment activated. Replace `/absolute/path/...` examples with provisioned inputs.

**Vehicle-only PPO diagnostic:** the [diverse-layout workflow](av_rig_design/pipeline/README.md#vehicle-only-diverse-layout-smoke) uses six TRAIN and three separate design-validation vehicle layouts. The manually launched 36-decision bounded experiment completed two PPO rollouts and froze PM updates at the original 108-update schedule. Its final episode rigs contained two, three, and two cameras; fixed-six design-validation vehicle IoU at threshold 0.4 was 13.78%. This small development result does not establish a final camera design or change historical collection and multi-task training profiles.

**Completed vehicle-only finite-bank PPO.** SCC job `9143720` resumed from decision 36 and reached 5,004 with a verified paired checkpoint. The perception model used all 60 TRAIN vehicle layouts. At the final checkpoint, the fixed-six reference scored 41.97% vehicle IoU on six historical TRAIN layouts, 14.71% on three PPO reward layouts, and 10.43% on nine additional development layouts at threshold 0.4. The final three policy episodes ended with four, four, and five cameras. See the [SCC run record and source verification](docs/vehicle_bank_long_scc.md).

## Set up the environment

**Inputs:** Linux, Conda, and the external assets below. The pinned environment has been used for development; the clean-install recipe still needs an isolated verification.

```bash
git clone https://github.com/jungjae01eng/ec518_project.git
cd ec518_project
conda env create -f environment.yaml
conda activate ec518
python -m pip install --no-deps -r av_rig_design/requirements-baseline.lock.txt

export EC518_PYTHON="$(command -v python)"
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
export TORCH_HOME="$PWD/.cache/torch"
```

**Verify imports.** Success prints `Imports OK` to the terminal.

```bash
python -B -c "import carla, cv2, gym, torch, torchvision, pytorch_lightning, torchmetrics; print('Imports OK')"
```

| External input | Location or setting | Used by |
| --- | --- | --- |
| CARLA 0.9.15, Town03_Opt/Town05_Opt/Town04_Opt assets, NVIDIA/Vulkan support | `assets/carla/0.9.15/` or an explicit server-root argument | Live collection and camera design |
| Official nuScenes vehicle CVT weights | `assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt` | Fixed-six Stage 1 and the saved comparison |
| Cached ImageNet EfficientNet-B4 weights | `$TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth` | Model construction |
| Dataset payloads, manifests and original provenance | Explicit dataset root | Training and offline evaluation |
| Compatible Stage 1/2 checkpoint pair and canonical scene bundle | Prepared workspace | Distributed PPO |

The lockfile pins Python dependencies including PyTorch 1.11.0+cu113 and Lightning 1.6.2. Obtain the official donor using its tracked [URL and SHA-256](assets/checkpoints/cvt_nuscenes_vehicles_50k.json). Simulator assets, dataset payloads, caches, model weights and raw run directories are external to Git. The compact experiment results live under `outputs/`. See [CARLA installation](https://carla.readthedocs.io/en/0.9.15/start_quickstart/) for server assets.

## Collect and verify data

**Working directory:** repository root. **Inputs:** an installed CARLA server, required towns, free ports and disk space, and exclusive simulator/GPU availability. The managed workflow launches CARLA itself.

| Protocol | Configured acquisition targets | Details |
| --- | --- | --- |
| Reviewed variable-camera collection | 25,000 TRAIN in Town03_Opt, 1,500 VAL in Town05_Opt, 1,500 TEST in Town04_Opt | [Collection guide](av_rig_design/data_collection/README.md) |
| Historical randomized six-camera v2 | 25,000 TRAIN trajectories in Town03_Opt and a separate 1,500-record Town05_Opt VAL run | [Acquisition version and recovery](docs/diser_six_collection.md#historical-source-compatibility) |

Targets describe configuration. The completed training experiment below used a frozen 4,500-record subset. One sample contains all camera views, calibration and vehicle/lane/signal labels; six-camera records contain six model-input RGB images plus separate annotation evidence.

**Launch a new reviewed variable-camera collection.** Choose a new dataset directory.

```bash
export EC518_CARLA_ROOT="$PWD/assets/carla/0.9.15"
DATASET="$PWD/datasets/my_multitask_collection"
python -B -m av_rig_design.data_collection.workflow \
  --config av_rig_design/configs/multitask_dataset.yaml \
  --output "$DATASET" --port 2040 --new
```

**Inspect progress**, or **launch continuation** of that same dataset.

```bash
python -B -m av_rig_design.data_collection.workflow --output "$DATASET" --status
```

```bash
python -B -m av_rig_design.data_collection.workflow --output "$DATASET" --resume
```

**Verify while collection is stopped.** This writes split verification receipts. A valid partial dataset exits nonzero because its target is incomplete.

```bash
python -B -m av_rig_design.data_collection.workflow --output "$DATASET" --verify
```

**Output and success:** `$DATASET` holds split samples, manifests, verification receipts, and recovery logs. Completion requires the configured counts and successful verification. Use the physical collection root for resumption. See the [dataset catalog](datasets/README.md) for formats and release procedures.

**Historical six-camera limitation:** current source fails the production launcher's frozen source-hash gate. Revision `583f017` matches all 15 inventoried acquisition files, but its resume test remains pending. The [six-camera guide](docs/diser_six_collection.md) records the source boundary, status/verification commands and historical launch procedure.

## Train Stage 1 and Stage 2

**Working directory:** repository root. **Inputs:** a dataset matching the profile, constructor weights, the required donor, and an allocated CUDA GPU with sufficient memory.

| Dataset family | Stage 1 profile | Stage 2 profile | Batch size |
| --- | --- | --- | ---: |
| Reviewed variable-camera | `cvt_ec518_stage1` | `cvt_ec518_stage2` | 1 |
| Randomized fixed-six | `cvt_diser_six_stage1_v1` | `cvt_diser_six_stage2_v1` | 16 |

The fixed-six example requires complete native `train/` and `val/` directories with 25,000 and 1,500 records. Stage 1 uses the original nuScenes model weights. Stage 2 transfers Stage 1 weights, creates lane/signal heads, and starts fresh optimizer state.

```bash
export EC518_DATA_ROOT="/absolute/path/to/completed-six-camera-dataset"
export EC518_NUSCENES_CHECKPOINT="$PWD/assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt"
export EC518_TRAIN_OUT="$PWD/outputs/archive/runs/training/stage1"
export EC518_STAGE2_OUT="$PWD/outputs/archive/runs/training/stage2"
TRAINER="$PWD/av_rig_design/cross_view_transformers/scripts/train.py"
```

**Inspect Stage 1 configuration.** Prints resolved YAML without training.

```bash
python -B "$TRAINER" +experiment=cvt_diser_six_stage1_v1 --cfg job --resolve
```

**Launch Stage 1 GPU training.**

```bash
python -B "$TRAINER" +experiment=cvt_diser_six_stage1_v1
```

**Inspect Stage 2 configuration** after selecting the trained donor.

```bash
export EC518_STAGE1_CHECKPOINT="/absolute/path/to/stage1/checkpoints/last.ckpt"
python -B "$TRAINER" +experiment=cvt_diser_six_stage2_v1 --cfg job --resolve
```

**Launch Stage 2 GPU training.**

```bash
python -B "$TRAINER" +experiment=cvt_diser_six_stage2_v1
```

**Output and success:** fresh runs beneath `outputs/archive/runs/training/stage1/` and `stage2/` contain configuration, logs and checkpoints. The fixed-six profiles save per-epoch checkpoints and `checkpoints/last.ckpt`. Confirm finite losses and the final configured epoch/update count. See [fixed-six training](docs/diser_six_training.md) for schedules, GPU smoke tests and continuation, and the [perception guide](av_rig_design/perception/README.md) for task semantics.

**Saved successful run:** `cvt_diser_frozen4500` completed 40 TRAIN-only epochs and 11,280 updates on 4,500 records. Its setup, checkpoint locations and evaluation inputs are in the [frozen experiment guide](docs/diser_frozen4500.md).

## Run the distributed 18-decision PPO smoke

**Working directory:** repository root on the learner workstation. **Inputs:** the prepared checkpoint/canonical-scene workspace, an allocated learner GPU, and exclusively owned Town03_Opt and Town05_Opt servers at ports 2050 and 2060. Follow the [distributed guide](docs/distributed_ppo.md) for simulator startup, workspace transfer, local path preparation and CPU admission before these commands.

```bash
export EC518_PYTHON="$(command -v python)"
WS="/absolute/path/to/prepared/workspace"
HOST="simulator-hostname-or-IP"
BASE="$PWD/outputs/archive/runs/camera_design/experiment_b/my_smoke18"
```

Use a fresh output for each invocation. **Verify remote capture** on all three TRAIN and three design-validation cases.

```bash
CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh preflight \
  --workspace "$WS" --output "$BASE/preflight" --host "$HOST" \
  --sensor-receive-timeout 120
```

Success produces `preflight.json` with `status: canonical_capture_passed` and three cases per role. **Launch GPU learning only after that succeeds.**

```bash
bash scripts/distributed_ppo.sh learn \
  --workspace "$WS" --output "$BASE/smoke18" --host "$HOST" \
  --sensor-receive-timeout 120
```

**Output and success:** `$BASE/smoke18/run/summary.json` must report `completed_bounded_run` at 18 timesteps, with 18 ledger rows, PM updates for nonempty rigs, PPO optimization evidence, a complete paired `checkpoint-00000018`, and no `INCOMPLETE` markers. The guide lists the exact artifacts and timing fields.

**Saved successful preflight:** both simulator servers rendered RGB and the earlier remote six-case preflight passed. The first learner timed out during capture. The operator’s terminal reported 18 decisions, 36 perception updates and 72 capture queries on the 120-second retry. Its final learner receipt is unavailable in the local archive. [Distributed attempt records](outputs/ppo_diagnostics/05-distributed-attempts.json) A successful smoke establishes bounded execution; useful camera-design results require separate evaluation.

The preserved [SCC L40S diagnostic instructions](docs/distributed_ppo.md#scc-l40s-diagnostic) describe the alternative prepared deployment. Job 9111190 timed out at its first CARLA RPC check. The successful SCC finite-bank run used a separate protocol.

## Evaluate saved models and camera rigs

**Saved successful comparison:** the Stage 1 epoch-40 model and its nuScenes donor were evaluated on 2,500 held-out Town03_Opt production records, `train-0004500` through `train-0006999`. Training used `train-0000000` through `train-0004499`. IoU pools intersections and unions across the evaluation cohort.

| Model | Vehicle IoU at prediction threshold 0.4 | Vehicle IoU at prediction threshold 0.5 |
| --- | ---: | ---: |
| Original nuScenes CVT | 4.66% | 6.46% |
| Stage 1 epoch 40 | 43.57% | 43.92% |

**Re-score the Town03 comparison on CPU** from the project root with the retained checkpoint, cached weights and verified data. The evaluator reads the production TRAIN manifest or the retained `datasets/multitask_10k_v1/` release, checks the original 4,500-record TRAIN prefix against the checkpoint, and verifies the evaluation cohort.

```bash
python -B scripts/evaluate_diser_town03.py
```

Each run writes a fresh `outputs/archive/runs/evaluation/<timestamp>_frozen4500-town03/` with pooled counts, results and examples. The original results remain at `outputs/archive/runs/frozen4500/evaluation_unseen_town03/`. The 2,500 evaluation records shared Town03 with the training prefix. [Inputs and split](docs/diser_frozen4500.md#reproduce-the-town03-comparison)

Fixed, random and supplied rigs can be scored on matched design-validation scenes. The final equal-adaptation comparison on untouched TEST intersections remains pending. [Evaluation API](av_rig_design/evaluation/README.md)

The step-3852 fixed-camera test found that the adapted PPO model reproduced its TRAIN vehicle mask across two different NPC layouts at the same junction. The same-capture camera addition experiment compares each skipped or random second placement against its own one-view baseline. [Vehicle masks and camera-addition results](outputs/ppo_diagnostics/README.md)

Signal-only fine-tuning preserved all compared vehicle/lane weights and buffers. On the same 12 Town05 validation records, vehicle IoU at threshold 0.4 was 47.07% for the V1 Stage 1 donor, 36.43% for both pre-PPO Stage 2 checkpoints, and 0.105% after PPO adaptation. V2 scored 0.11%, 3.95% and 12.17% on a separate panel of three saved PPO layouts. [Checkpoint comparisons](outputs/ppo_diagnostics/03-checkpoint-lineage.csv)

The controlled density/rig test evaluated two and fifteen NPCs with randomized and canonical six-camera rigs. Both pre-PPO models stayed frozen across 24 matched captures and 48 evaluations. Vehicle IoU remained low in all four conditions. [Matched scene scores](outputs/ppo_diagnostics/04-factorial-scenes.csv) · [Factorial protocol](av_rig_design/evaluation/README.md#controlled-density-and-rig-diagnostic)

At epoch 30 on the 12 detector-fitting scenes, the top ten proposals covered the governing light in 2/12 scenes for dense A, 1/12 for dense B and 0/12 for the sampled baseline. The Town03 governing-light pilot used 200 scenes and measured where localization lost color accuracy. The separate additional 5,000-scene TRAIN acquisition used new seeds and sample IDs. [Signal results](outputs/mucar_v2/02-signal-localization/README.md) · [Signal fitting and evaluation](av_rig_design/perception/README.md) · [Additional collection](docs/diser_six_collection.md#additional-5000-train-scenes-on-bu-desktop2)

## Run regression checks

**Working directory:** repository root. **Inputs:** the pinned Python environment. **Verify:** the CPU fixture suite prints its result to the terminal and uses disposable test outputs.

```bash
OMP_NUM_THREADS=2 EC518_RUN_CUDA_TESTS=0 CUDA_VISIBLE_DEVICES='' \
  python -B -m unittest discover -s tests -v
```

Success is a completed report with no failures or errors; optional hardware checks may be skipped. See [test categories](tests/README.md), dated [verification records](docs/verification.md), and [output conventions](docs/output_conventions.md). Automatic run names use `America/New_York` time.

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
```
<!-- END EC518 ARCHITECTURE -->

See the [component guides](av_rig_design/README.md), [DISeR paper](docs/papers/diser.pdf), and [implementation review](docs/change_review.md) for details.
