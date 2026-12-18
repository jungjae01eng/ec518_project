# MuCaR V3 joint-reward PPO5004 handoff

**Purpose.** Run an independent continuation of the *joint* vehicle + lane camera-reward arm through 5,004 cumulative decisions. This is an exploratory two-task experiment, not the three-task final comparison. The original vehicle-only PPO5004 job **9282287** was running on SCC at the December 17 check; the original joint job **9282288** was queued. Leave both jobs alone. The teammate's run needs its own output directory and CARLA processes.

## Pinned experiment inputs

The verified deployment lives under:

```bash
PROJECT=/projectnb/rlvn/projects/jungjae/ec518
BASE="$PROJECT/experiments/20261217_diser_vl_ppo70_30"
JOINT="$PROJECT/outputs/diser_vl_ppo70_30_joint"
```

| Input | Exact path / identity |
| --- | --- |
| Frozen source archive | `$BASE/source.tar.gz`, SHA-256 `120aba7ae4fdd7878ccceca24651eebef1ea04be687954c9b76a98e8ef11fd34`; unpacked source is `$BASE/source` with `SOURCE_SHA256SUMS` |
| Joint reward profile | `$BASE/source/av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml` |
| Joint scene/ports | `$BASE/source/av_rig_design/configs/mucar_v3_diser_vehicle_lane_scene_joint_scc.yaml`; TRAIN `Town03_Opt:2090`, DEV `Town05_Opt:2100`, Traffic Manager `8090` |
| Completed Stage 1 donor | `$BASE/donor/checkpoint-00075000/training.pt`, SHA-256 `52457e5b151d69346315d5a306fd29463766dc0ac199b65845681cd22061e8ed`; protocol `vehicle_lane_stage1_bc30k_70_30_v1`, SCC job 9262641, update 75,000 |
| Frozen development bank | `$BASE/development-bank/manifest.json`, SHA-256 `1dbb736137b5dcb2d9a0fc29be519a9c1014a8c4259bfe4e3a661bedff6c0a95`, four Town05 layouts and `complete.json` |
| Verified joint PPO36 pair | `$JOINT/recovery36/checkpoint-00000036/{checkpoint.json,policy.zip,training.pt}`; job 9282209 passed compute-node restore, two rendered-RGB probes and paired hash verification |
| Original prepared PPO5004 settings | `$BASE/scc-ppo5004-joint.json`; stop 5,004, resume from the joint PPO36 pair, PM scheduler horizon 10,008 |

The profile fixes PPO to 18 decisions per rollout, batch 6, 10 epochs, learning rate 0.0003 and seed 2022. Online PM fitting uses vehicle/lane loss coefficients 1.0/1.0, FIFO capacity 6 and two updates per nonempty decision. **Camera reward** is vehicle/lane 0.5/0.5. Keep these separate from the donor's Stage 1 supervised coefficients 1.4/0.6.

The 30,000-record B+C Stage 1 TRAIN dataset created this completed donor: 25,000 Town03 records plus a distinct 5,000-record extension. Its 1,189-record Town05 validation snapshot was for Stage 1 selection. **PPO does not read those 30,000 payloads**: it collects fresh 15-NPC Town03 scenes online, and scores a frozen, four-layout Town05 DEV bank. Do not transfer the 30k dataset for this run. The Town04 TEST partition is untouched.

## SCC requirements and independent launch

Verified SCC environment: CARLA **0.9.15** with rendered off-screen RGB, the existing `ppo-vehicle-lane` Python 3.10 environment (Torch 1.11.0+cu113, Lightning 1.6.2, NumPy 1.23.5), one **L40S 48 GiB** GPU, 8 CPU slots, 8 GiB per slot, and the pinned EfficientNet-B4 cache. Existing paths are:

```bash
CARLA_ROOT="$PROJECT/experiments/20261205_ppo_vehicle_lane_504/assets/carla"
PY="$PROJECT/envs/ppo-vehicle-lane/bin/python"
TORCH_HOME="$PROJECT/experiments/20261207_vehicle_bank_long5004/.cache/torch"
```

On the teammate's authenticated SCC account, first set `TEAM_ROOT` to a **new writable project-space directory** and `SCC_PROJECT` to their authorized scheduler project. The following read-only access check must pass. The original paths are kept because the PPO36 checkpoint pins source, scene and development-bank provenance; copying and rewriting those paths is not a verified resume.

```bash
set -euo pipefail
PROJECT=/projectnb/rlvn/projects/jungjae/ec518
BASE="$PROJECT/experiments/20261217_diser_vl_ppo70_30"
JOINT="$PROJECT/outputs/diser_vl_ppo70_30_joint"
TEAM_ROOT=/projectnb/REPLACE_WITH_TEAMMATE_PROJECT/mucar_v3_joint_5004
SCC_PROJECT=REPLACE_WITH_AUTHORIZED_PROJECT
for p in "$BASE/source/SOURCE_SHA256SUMS" "$BASE/source.tar.gz" \
  "$BASE/development-bank/manifest.json" \
  "$BASE/donor/checkpoint-00075000/training.pt" \
  "$BASE/scc-ppo36-joint.json" "$BASE/scc-ppo5004-joint.json" \
  "$JOINT/recovery36/checkpoint-00000036/checkpoint.json" \
  "$JOINT/recovery36/checkpoint-00000036/policy.zip" \
  "$JOINT/recovery36/checkpoint-00000036/training.pt"; do test -r "$p"; done
test -x "$PROJECT/envs/ppo-vehicle-lane/bin/python"
test -x "$PROJECT/experiments/20261205_ppo_vehicle_lane_504/assets/carla/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
cd "$BASE"
sha256sum --quiet -c TRANSFER_SHA256SUMS
(cd source && sha256sum --quiet -c SOURCE_SHA256SUMS)
```

No input transfer is needed when these shared SCC paths are readable. For a separate account or workstation, an account with read access can copy the small input bundle for inspection or requalification (set `DEST` to its writable destination):

```bash
DEST=/absolute/path/to/teammate/handoff-inputs
mkdir -p "$DEST"
rsync -a "$BASE/source.tar.gz" "$BASE/development-bank" "$BASE/donor" \
  "$BASE/scc-ppo36-joint.json" "$BASE/scc-ppo5004-joint.json" "$DEST/"
rsync -a "$JOINT/recovery36/checkpoint-00000036" "$DEST/"
```

The 30k dataset is unnecessary. **A relocated path or different GPU/CARLA environment requires fresh admission and PPO18→PPO36 qualification before a 5,004-decision launch; the original PPO36 pair must not be forced through a failed provenance or CUDA RNG check.** The shared-path SCC commands below are the verified continuation route.

Generate a new settings file using the existing CLI, preserving the pinned inputs and resume pair while changing only the output path. Run this from the source directory because profile paths are relative to it:

```bash
mkdir -p "$TEAM_ROOT"
cd "$BASE/source"
export PYTHONPATH="$BASE/source:$BASE/source/av_rig_design/cross_view_transformers"
export TORCH_HOME="$PROJECT/experiments/20261207_vehicle_bank_long5004/.cache/torch"
PY="$PROJECT/envs/ppo-vehicle-lane/bin/python"
PROFILE=av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml
test ! -e "$TEAM_ROOT/full5004"
test ! -e "$TEAM_ROOT/scc-ppo5004-joint.json"
"$PY" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --prepare-long-resume "$TEAM_ROOT/scc-ppo5004-joint.json" \
  --original-settings "$BASE/scc-ppo36-joint.json" \
  --resume-checkpoint "$JOINT/recovery36/checkpoint-00000036" \
  --output "$TEAM_ROOT/full5004" --stop-timesteps 5004 \
  > "$TEAM_ROOT/prepare.log"
```

The launcher performs strict restore **on the allocated GPU before CARLA**. Do not run `--verify-restore` on a GPU-less login node: its CUDA RNG-device check will fail. The pinned scene uses ports 2090/2100/8090. Choose a separate L40S compute host from the original joint job for independent CARLA instances; if placement cannot guarantee that, wait or coordinate placement. Changing ports changes the scene fingerprint and invalidates this PPO36 resume. The launcher rejects busy ports before creating a world.

```bash
# Set HOST_QUEUE to a verified, separately allocated L40S queue instance,
# for example l40s@scc-XYZ.scc.bu.edu after checking qgpus -v and qstat.
HOST_QUEUE=REPLACE_WITH_VERIFIED_L40S_QUEUE_INSTANCE
export EC518_DEPLOY="$BASE/source"
export EC518_PYTHON="$PY"
export EC518_CARLA_ROOT="$PROJECT/experiments/20261205_ppo_vehicle_lane_504/assets/carla"
export EC518_SETTINGS="$TEAM_ROOT/scc-ppo5004-joint.json"
export EC518_OUTPUT_ROOT="$TEAM_ROOT"
export EC518_TORCH_HOME="$TORCH_HOME"
export EC518_VULKAN_SELECTOR="$BASE/source/external/select_carla_vulkan_gpu.py"
export EC518_PROFILE="$PROFILE"
VARS=EC518_DEPLOY,EC518_PYTHON,EC518_CARLA_ROOT,EC518_SETTINGS,EC518_OUTPUT_ROOT,EC518_TORCH_HOME,EC518_VULKAN_SELECTOR,EC518_PROFILE
JOB=$(qsub -terse -P "$SCC_PROJECT" -q "$HOST_QUEUE" -pe omp 8 \
  -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=48:00:00,mem_per_core=8G \
  -o "$TEAM_ROOT" -v "$VARS" "$BASE/source/scripts/scc_mucar_v3.sh")
printf 'Teammate joint PPO5004 job: %s\n' "$JOB"
```

Monitor with `qstat -j "$JOB"`, then `qacct -j "$JOB"` after it exits. Read `$TEAM_ROOT/job-$JOB/{admission.log,restore.log,job.log,ppo.log,passed.json}` and `$TEAM_ROOT/full5004/{summary.json,progress.jsonl,analysis.jsonl,transitions.jsonl,rollouts.jsonl}`. Paired checkpoints appear at `$TEAM_ROOT/full5004/checkpoint-00000054` and every subsequent completed 18-decision boundary through `checkpoint-00005004`; each contains `checkpoint.json`, `policy.zip` and `training.pt`. A complete run has `summary.json` status `completed_bounded_run`, a verified final pair, launcher `passed.json`, scheduler exit 0, and no run `INCOMPLETE` marker. Development scores are selection diagnostics, not TEST results.

If the job stops early, preserve its logs and `INCOMPLETE` marker. Resume only from its latest **complete hash-verified paired checkpoint** into a **new** output directory. For a checkpoint at decision `N < 5004`, use the same CLI with `--original-settings "$TEAM_ROOT/scc-ppo5004-joint.json"`, `--resume-checkpoint "$TEAM_ROOT/full5004/checkpoint-$(printf '%08d' "$N")"`, a new settings filename, `--output "$TEAM_ROOT/recovery-$N"`, and `--stop-timesteps 5004`; then submit the same launcher with that new settings path. The launcher again verifies CUDA restore before CARLA. Do not retry a failed run automatically or edit its checkpoint provenance.

**Qualification boundary.** The original SCC deployment, donor, DEV bank, joint PPO18 and PPO36 recovery are verified on Jungjae's SCC allocation. The teammate's account permissions, scheduler project/queue, host isolation, GPU/CARLA rendering, exact restore and 5,004-decision completion remain to be checked on the teammate's allocation or workstation.
