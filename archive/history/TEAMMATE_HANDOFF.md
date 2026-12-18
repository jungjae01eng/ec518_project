# MuCaR V3 joint-reward PPO5004 handoff

Historical deployment record for the separate 70/30 joint run. The original joint trajectory stopped at 1,296 accepted decisions. Any teammate continuation has a separate lineage. The deployment paths below are relative to the original release, which must be obtained separately. Use the [pipeline guide](../../av_rig_design/pipeline/README.md) for new runs.

## Pinned experiment inputs

The verified deployment lives under:

```bash
PROJECT="${EC518_PROJECT_ROOT:?Set the original deployment root}"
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
