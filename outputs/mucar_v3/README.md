# MuCaR V3 results

From the repository root, run `python -B scripts/summarize_results.py`. It reads the reviewed CSVs using the Python standard library. It checks the six Stage 1 camera counts, episode order, rig growth, perception updates and every online reward. No server, private dataset or checkpoint is required.

## Stage 1

[Validation counts](stage1_validation.csv) come from the final 75,000-update receipts for jobs 9256412, 9262641 and 9262642. The checkpoint and validation SHA-256 columns identify the original files. All use the same 1,189 Town05 records at threshold 0.4. Per camera count, pool true positives, false positives and false negatives across records before computing foreground IoU. The mean weights the six counts equally.

| Vehicle / lane loss share | Vehicle IoU | Masked lane IoU |
|---|---:|---:|
| 50/50 | 24.87% | 57.62% |
| 70/30 | 29.11% | 57.97% |
| 90/10 | 33.74% | 58.36% |

The 90/10 model had the highest development mean for each task in these single runs. See the [training commands](../../README.md#2-train-and-evaluate-stage-1) and [source identities](../../av_rig_design/perception/README.md#original-stage-1-sources).

## PPO

The [decision counts](ppo_decisions.csv) cover 1,296 consecutive decisions per condition, 216 episodes and 72 rollouts. The [analysis script](../../scripts/summarize_results.py) computes the TRAIN means in the order 70/30 vehicle, 70/30 joint, 90/10 vehicle and 90/10 joint. The 70/30 vehicle run continued through decision 5,004. Its first 1,296 decisions are used here. The original 70/30 joint run and both 90/10 runs stopped at the common budget. No teammate continuation enters the comparison.

- `run` encodes the Stage 1 vehicle loss share and the PPO reward. Both tasks retain equal supervised weight online. `pm_updates` counts optimizer steps on this decision.
- Empty rigs have blank counts, zero reward and no PM updates. For a nonempty rig, the vehicle score covers the full grid. Lane counts cover known cells only. A zero union yields zero. A capture without lane support contributes zero to the reward’s lane component and is excluded from the supported lane mean.
- [Development endpoints](dev_references.csv) give pooled scores on four Town05 layouts at decision 1,296. Random scores average three fixed random rigs. Reference probes track different adapted PMs. They do not evaluate the policy’s sampled rigs.
- [Checkpoint hashes](endpoint_hashes.csv) identify the manifest, policy and training payloads at the same boundary. The [recovery guide](../../av_rig_design/pipeline/README.md#development-evaluation-and-recovery) explains source compatibility.

The analysis also gives each run the pooled camera-count distribution across all nonempty captures. In that order, the resulting vehicle IoUs are 10.23%, 10.21%, 12.40% and 11.25%. This adjustment changes the weight of each camera count. It cannot control the scene, model state or placement within each count.

Each condition used seed 2022. Counts, traffic, support and optimizer exposure can differ across trajectories. No selected-rig TEST or equal-adaptation result is available. CARLA reported shutdown faults after checkpoint verification.

## Provenance

These exports select columns from the final 75,000-update Stage 1 and four-arm 1,296-decision research releases. They omit machine paths, object payloads and raw image data. Original release file digests are provided for independent reconciliation.

| Release input | SHA-256 |
|---|---|
| Stage 1 `data/perception/validation.csv` | `e6ebfa02237dd712abdccd4ecdb7fe2222ce2c7b23005a5853ca926b5006f343` |
| PPO `data/ppo/decisions.csv` | `bb62887aeadd67fc0f3dc6a303d76bb31ef90241064cb614d428b7176ea5b511` |
| PPO `tables/ppo/dev_endpoint.csv` | `110982aa165b192d1020ce4b39644f443f9f5bc80d628b0b2af51217da945704` |
| PPO `data/ppo/endpoint_rehash.json` | `130af4f62ae86c4b3ed8b348cee30426f2465023340eb4e2921cbe7dbf4701c5` |
