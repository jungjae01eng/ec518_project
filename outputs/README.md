# MuCaR experiment results

Start with the [V3 results and offline analysis](mucar_v3/README.md) for the final two-task study. Earlier runs use different data, checkpoints, camera constraints and evaluation panels.

| Phase | Results | Scope |
|---|---|---|
| 1 · Initial DISeR and CARLA experiments | [Early baselines](early_baselines/README.md) | Collection checks, the paused vehicle run, first Stage 1 and Stage 2 results, normalization and learning-rate controls, and a failed distributed PPO attempt. |
| 2 · MuCaR V1 perception | [Pretrained frozen4500](mucar_v1/01-frozen4500/README.md) → [10k Stage 1 from scratch](mucar_v1/02-stage1-10k/README.md) → [Stage 2](mucar_v1/03-stage2/README.md) → [Signal fine-tuning](mucar_v1/04-signal-finetune/README.md) | Use the native-validation curves for model selection. The pretrained 4,500-scene experiment and the teammate's 10,000-scene experiment have different initializers and evaluation panels. |
| 3 · Original MuCaR V1 camera search | [Optional-placement and fixed-six PPO](mucar_v1/05-ppo/README.md) | Vehicle/lane reward, camera counts, complete and incomplete segments, and failures. Optional placement reached decision 5,004. Fixed six reached 24,732 in the transferred snapshot. |
| 4 · MuCaR V2 development | [Joint vehicle/lane Stage 1 · SCC 9120376](mucar_v2/scc-job-9120376/README.md) · [Signal localization and dense A/B](mucar_v2/02-signal-localization/README.md) | Native-validation vehicle/lane curves, governing-light localization, and same-scene detector fitting. The signal controls used their own checkpoints. |
| 5 · Why the original PPO run favored one camera | [Matched camera and perception diagnostics](ppo_diagnostics/README.md) | Second-camera counterfactuals, vehicle layout memorization, checkpoint lineage, and density/rig comparisons. |
| 6 · Corrected vehicle-only PPO | [36-decision development run](vehicle_bank/01-smoke36/README.md) → [SCC preflights](vehicle_bank/README.md) → [5,004 decisions · SCC 9143720](vehicle_bank/scc-job-9143720/README.md) | Diverse training layouts, recovered checkpoints, physical camera placements and fixed-rig IoU. This run used the V1 vehicle donor. |
| 7 · MuCaR V3 | [B+C validation, PPO trajectories and reference rigs](mucar_v3/README.md) | Three loss settings at 75,000 supervised updates and four donor/reward combinations at 1,296 PPO decisions. The 70/30 vehicle-reward trajectory continued to 5,004. |

The V1, finite-bank and V3 runs reaching 5,004 decisions followed distinct protocols. Compare trajectories only within their stated conditions. Fixed-rig development scores and online PPO rewards describe different camera conditions. No selected-rig result on untouched TEST scenes is available.

## External artifacts

| Artifact | Location relative to the repository root |
|---|---|
| Shared 10k training release and 100-scene validation split | `datasets/multitask_10k_v1/` |
| Original teammate snapshots and accessible logs, settings and weights | `outputs/archive/collaboration/` |
| Original job records for 9120376 and 9143720, including paired checkpoints | `outputs/archive/scc/scc-job-9120376/` and `outputs/archive/scc/scc-job-9143720/` |
| Pretrained 4,500-scene Stage 1 run | `outputs/archive/runs/frozen4500/` |
| Raw local runs and all 50 historical diagnostic workspaces | `outputs/archive/runs/{training,camera_design,evaluation,diagnostics}/` |
| Original and corrected SCC deployment snapshots | `outputs/archive/deployments/{vehicle_bank_long5004,vehicle_bank_long5004_replayfix1}/` |
| Original tree, per-file SHA-256 and destination map, and historical-path verification | `outputs/archive/provenance/20261212-output-migration/` |

Git includes reviewed report tables, figures, configurations and receipts. New raw outputs go under the archive. The [teammate's PPO index](mucar_v1/05-ppo/README.md) identifies the five recovery directories that were inaccessible during transfer. See the [dataset guide](../datasets/README.md) and [output conventions](../docs/output_conventions.md).
