# MuCaR experiment results

The table follows the project's experimental sequence. Several investigations ran concurrently. Each entry identifies the checkpoints, camera condition and evaluation panel used for its measurements.

| Phase | Results | What to use in the report |
|---|---|---|
| 1 · Initial DISeR and CARLA experiments | [Early baselines](early_baselines/README.md) | Collection checks, the paused vehicle run, first Stage 1 and Stage 2 results, normalization and learning-rate controls, and a failed distributed PPO attempt. |
| 2 · MuCaR V1 perception | [Pretrained frozen4500](mucar_v1/01-frozen4500/README.md) → [10k Stage 1 from scratch](mucar_v1/02-stage1-10k/README.md) → [Stage 2](mucar_v1/03-stage2/README.md) → [Signal fine-tuning](mucar_v1/04-signal-finetune/README.md) | Use the native-validation curves for model selection. The pretrained 4,500-scene experiment and the teammate's 10,000-scene experiment have different initializers and evaluation panels. |
| 3 · Original MuCaR V1 camera search | [Optional-placement and fixed-six PPO](mucar_v1/05-ppo/README.md) | Vehicle/lane reward, camera counts, complete and incomplete segments, and failures. Optional placement reached decision 5,004. Fixed six reached 24,732 in the transferred snapshot. |
| 4 · MuCaR V2 development | [Joint vehicle/lane Stage 1 · SCC 9120376](mucar_v2/scc-job-9120376/README.md) · [Signal localization and dense A/B](mucar_v2/02-signal-localization/README.md) | Native-validation vehicle/lane curves, governing-light localization, and same-scene detector fitting. The signal controls used their own checkpoints. |
| 5 · Why the original PPO run favored one camera | [Matched camera and perception diagnostics](ppo_diagnostics/README.md) | Second-camera counterfactuals, vehicle layout memorization, checkpoint lineage, and density/rig comparisons. |
| 6 · Corrected vehicle-only PPO | [36-decision development run](vehicle_bank/01-smoke36/README.md) → [SCC preflights](vehicle_bank/README.md) → [5,004 decisions · SCC 9143720](vehicle_bank/scc-job-9143720/README.md) | Diverse training layouts, recovered checkpoints, physical camera placements and fixed-rig IoU. This run used the V1 vehicle donor. |

V3 fresh-scene work follows these finite-bank results. Its [protocol, completed CPU PPO18/PPO36 validation and offline BN comparison](../av_rig_design/pipeline/README.md#mucar-v3-fresh-scene-protocol) are documented separately; raw evidence remains in the ignored archive. There is no completed long V3 run or selected-rig TEST result.

The two 5,004-decision runs answer different questions. Cite the [V1 PPO](mucar_v1/05-ppo/README.md) results for the one-camera behavior and the [vehicle-bank PPO](vehicle_bank/scc-job-9143720/README.md) results for the corrected vehicle-only protocol. The fixed-rig development scores and PPO rewards have different camera conditions. No untouched TEST score is claimed here.

## Finding the underlying artifacts on bu-desktop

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

Two local compatibility paths support historical checks. `outputs/imports/scc-job-9120376/` resolves to the archived V2 job for the density/rig plan. Under `outputs/diagnostics/`, the original second-camera handoff exposes its three archived input directories, the Tesu donor lookup resolves to its archived checkpoints, and the V2 worktree's original deployment-kit path resolves to the archived kit. Published results are in the five research folders above.
