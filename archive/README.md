# Historical workflows

These records preserve earlier protocols. Use the [current workflow](../README.md#running-the-pipeline) for the final two-task study.

| Location | Scope |
|---|---|
| [frozen4500](frozen4500/) | Historical vehicle transfer on 4,500 TRAIN records. The collector, two evaluators, scheduler launcher and epoch reader stay together. Run them from the repository root using the [original data requirements](../docs/diser_frozen4500.md). |
| [history/document.md](history/document.md) | December 13 analysis of the vehicle-only V3 design, assumptions, diagnostics and references. Read status statements as of that date. |
| [history/TEAMMATE_HANDOFF.md](history/TEAMMATE_HANDOFF.md) | Original 70/30 joint continuation inputs. The main comparison stops at decision 1,296. |
| [vehicle_bank/SOURCE_SHA256SUMS](vehicle_bank/SOURCE_SHA256SUMS) | Unmodified 277-entry deployment manifest for the [finite-bank experiment](../docs/vehicle_bank_long_scc.md). It applies to revision `357b944` only. |

The historical source for job 9143720, including its generated package metadata, is recoverable from that revision. The final checkout deliberately omits the build metadata. New scheduler deployments require their own manifests inside the deployment directory. Never substitute the historical list for a fresh inventory.

Reproduction utilities still imported by tests or used by other experiments stay at their canonical paths. Original datasets, checkpoint bundles, deployment copies and full logs are external to Git.
