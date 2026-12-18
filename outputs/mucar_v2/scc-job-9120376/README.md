# SCC 9120376 · joint vehicle/lane Stage 1

This run used 10,000 TRAIN scenes and 100 native validation scenes. It completed 40 epochs and 25,000 optimizer steps. The final checkpoint produced the following validation IoUs.

| Foreground IoU | Threshold 0.4 | Threshold 0.5 |
|---|---:|---:|
| Vehicle | 35.13% | 27.37% |
| Lane markings on valid cells | 62.17% | 61.58% |

![Vehicle and lane validation IoU by epoch](validation.png)

The Dec 6, 2026 final Lightning checkpoint records zero-based epoch 39 and step 25,000. Its resolved hyperparameters identify the nuScenes initializer and both split manifests by SHA-256. Training settings match the prepared recipe apart from the run name, output paths and runtime continuation metadata. The YAMLs use angle-bracket prefixes for machine-specific paths. [Executed configuration from the final checkpoint](training-config.yaml) · [Prepared SCC configuration](prepared-config.yaml)

Separate desktop checks exercised one joint optimizer update, checkpoint reload and the extracted source package. An earlier one-step attempt produced a checkpoint without a success receipt. [Development checks](development-smokes.json)

The [epoch ledger](epochs.csv) retains both thresholds, losses and counters for every epoch. The [provenance receipt](provenance.json) identifies the split manifests, checkpoint and original epoch log by SHA-256. The original weights are at `outputs/archive/scc/scc-job-9120376/run/checkpoints/last.ckpt` in the external archive. [Canonical PPO scene scores](../../ppo_diagnostics/README.md) used different inputs from this native validation curve.
