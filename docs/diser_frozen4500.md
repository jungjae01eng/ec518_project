# Frozen 4,500-record Stage 1 run

This completed experiment used **TRAIN-only** supervision on 4,500 frozen records. Its saved epoch receipt reaches epoch 40 and update 11,280. Validation was performed separately after training; the run has no best-validation checkpoint.

- Dataset: `datasets/20261121_multitask_pretrain_25k_v2_frozen1_4500`, 4,500 independently copied and native-verified records.
- Configuration: `av_rig_design/cross_view_transformers/config/experiment/cvt_diser_frozen4500.yaml`.
- The launcher `archive/frozen4500/scc_diser_frozen4500.sh` requested one A100 80 GB, eight slots and 48 hours. The available run artifacts establish completed training. Scheduler accounting and the allocated GPU identity remain unverified.
- Training: full nuScenes CVT initialization, fresh AdamW, standard BatchNorm, batch 16, 40 epochs, one 11,280-update OneCycle schedule. These subset/initializer choices are not a claim of matching the authors' historical run exactly.
- Outputs: full per-epoch TRAIN loss, LR and timing in `epoch_metrics.csv/json`; full native epoch checkpoints and `checkpoints/last.ckpt`. No validation or best-checkpoint fields.
- Resume: set `EC518_RESUME` to the prior attempt's `checkpoints/last.ckpt`, keep the same dataset and schedule, and resubmit. Interrupted unsaved work after that checkpoint is replayed.

## Verify and launch on SCC

Work from the repository root on the allocated SCC environment. The frozen dataset, original nuScenes donor and EfficientNet cache are external inputs. Set these variables to actual SCC paths before submission.

```bash
export EC518_REPO="$PWD"
export EC518_PYTHON="$(command -v python)"
export EC518_DATA_ROOT="/absolute/path/to/20261121_multitask_pretrain_25k_v2_frozen1_4500"
export EC518_NUSCENES_CHECKPOINT="$PWD/assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt"
export EC518_TRAIN_OUT="$PWD/outputs/archive/runs/training/stage1"
export TORCH_HOME="$PWD/.cache/torch"

python -B scripts/prepare_diser_frozen.py --verify \
  --output "$EC518_DATA_ROOT" --split train --count 4500
```

Verification must report exactly 4,500 hash-verified TRAIN records. New snapshot creation is subject to the [historical acquisition-source check](diser_six_collection.md#historical-source-compatibility).

The following command submits GPU training. It requires SCC access to a project specified by `SCC_PROJECT`, the retained input files, and the pinned Torch 1.11.0+cu113/Lightning 1.6.2 environment. The job independently checks its GPU and dataset before starting.

```bash
qsub -P "${SCC_PROJECT:?Set the scheduler project}" \
  -v EC518_REPO,EC518_PYTHON,EC518_DATA_ROOT,EC518_NUSCENES_CHECKPOINT,EC518_TRAIN_OUT,TORCH_HOME \
  archive/frozen4500/scc_diser_frozen4500.sh
```

Outputs go to a fresh run under `$EC518_TRAIN_OUT`. Check progress from the repository root with:

```bash
python -B archive/frozen4500/status_diser_frozen4500.py "$EC518_TRAIN_OUT"
```

Success requires the final epoch/update counts and a complete `checkpoints/last.ckpt`. To continue an interrupted allocation, export `EC518_RESUME` with the previous checkpoint path and add `EC518_RESUME` to the submission's `-v` list. The training schedule continues from that saved state.

## Reproduce the Town03 comparison

The saved comparison evaluated `train-0004500` through `train-0006999` on both the original donor and the completed Stage 1 model. Its 2,500 committed records are outside the training prefix `train-0000000` through `train-0004499`. This is a same-town evaluation on Town03_Opt. It does not establish independent Town05 or unseen-intersection generalization.

| Model | Vehicle IoU at prediction threshold 0.4 | Vehicle IoU at prediction threshold 0.5 |
| --- | ---: | ---: |
| Original nuScenes CVT | 4.66% | 6.46% |
| Stage 1 epoch 40 | 43.57% | 43.92% |

The evaluator resolves these inputs relative to the project checkout. The archived checkpoint and evaluation receipts are under `outputs/archive/runs/frozen4500/`. Re-scoring requires the original local dataset records as well as the model.

| Required artifact | Path |
| --- | --- |
| Production protocol, TRAIN manifest, selected records and trial receipts | `datasets/20261121_multitask_pretrain_25k_v2/` or the retained `datasets/multitask_10k_v1/` release |
| Original donor | `assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt` |
| Completed Stage 1 model | `outputs/archive/runs/frozen4500/checkpoints/last.ckpt` |
| Training receipt for all 40 epochs | `outputs/archive/runs/frozen4500/epoch_metrics.json` |
| Constructor weights | `.cache/torch/hub/checkpoints/efficientnet-b4-6ed6700e.pth` |

If the production manifest is unavailable, the script uses the retained 10k release and reconstructs the original production TRAIN prefix for the identity check. The evaluator checks that the first 4,500 manifest entries match the checkpoint training identity, verifies selected trial hashes, and rejects overlap in sample IDs, trials, seeds or payload hashes.

After provisioning the exact paths, activate the environment and run this CPU command. The script sets four compute threads, one interop thread and reduced process priority.

```bash
python -B archive/frozen4500/evaluate_diser_town03.py
```

A new full evaluation writes `outputs/archive/runs/evaluation/<timestamp>_frozen4500-town03/`. The `--smoke` option checks two records with temporary outputs and requires the same inputs. The separate [Town05 VAL100 evaluator](../archive/frozen4500/evaluate_diser_val100.py) uses the original [100-scene collection](../archive/frozen4500/collect_diser_val100.sh) and writes a fresh `<timestamp>_frozen4500-val100/` run in the same evaluation directory.

The historical Town03 run retained the following files.

```text
outputs/archive/runs/frozen4500/evaluation_unseen_town03/
├── metrics.json
├── results.md
├── train-0004916.png
├── train-0005750.png
└── train-0006583.png
```

Confirm 2,500 scenes, both models, and globally pooled counts at thresholds 0.4 and 0.5 in the results. The figures show six RGB inputs and vehicle masks for the same examples. Preserve this saved evidence when preparing a new output destination.
