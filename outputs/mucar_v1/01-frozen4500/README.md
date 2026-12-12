# Pretrained Stage 1 on the frozen 4,500-scene snapshot

The full nuScenes CVT initialized this vehicle-only Stage 1 model. Training used the 4,500-record TRAIN snapshot, fresh AdamW, batch size 16 and 40 epochs (11,280 optimizer updates). The epoch-40 checkpoint was scored offline. The teammate's later 10k scratch run has a different initializer and dataset. [Training protocol](../../../docs/diser_frozen4500.md) · [Training epochs](epochs.csv)

| Evaluation panel | Scenes | Donor IoU at 0.4 | Epoch 40 at 0.4 | Donor IoU at 0.5 | Epoch 40 at 0.5 |
|---|---:|---:|---:|---:|---:|
| Seen TRAIN subset | 24 | 4.40% | 63.00% | 6.35% | 65.51% |
| Held-out Town03_Opt records | 2,500 | 4.66% | 43.57% | 6.46% | 43.92% |

The Town03_Opt check used records 4,500–6,999 from the same acquisition. Trial identifiers, seeds, sample IDs and content hashes were checked against the 4,500 training records. This measures same-town performance on disjoint records. It does not establish performance on new intersections or the PPO design-validation panel. [Foreground counts, IoU and checkpoint hashes](vehicle-iou.csv)

Training began on **Nov 23, 2026**. The original training log contains an SCC scratch path consistent with job **8879816**. No scheduler receipt or executed Git revision was recovered. The saved settings record the TRAIN manifest and nuScenes initializer hashes. [Resolved training configuration](training-config.yaml) · [Run provenance, selection and hashes](run-provenance.json)

The saved comparison selected five examples spanning typical and extreme outcomes. On the representative scene, `train-0005885`, vehicle IoU at 0.5 was 27.40% for the donor and 43.69% after 40 epochs. Selection used the distance to the pooled Stage 1 IoU among scenes with near-median ground-truth occupancy. [All five scene comparisons with TP, FP and FN](selected-scene-metrics.csv)

![Donor and epoch-40 vehicle predictions at threshold 0.5 on the selected representative scene](representative-prediction.png)

The workstation archive is `outputs/archive/runs/frozen4500/`. Its `epoch_metrics.csv`, `evaluation/metrics.json` and `evaluation_unseen_town03/metrics.json` hold the original measurements. The November 21 date in the historical name identifies the acquisition. The original comparison matrices and selection receipt are in `outputs/archive/runs/diagnostics/20261123_stage1-bev-prediction-comparisons/`.
