# Frozen 4,500-record Stage 1 run

The final user-approved scope is **TRAIN-only**. No VAL collection, validation metrics, or best-validation checkpoint is required. Earlier VAL-dependent preparation is superseded.

- Dataset: `datasets/20261121_multitask_pretrain_25k_v2_frozen1_4500`, 4,500 independently copied and native-verified records.
- Configuration: `av_rig_design/cross_view_transformers/config/experiment/cvt_diser_frozen4500.yaml`.
- SCC job: `scripts/scc_diser_frozen4500.sh`, one A100 80 GB, eight slots, 48 hours.
- Training: full nuScenes CVT initialization, fresh AdamW, standard BatchNorm, batch 16, 40 epochs, one 11,280-update OneCycle schedule. These subset/initializer choices are not a claim of matching the authors' historical run exactly.
- Outputs: full per-epoch TRAIN loss, LR and timing in `epoch_metrics.csv/json`; full native epoch checkpoints and `checkpoints/last.ckpt`. No validation or best-checkpoint fields.
- Resume: set `EC518_RESUME` to the prior attempt's `checkpoints/last.ckpt`, keep the same dataset and schedule, and resubmit. Interrupted unsaved work after that checkpoint is replayed.
