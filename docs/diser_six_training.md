# Fixed-six perception training and evaluation

Two distinct experiments use fixed-six data. The current native profiles train a vehicle model and transfer it to a three-task model. The historical V1 run used a separate source snapshot and different loss weights. The [final B+C experiment](research/diser_vs_mucar_v3_stage1.md) trains both BEV heads together and passes those weights directly to PPO.

## Native profiles in this checkout

Use the [root environment](../README.md), the [nuScenes initializer](../assets/checkpoints/cvt_nuscenes_vehicles_50k.json) and a complete native `ec518_diser_six_v1` release with 25,000 TRAIN and 1,500 VAL records. These profiles have no TEST loader. The 1,189-record B development view is incompatible. Set `EC518_DATA_ROOT` to the directory containing both splits.

| Profile | Initialization | Supervision | Schedule |
| --- | --- | --- | --- |
| [Stage 1](../av_rig_design/cross_view_transformers/config/experiment/cvt_diser_six_stage1_v1.yaml) | Verified nuScenes vehicle CVT | Vehicle BEV | 40 epochs, 62,520 updates |
| [Stage 2](../av_rig_design/cross_view_transformers/config/experiment/cvt_diser_six_stage2_v1.yaml) | Trained vehicle-only Stage 1 from the same TRAIN and VAL manifests | Vehicle, lane marking and governing signal with unit coefficients | One epoch, 1,563 updates |

Both use physical batch 16, one GPU, seed 2022, AdamW and a fresh OneCycle schedule with maximum LR 0.004. The last partial batch counts. The [trainer](../av_rig_design/cross_view_transformers/scripts/train.py) runs validation after each epoch. Inspect `val/metrics/` in TensorBoard for vehicle IoU, masked lane IoU and eligible signal counts as applicable.

```bash
export EC518_DATA_ROOT="$PWD/datasets/fixed-six-complete"
export EC518_NUSCENES_CHECKPOINT="$PWD/assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt"
export EC518_TRAIN_OUT="$PWD/outputs/archive/runs/training/stage1"
export EC518_STAGE2_OUT="$PWD/outputs/archive/runs/training/stage2"
TRAINER=av_rig_design/cross_view_transformers/scripts/train.py
RUN_ID="six-$(date +%Y%m%d_%H%M%S)"
(
  set -e
  python -B "$TRAINER" +experiment=cvt_diser_six_stage1_v1 "experiment.uuid=$RUN_ID"
  export EC518_STAGE1_CHECKPOINT="$EC518_TRAIN_OUT/$RUN_ID/checkpoints/last.ckpt"
  test -f "$EC518_STAGE1_CHECKPOINT"
  python -B "$TRAINER" +experiment=cvt_diser_six_stage2_v1 "experiment.uuid=$RUN_ID"
)
```

The two output roots must be distinct. Preserve the original Stage 1 checkpoint, even when resuming Stage 2. Native continuation uses the original profile with a new run ID and `experiment.resume_checkpoint="$CHECKPOINT"` pointing to a full Lightning checkpoint. Both profiles were resolved with `--cfg job --resolve` during submission review. Full training was not rerun.

## Historical V1 training

[Job 9035149](../outputs/mucar_v1/03-stage2/README.md) used 10,000 training and 100 validation records. Its [vehicle-only donor](../outputs/mucar_v1/02-stage1-10k/selected_checkpoint.json) was trained from scratch and selected at epoch 28, step 17,500. Stage 2 ran for five epochs at batch size two, with vehicle, lane and signal coefficients 1, 0.01 and 0.001. See [the recorded settings](../outputs/mucar_v1/03-stage2/settings_by_job.json).

Reproduction requires the external V1 source snapshot named `source_for_jungjae`, including its local changes on top of `f01397e`. The base commit alone lacks the weighted loss and the `cvt_six_10k_*` profiles. The commands below assume the snapshot, data and original checkpoint are provisioned at the indicated locations. They run the original training code in a subshell so its Python imports stay separate. The profile and overrides were checked against the archived source with `--cfg job --resolve`.

```bash
export EC518_DATA_ROOT="$PWD/datasets/multitask_10k_v1"
export EC518_STAGE1_CHECKPOINT="$PWD/assets/checkpoints/v1/epoch-27-step-17500.ckpt"
export EC518_STAGE2_OUT="$PWD/outputs/archive/runs/training/stage2"
V1_SOURCE="$PWD/outputs/archive/v1-source"
(
  set -e
  cd "$V1_SOURCE"
  export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
  RUN_ID="stage2-10k-5epochs-$(date +%Y%m%d_%H%M%S)"
  RUN_DIR="$EC518_STAGE2_OUT/$RUN_ID"
  python -B av_rig_design/cross_view_transformers/scripts/train.py \
    +experiment=cvt_six_10k_stage2_5epochs ++trainer.log_every_n_steps=1 \
    "experiment.uuid=$RUN_ID" \
    "++experiment.callbacks=[{_target_:pytorch_lightning.callbacks.ModelCheckpoint,dirpath:$RUN_DIR/step_checkpoints,every_n_train_steps:1000,save_top_k:-1}]"
)
```

Validation runs every 1,000 updates. The [logged GPU metrics](../outputs/mucar_v1/03-stage2/scc-job-9035149-metrics.csv) at step 25,000 were 42.05% vehicle and 54.08% masked lane IoU at threshold 0.4. There were zero eligible signals, so governing-state accuracy is undefined.

## Evaluate a saved Stage 2 model

Return to the current checkout and its environment. The following CPU evaluation uses all 100 V1 validation records. Supply the V1 data and named checkpoint pair with the same paths as above. For a separate native run, use its corresponding data and matching Stage 1 and Stage 2 paths instead.

```bash
export EC518_DATA_ROOT="$PWD/datasets/multitask_10k_v1"
export EC518_STAGE1_CHECKPOINT="$PWD/assets/checkpoints/v1/epoch-27-step-17500.ckpt"
export EC518_STAGE2_CHECKPOINT="$PWD/assets/checkpoints/v1/model.ckpt"
python -B - <<'PY'
import os
from pathlib import Path
import torch
from av_rig_design.perception.cvt import load_multitask_from_stage2
from cross_view_transformer.data.carla_dataset import CarlaManifestDataset
from cross_view_transformer.metrics import IoUMetric, MaskedLaneIoU, EligibleSignalAccuracy

model = load_multitask_from_stage2(os.environ["EC518_STAGE2_CHECKPOINT"],
    stage1_checkpoint_path=os.environ["EC518_STAGE1_CHECKPOINT"])
data = CarlaManifestDataset(Path(os.environ["EC518_DATA_ROOT"]) / "val", load_multitask_targets=True)
metrics = [IoUMetric(None), MaskedLaneIoU(), EligibleSignalAccuracy()]
with torch.no_grad():
    for batch in torch.utils.data.DataLoader(data, batch_size=2, shuffle=False):
        pred = model({key: batch[key] for key in ("image", "intrinsics", "extrinsics")})
        for metric in metrics:
            metric.update(pred, batch)
for metric in metrics:
    print(type(metric).__name__, metric.compute())
PY
```

The saved V1 `model.ckpt` has SHA-256 `822e1425b8fad5e32cc1e8e6e368f80eccc24c51ac35f788bc1754f5a14b0ef1`. Its 441 state tensors match the separately saved step-25,000 checkpoint exactly. The CPU replay on the matching validation manifest produced **42.08% vehicle and 54.09% masked lane IoU** at 0.4 and zero eligible signals. The small differences from the training log remain unexplained. Keep both results labeled by evaluation method.
