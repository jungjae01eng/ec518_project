# DISeR and MuCaR Stage 1

MuCaR extends the DISeR vehicle segmentation model with a lane-marking head. Stage 1 trains both heads from RGB and camera calibration. The final comparison varies their supervised loss weights. PPO then starts from either the 70/30 or 90/10 checkpoint and uses equal online loss weights in both reward conditions. The [earlier three-task pipeline](../diser_six_training.md) includes governing-signal recognition separately.

## Method comparison

The DISeR references are the [ICCV paper](../papers/diser.pdf), [supplement, section 2.3](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Klinghoffer_DISeR_Designing_Imaging_ICCV_2023_supplemental.pdf) and [released source at a49fe9c](https://github.com/tzofi/diser/tree/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655/av_rig_design). The release defaults alone cannot establish the exact settings of a published run.

| Component | DISeR | MuCaR B+C |
| --- | --- | --- |
| Supervision | Vehicle BEV segmentation | NPC vehicle and masked lane-marking BEV segmentation |
| Pretraining | 25,000 randomized scenes, 40 epochs in the supplement | 30,000 recorded scenes, 40 epochs with one presentation per scene per epoch |
| Inputs | Calibrated CVT, 224 × 400 images and 200 × 200 BEV | Same image and grid dimensions, one to six actual views drawn from six recorded mounts |
| Initialization | Released backbone supports ImageNet weights | [Verified nuScenes CVT](../../assets/checkpoints/cvt_nuscenes_vehicles_50k.json) with a new lane head |
| Optimization | Supplement describes Adam, released trainer constructs AdamW with a default 30,001-step limit | AdamW with 75,000 OneCycle updates, physical batch 16 and normal BatchNorm |
| Evaluation | Final selected rigs use separate per-rig datasets | Stage 1 uses the native B development panel. Final equal-adaptation TEST comparison remains open. |

The [model configuration](../../av_rig_design/cross_view_transformers/config/model/cvt.yaml) uses EfficientNet-B4 features, a calibration-aware 128-channel encoder and a 128/128/64 decoder. The grid covers 100 × 100 m. Vehicle focal loss averages all cells. Lane focal loss averages known cells within each scene and then scenes with known support. Both use gamma 2, with alpha balancing disabled.

## Dataset identity

Obtain the original [recorded releases](../diser_six_collection.md), including their native manifests and payloads. `B` and `C` below name the two collection roots, each containing a `train/` directory. The [reader](../../av_rig_design/cross_view_transformers/cross_view_transformer/data/stage1_bc.py) checks the manifests, sample order and payloads. A newly rendered collection may differ even with the same random seeds.

| Split | Records | Manifest SHA-256 |
| --- | ---: | --- |
| B TRAIN, Town03_Opt, indices 0–24,999 | 25,000 | `2b9ae1821ce1a72aa04ec03b3512eb9ddc2f2c0386845947d862a2e9e1fe431e` |
| C TRAIN, Town03_Opt, indices 25,000–29,999 | 5,000 | `1302233fcdf40b330ded6011acd85aabbcc44894b1c0df83fe5956970832f2f0` |
| B DEV, Town05_Opt, frozen prefix | 1,189 | `d4858cf65c287c81fa04a6a05c6e310eb36135ce8370c418b2b05d9130b4f42f` |

B DEV was frozen while the parent manifest still had status `collecting` and a target of 1,500. The snapshot stores the original parent path and verifies its contents. Keep the parent unchanged. A completed 1,500-record validation set requires its own independently verified digest and defines a different experiment.

## Training and validation

Use the [project environment](../../README.md) from the checkout root. The following Bash commands assume the original data at the paths shown. Update the two root variables to match the provisioned locations. Create the validation view once and give every run a fresh output directory.

```bash
B="$PWD/datasets/20261121_multitask_pretrain_25k_v2"
C="$PWD/datasets/20261205_multitask_pretrain_5k_v2"
RUN="$PWD/outputs/archive/runs/training/bc-$(date +%Y%m%d_%H%M%S)"
VAL="$RUN/b-val1189"
export EC518_NUSCENES_CHECKPOINT="$PWD/assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt"
python -B - "$B/val" "$VAL" <<'PY'
import sys
from cross_view_transformer.data.stage1_bc import create_validation_snapshot
create_validation_snapshot(*sys.argv[1:])
PY
```

Select one of the three profile names. For the current source, run the two blocks below in order. To match the original source fingerprints, follow [the reconstruction procedure](#reconstruct-the-original-training-sources) between the two blocks.

```bash
PROFILE=vehicle_lane_stage1_bc30k_70_30_v1
```

```bash
python -B -m av_rig_design.perception.stage1_training \
  --config "av_rig_design/configs/$PROFILE.yaml" \
  --b-root "$B/train" --c-root "$C/train" --val-root "$VAL" \
  --initializer "$EC518_NUSCENES_CHECKPOINT" --device cuda --output "$RUN/$PROFILE"
```

| Profile | Vehicle / lane loss | Job | Vehicle IoU | Masked lane IoU |
| --- | --- | ---: | ---: | ---: |
| [vehicle_lane_stage1_bc](../../av_rig_design/configs/vehicle_lane_stage1_bc.yaml) | 1.0 / 1.0 | 9256412 | 24.87% | 57.62% |
| [vehicle_lane_stage1_bc30k_70_30_v1](../../av_rig_design/configs/vehicle_lane_stage1_bc30k_70_30_v1.yaml) | 1.4 / 0.6 | 9262641 | 29.11% | 57.97% |
| [vehicle_lane_stage1_bc30k_90_10_v1](../../av_rig_design/configs/vehicle_lane_stage1_bc30k_90_10_v1.yaml) | 1.8 / 0.2 | 9262642 | 33.74% | 58.36% |

Each run used seed 2022, FP32, gradient norm clipping at 5, maximum LR 0.004, weight decay 1e-7 and 1,875 updates per epoch. Every batch uses one camera count. The sampler assigns 12,500 batches to each count over 40 epochs, totaling 1.2 million scene presentations. Deterministic view subsets preserve the alignment of RGB, intrinsics and extrinsics. Targets are unchanged across subsets.

The [runner](../../av_rig_design/perception/stage1_training.py) evaluates before training and after each epoch. It pools foreground intersections and unions across the 1,189 scenes separately for each camera count at sigmoid threshold 0.4. The table averages those six IoUs equally. To recompute the final values from a completed run, use the original run directory or the output above.

```bash
python -B - "$RUN/$PROFILE" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
receipt = json.loads((root / "completion.json").read_text())
raw = (root / "validation-step-00075000.json").read_bytes()
assert receipt["status"] == "completed" and receipt["global_step"] == 75000
assert hashlib.sha256(raw).hexdigest() == receipt["validation_sha256"]
scores = json.loads(raw)
assert scores["scenes"] == 1189 and scores["threshold"] == 0.4 and scores["state_unchanged"]
for task in ("vehicle", "lane"):
    rows = [scores["per_camera_count"][str(k)][task] for k in range(1, 7)]
    mean = sum(row["tp"] / (row["tp"] + row["fp"] + row["fn"]) for row in rows) / 6
    print(task, f"{mean:.2%}")
PY
```

## Reconstruct the original training sources

The [checkpoint contract](stage1_bc_implementation_verification.md) hashes all Python modules under perception, data collection and the native CVT package, plus the CVT model configuration. Historical source identities differ from the current checkout. The following commands require both commits in local Git history. They export an isolated copy without changing the checkout or index. Run them after selecting `PROFILE` and before invoking the training command above.

```bash
TRAIN_SRC="$RUN/source-$PROFILE"
mkdir "$TRAIN_SRC"
git archive 3d42c41 av_rig_design | tar -x -C "$TRAIN_SRC"
if [[ "$PROFILE" != vehicle_lane_stage1_bc ]]; then
  git archive aec12b7 av_rig_design/perception/stage1_training.py \
    av_rig_design/configs/vehicle_lane_stage1_bc30k_70_30_v1.yaml \
    av_rig_design/configs/vehicle_lane_stage1_bc30k_90_10_v1.yaml | tar -x -C "$TRAIN_SRC"
fi
cd "$TRAIN_SRC"
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
```

Keep the absolute initializer, data, cache and output paths set in the original shell. Return to the checkout and restore its `PYTHONPATH` before launching PPO. Matching all 52 source fingerprints does not guarantee bitwise-identical GPU training or allow a regenerated donor to replace a pinned checkpoint.

## Interpretation

The table compares one run per loss setting on a shared development panel. An earlier variable-camera control used batch size one, different labels and a different schedule. Its poor vehicle result cannot isolate the effect of a single change. The [V2 experiment](../../outputs/mucar_v2/scc-job-9120376/README.md) used 10,000 training scenes and a separate 100-scene validation panel. The [PPO comparison](diser_vs_mucar_v3_ppo.md) scores fresh TRAIN scenes before online fitting. Its per-scene reward and the pooled Stage 1 IoUs answer different questions.
