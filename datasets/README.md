# Datasets and experiment inputs

A sample describes a synchronized scene and its complete camera rig. Dataset payloads, pretrained models and CARLA development layouts are distributed separately from Git. Obtain the original samples and manifests from the project owners for exact reproduction. No public release of these inputs is assumed.

## Stage 1 data

The [B+C reader](../av_rig_design/cross_view_transformers/cross_view_transformer/data/stage1_bc.py) checks native format v3, map, acquisition protocol, split status, sample IDs, scene seeds, manifest bytes and payload hashes. Keep the original trial directories and their relative paths. B and C are separate roots.

| Relative to `datasets/` | Records | Manifest SHA-256 |
| --- | ---: | --- |
| `20261121_multitask_pretrain_25k_v2/train` | 25,000 | `2b9ae1821ce1a72aa04ec03b3512eb9ddc2f2c0386845947d862a2e9e1fe431e` |
| `20261205_multitask_pretrain_5k_v2/train` | 5,000 | `1302233fcdf40b330ded6011acd85aabbcc44894b1c0df83fe5956970832f2f0` |
| `20261121_multitask_pretrain_25k_v2/val` | 1,189 | `d4858cf65c287c81fa04a6a05c6e310eb36135ce8370c418b2b05d9130b4f42f` |

B and C contribute 30,000 Town03_Opt scenes and 180,000 stored RGB views. Each trajectory has a six-camera rig. The sampler chooses one through six views per physical batch, applying the same subset to RGB and both calibration arrays. Subsets leave the scene targets unchanged. The 1,189 Town05_Opt validation records use fixed subsets for each count. They are development data.

Prepare the validation reference once, from the repository root with the [environment](../README.md) active. Use a new destination. The function checks the original manifest and all 1,189 payloads before writing a copy of the manifest and a `frozen.json` receipt.

```bash
export B="$PWD/datasets/20261121_multitask_pretrain_25k_v2"
export C="$PWD/datasets/20261205_multitask_pretrain_5k_v2"
export VAL="$PWD/datasets/val1189"
python -B - "$B/val" "$VAL" <<'PY'
import sys
from av_rig_design.cross_view_transformers.cross_view_transformer.data.stage1_bc import create_validation_snapshot
create_validation_snapshot(*sys.argv[1:])
PY
```

The receipt references B VAL by absolute path. Keep that split unchanged, including its `collecting` status and original target of 1,500. Recreate the reference at a new location after moving data. Training checkpoints also bind dataset identity and resolved paths, so moving a run may prevent strict continuation. The [Stage 1 command](../README.md#running-the-pipeline) takes `--b-root "$B/train" --c-root "$C/train" --val-root "$VAL"`.

For acquisition from scratch, follow the [source-pinned collection guide](../docs/diser_six_collection.md). New CARLA renders may have different hashes and cannot silently replace the admitted B+C inputs.

## Online PPO data

The final [DISeR-aligned scene profile](../av_rig_design/configs/mucar_v3_diser_vehicle_lane_scene.yaml) draws fresh Town03_Opt TRAIN scenes. It uses four frozen Town05_Opt layouts for separate development probes and reserves Town04_Opt for TEST. Retain the original development-bank `manifest.json`, `complete.json` and all four referenced NPZ files for matched replay. A newly generated bank has its own identity. The online provider checks the source inventory, layout geometry, target hashes and capture evidence. See [simulation](../av_rig_design/simulation/README.md) for the scoring contract.

The earlier vehicle-only V3 protocol used a different pretraining checkpoint, nine development layouts and reserved Town01_Opt. Those assets do not match the two-task runs.

## Sample format

Each split has a `manifest.json`. Resolve each row's `path` relative to its split. Verify the SHA-256 digest and load NPZ files with `allow_pickle=False`. The native loader scales RGB to float32 in [0, 1] before CVT normalization.

| Key | Contents |
| --- | --- |
| `image` | RGB uint8 of shape `[N, 3, 224, 400]` |
| `intrinsics`, `extrinsics` | Per-view calibration of shape `[N, 3, 3]` and `[N, 4, 4]` |
| `bev` | Vehicle foreground on a 200 × 200 grid spanning 100 × 100 metres |
| `lane_bev`, `lane_valid` | Painted lane markings and known cells on the same grid |
| `signal_state`, `signal_eligible` | Red 0, yellow 1, green 2, or an ineligible target. Visibility is recorded separately. |
| Frame IDs, poses, `metadata_json` | Synchronization, geometry and annotation provenance |

B+C vehicle targets exclude ego and static map vehicles. Camera coverage never changes these targets. Teacher images, simulator state and annotations are excluded from prediction inputs.

## Other cohorts

These historically distinct records explain the earlier [experiment archive](../outputs/README.md). Never add an overlapping prefix to B+C.

| Directory or release | Scope |
| --- | --- |
| `20261115_multitask_pretrain_25k` (A) | [Variable-camera collection](../av_rig_design/data_collection/README.md) with 25,000 TRAIN, 1,500 VAL and 1,500 TEST scenes. Includes static vehicles and governing-signal labels. Used by the earlier three-task Stage 1/2 workflow. |
| `20261115_multitask_pretrain_10_pilot` | TRAIN review evidence from records 0, 1, 2 and 9. The four NPZs and four teacher RGBs use the older root name `ec518_multitask_20261115_pilot_v2` in the [review metadata](../av_rig_design/configs/multitask_reference/README.md). |
| `multitask_10k_v1` | The first 10,000 B TRAIN records and a separate 100-scene VAL subset. [Split fingerprints](../outputs/mucar_v2/scc-job-9120376/provenance.json) |
| `20261114_diser_pretrain_25k`, `20261115_diser_pretrain_10k` | [Vehicle-only release](../docs/datasets/diser_carla_vehicles.md) and its 10k selection, whose manifests reference the parent payloads. |
| `huggingface_prepared/ec518_carla_multitask_preview_train3653_20261115` | [Frozen A preview](../docs/datasets/ec518_carla_multitask_preview.md) with 3,653 TRAIN scenes. |

## Preparing a release of dataset A

Stop collection and prepare a reviewed dataset card matching the exact snapshot. Choose a new output on the same filesystem. The [release utility](../av_rig_design/data_collection/release.py) preserves original manifests and rewrites publication paths. It hashes the card but cannot check its prose. Inspect the card and metadata for private paths and redistribution rights before sharing.

```bash
python -B -m av_rig_design.data_collection.release \
  --source "$PWD/datasets/20261115_multitask_pretrain_25k" \
  --output "$PWD/datasets/huggingface_prepared/my_release_v1" \
  --card "${CARD:?Set CARD to the reviewed Markdown card}" --snapshot-label my-release-v1
```

Check samples, metadata, both sets of manifests and the card against `release.json` after any transfer. Hardlinked payloads share inodes with the originals. Keep them read-only and use the original collection root for recovery.
