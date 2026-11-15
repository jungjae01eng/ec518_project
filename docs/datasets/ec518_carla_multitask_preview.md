---
pretty_name: EC518 CARLA Multi-Task Preview
task_categories:
  - image-segmentation
  - image-classification
tags:
  - carla
  - autonomous-driving
  - multi-view
  - synthetic
size_categories:
  - 1K<n<10K
---

# EC518 CARLA multi-task dataset: preview

**Version: `preview-20261115-train3653`. This is an incomplete development snapshot, not the final 25,000-sample training dataset.**

Each sample contains one scene and its complete synchronized rig of one to six cameras. Labels cover vehicle BEV segmentation, painted lane-marking BEV segmentation, and the red/yellow/green state governing the ego lane. One scene counts as one sample, regardless of camera count.

The dataset extends a documented DISeR-based CARLA reconstruction. It is not the authors' original dataset or an exact recovery of their unpublished collection recipe.

## Publication status and permissions

The proposed initial release is private. The Hugging Face destination, teammate access and redistribution permissions must be approved before upload. No dataset license has been assigned by this card; CARLA/map assets and upstream code require their own attribution and permission review before public publication.

The local data has been checked. Remote upload, download and integrity checks remain unverified until a repository is approved and populated. Store the final repository ID and immutable Hub revision in the release record.

## Splits

| Split | Map | Samples | RGB images | Collection target |
| --- | --- | ---: | ---: | ---: |
| Training | Town03_Opt | 3,653 | 11,131 | 25,000 |
| Validation | Town05_Opt | 1,500 | 4,505 | 1,500 |
| Held-out test | Town04_Opt | 1,500 | 4,515 | 1,500 |

The splits use separate maps and eight/four/four selected ego approaches. Their sample IDs, scene seeds and map/junction partition keys are disjoint. Validation is selection data; the held-out test split is not another validation split. No test-set model performance is reported here.

| Split | 1 camera | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 344 | 885 | 1,142 | 877 | 347 | 58 |
| Validation | 146 | 378 | 482 | 328 | 151 | 15 |
| Test | 139 | 401 | 464 | 328 | 138 | 30 |

## Files and schema

Each split has a `manifest.json` and `samples/shard_000/<sample_id>.npz` files, with at most 1,000 samples per shard directory. Published manifest rows preserve all original fields except `path`, which points into this directory layout. Exact original manifests are retained under `provenance/original_manifests/`, and `release.json` records the original-to-published path mapping. NPZ bytes, sample IDs, calibration and label schema are unchanged. Load NPZ files with `allow_pickle=False`.

| Array | Shape / dtype | Meaning |
| --- | --- | --- |
| `image` | `[N,3,224,400]`, uint8 | RGB, channel-first; width 400, height 224 |
| `intrinsics` | `[N,3,3]`, float32 | Camera intrinsics in pixels |
| `extrinsics` | `[N,4,4]`, float32 | CVT ego-to-camera optical transforms |
| `bev` | `[1,200,200]`, uint8 | Binary vehicle mask |
| `lane_bev` | `[1,200,200]`, uint8 | Binary painted lane-marking mask |
| `lane_valid` | `[1,200,200]`, bool | Known lane cells; false means unknown |
| `signal_state` | scalar, int64 | Red=0, yellow=1, green=2; absent=-1 |
| `signal_eligible` | scalar, bool | Valid governing-signal supervision |
| `rgb_frame_ids` | `[N]`, int64 | Each camera's capture frame |
| `snapshot_frame` | scalar, int64 | Corresponding world/label frame |
| `rig_configuration` | `[N,6]`, float64 | x, y, z in metres; pitch, yaw, FoV in degrees |
| `camera_world_poses_carla`, `camera_ego_poses_carla` | `[N,4,4]`, float64 | Sensor-to-world and sensor-to-ego CARLA poses |
| `ego_world_pose_carla` | `[4,4]`, float64 | Ego-to-world CARLA pose |
| `metadata_json` | Unicode scalar | Collection settings, labels and provenance |

The full NPZ schema has 33 arrays. Additional arrays retain vehicle boxes, synchronized semantic/depth annotation images, annotation-camera calibration and validity evidence. These are label-generation and verification data, **not perception-model inputs**. Predictions receive RGB and calibration only.

Both BEV masks use the same 100 m × 100 m ego-centred grid at 0.5 m per cell, with forward toward the top and ego-right toward the right. Calibration converts CARLA axes into the CVT ego/optical conventions. Do not mix raw CARLA poses with CVT extrinsics without that conversion.

Vehicle labels include the 15 spawned NPCs and static map vehicle components, excluding ego. This differs from the separate DISeR vehicle-pretraining dataset, which labels the spawned NPCs only.

Lane labels represent painted markings, not drivable area or waypoint centre lines. Unknown cells must be ignored in lane loss and IoU, not treated as background. Training samples contain 4,070–10,296 known cells out of 40,000 (mean 6,987.8); supervision is partial.

## Signal labels and visibility

The governing signal is associated with the ego lane before camera sampling, independently of camera placement. Nine of each ten samples use a uniquely associated signal, with globally balanced red/yellow/green states; the tenth has confirmed absence. These are different scenes, not matched state triples.

| Split | Red / yellow / green | Absent | Any visible | All verified invisible | Visibility unresolved |
| --- | --- | ---: | ---: | ---: | ---: |
| Training | 1,096 / 1,096 / 1,096 | 365 | 1,673 | 1,571 | 44 |
| Validation | 450 / 450 / 450 | 150 | 750 | 598 | 2 |
| Test | 450 / 450 / 450 | 150 | 634 | 709 | 7 |

Visibility columns cover governed rigs only. Confirmed absence has state -1 and is ineligible for the three-class signal loss. Valid governing labels remain eligible when the signal is invisible or visibility is unresolved. Keep presence, label validity and visibility separate; a difficult camera view does not remove the evaluation case.

Visibility uses projected head geometry plus synchronized semantic/depth evidence. It indicates visible head surfaces, not guaranteed bulb-state legibility. Per-camera visibility is true/false/unknown and is retained in `metadata_json`.

## Collection and provenance

Collection used CARLA 0.9.15, a 0.05 s physics step, five warmup frames, stationary ego/15 NPCs and 15 weighted randomized weather categories. Scene, rig and phase seeds are 42, 2022 and 2023, with separate split/index derivations. Seeds preserve sampling inputs but do not promise identical rendered pixels after restarting CARLA.

Six independent uniform released camera actions are sampled and conditioned on a nonempty rig. Camera-count probabilities are `[6,15,20,15,6,1]/63`; counts are not sampled uniformly. Rigs are not filtered to make a governing signal visible.

Camera bounds are x ±2.090605 m, y ±0.997059 m, z 1.385296–1.885296 m, pitch ±20°, yaw ±180° and FoV 50–120°. Roll is fixed at zero. These use the released DISeR Experiment B bounds as a documented reconstruction decision.

Keep `generation_config.json/.yaml`, split manifests, approach catalogs, reviewed lane-validity assets, collection/run ledgers and verification reports with the release. Original sample metadata contains collection-time commands and absolute machine paths; these are historical provenance, not portable loading instructions. Legacy raw episode-ID fields are missing in some records; operational ledgers resolve all training/validation episodes, while the first 700 test episode IDs remain unknown. No missing IDs were invented or written back into samples.

## Verification and integrity

All 3,653 admitted training samples passed frame, calibration, pose, label and provenance checks. Validation/test had prior full geometry passes, and every one of their 3,000 NPZ checksums was rechecked at pause. No gaps, missing files, corrupt samples, orphan NPZs or temporary samples were found.

| Original collection manifest | SHA-256 |
| --- | --- |
| `train/manifest.json` | `3bb181498990e86019f801383aab3ac41ae54aa2a5f93a0d7f1799f1a1a41996` |
| `val/manifest.json` | `ce7960a507241fb4d6faf8a87fe90c70b9246b4976d0b7a9640f47a3f1e969f3` |
| `test/manifest.json` | `a2d2a9744abb2a32ee2d25e8f4d5615eed1617bd7c28b4af5fbecd2fd06a163f` |

The canonical training `verification.json` is an older 2,501-sample report and is preserved unchanged. The release retains the separate paused-prefix 3,653-sample native report at `provenance/evidence/paused-train3653-native-verification.json`, whose SHA-256 is `e9daf3f47acd2acde9f1a3f4d2bfade8333e0a40c9f1905d0e6ecc883fc3873d`. This report has `complete: false` and target 25,000.

The upload staging index (`release.json`) records frozen split counts, original/published paths, sample hashes and original/derived manifest hashes. The original manifest hashes above belong to `provenance/original_manifests/`, not the derived loading manifests. Compare downloaded NPZ hashes with the published manifests and retain the originals for provenance. The publisher must verify remote contents and manually download/load representative samples before claiming a completed upload.

Local staging uses hardlinks where source and staging share a filesystem, avoiding a second copy of approximately 32.8 GiB of sample payloads. Hardlinks share the source inode: never edit or change permissions of staged NPZ files. Staging is an immutable upload view, not a collector output/resume directory. The canonical collection keeps its original flat sample paths.

## Download and load

Upload is manual and remains outside this preparation step. After a repository is approved, upload the staged directory tree with its manifests, `release.json`, provenance and NPZ files. Record the resulting immutable dataset revision.

For a representative manual download check, use the repository file browser to download a split manifest and one NPZ named in it. Preserve its published relative path under the chosen local dataset directory. Compare its SHA-256 against the manifest before loading. Download the remaining files with the same layout when consuming the full snapshot. No Hugging Face account, token or API access was requested or used to prepare this card.

The following local example reads one downloaded scene without CVT or CARLA:

```python
import json
from pathlib import Path
import numpy as np

root = Path("/path/to/downloaded/dataset")
manifest = json.loads((root / "train/manifest.json").read_text())
record = manifest["samples"][0]
with np.load(root / "train" / record["path"], allow_pickle=False) as sample:
    inputs = {key: sample[key] for key in ("image", "intrinsics", "extrinsics")}
    targets = {key: sample[key] for key in
               ("bev", "lane_bev", "lane_valid", "signal_state", "signal_eligible")}
print(record["sample_id"], inputs["image"].shape, targets["bev"].shape)
```

The project manifest-backed CVT loader scales uint8 RGB to float32 [0,1] once; CVT performs its own normalization. Variable camera counts require batch size one or an explicitly compatible batching method. The full Stage 1 training profile deliberately rejects this incomplete preview instead of silently training on fewer than 25,000 samples.

## Limitations and intended use

This snapshot supports development and label/model-interface checks. It does not establish trained perception accuracy, PPO optimization quality or generalization. The eight/four/four fixed approaches, stationary scenes, synthetic rendering and partial lane coverage limit diversity.

One reviewed semantic-proxy border pixel in training sample 1692 lies about 0.147 m outside an included vehicle footprint; the existing rasterization/tolerance and record were preserved. Native CARLA capture-time crashes remain unresolved, and requested shutdown still faults in Vulkan teardown after world cleanup. These failures are documented, not claimed fixed by successful captures.

Future collection must produce a new versioned release without changing this preview's manifest/sample bytes. Local collection remains paused; the next production ID is `train-0003653` with scene seed 3695. This card does not authorize resuming collection or starting training.

Source: [EC518 collection branch](https://github.com/jungjae01eng/ec518_project/tree/multitask-data). Starting method: [DISeR: Designing Imaging Systems with Reinforcement Learning, ICCV 2023](https://github.com/tzofi/diser).
