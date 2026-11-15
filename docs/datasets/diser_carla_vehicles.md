---
pretty_name: DISeR-style CARLA vehicle pretraining reconstruction
task_categories:
- image-segmentation
language:
- en
tags:
- carla
- synthetic
- bird-eye-view
- multi-camera
size_categories:
- 10K<n<100K
---
# DISeR-style CARLA vehicle pretraining data

A documented reconstruction for EC518 research, not an author-provided dataset or an exact recovery of DISeR's unpublished recipe. This release contains vehicle labels only; it does not provide lane or signal supervision.

## Splits

| Split | Map | Scenes | RGB images |
| --- | --- | ---: | ---: |
| train | Town03_Opt | 25,000 | 76,317 |
| val | Town05_Opt | 1,000 | 3,012 |

A scene contains one synchronized nonempty rig with 1–6 cameras. Validation is separate from training and is not a final held-out test set.

## Collection and reconstruction choices

CARLA 0.9.15 rendered width 400 × height 224 images. Six independent uniform placement proposals are conditioned on at least one camera; camera-count probabilities are [6,15,20,15,6,1]/63. Positions, pitch, yaw and FoV use released Experiment B bounds, roll is fixed at zero, and camera/scene random streams are separate. Generation settings and seeds are included verbatim.

Vehicle targets contain all 15 task-spawned NPC vehicles and exclude ego. They do not include the static-vehicle union added in the separate EC518 three-task dataset. The common 200 × 200 BEV covers 100 × 100 m at 0.5 m/cell, with ego-forward up and ego-right right. Capture frames, measured camera poses, calibration and target geometry were verified before release preparation.

## Schema

Each lossless NPZ retains the original 16 arrays, identifiers and metadata. Key arrays are RGB `image`: uint8 [N,3,224,400]; `intrinsics`: float32 [N,3,3]; `extrinsics`: float32 [N,4,4]; and binary vehicle `bev`: uint8 [1,200,200]. Camera/ego world poses, rig configuration, RGB/snapshot frame IDs, vehicle box corners and JSON provenance are retained.

The CVT loader converts RGB to float32 [0,1] once; CVT applies its own normalization. Model prediction inputs are RGB and calibration. Ground truth and simulator metadata are supervision/verification data.

## Local release layout and loading

`train/manifest.json` and `val/manifest.json` keep every original row field and SHA-256; only `path` points to upload-friendly `samples/00000/...` subfolders. Exact original manifests are preserved in `provenance/original_manifests/`. `release.json` maps original to published paths and records hashes, source locations and sizes. NPZ bytes are unchanged.

Use the dataset repository ID you choose and pin its uploaded commit revision:

```python
from huggingface_hub import snapshot_download
root = snapshot_download("YOUR_ACCOUNT/YOUR_DATASET", repo_type="dataset", revision="YOUR_COMMIT")
```

Read without simulator or model dependencies:

```python
from pathlib import Path
import json, numpy as np
split = Path(root) / "train"
row = json.loads((split / "manifest.json").read_text())["samples"][0]
with np.load(split / row["path"], allow_pickle=False) as sample:
    image = sample["image"]  # N cameras, RGB channels, height, width
    calibration = sample["intrinsics"], sample["extrinsics"]
    vehicle_mask = sample["bev"]
```

The `diser-repro` branch of `jungjae01eng/ec518_project` provides `CarlaManifestDataset` and the separate 40-epoch training configuration. Batch size one preserves variable camera counts. This release snapshot is for loading, not for resuming the original collector; resume uses the unchanged canonical local dataset.

## Verification and limitations

Saved collection evidence covers all 26,000 scenes and 12 representative frozen CVT forward/loss checks; those checks performed no optimizer updates. Local release preparation additionally checks counts, NPZ checksums and manifest/path correspondence. No remote upload/download check is claimed before the user performs it.

The authors' exact sampler, checkpoint and optimization recipe were unavailable. Generated scenes are not independently sampled real-world intersections, and no perception accuracy is established by integrity checks. A later separate 10k-scene development training run is paused at 76k updates; its last full validation near 70k had zero IoU@0.4/0.5. Full 40-epoch DISeR reconstruction training has not run.

Collection-time metadata/report paths may refer to earlier local directories. They remain historical provenance and are not loading requirements. Checkpoints, environments, simulator binaries, credentials and debugging logs are excluded from upload contents.

## Attribution and redistribution

Credit DISeR (ICCV 2023), Cross-View Transformers, and CARLA. [CARLA 0.9.15](https://github.com/carla-simulator/carla/tree/0.9.15) distinguishes MIT simulator code, CC-BY CARLA assets and separate Unreal Engine terms. Do not infer a dataset license from the CVT code license. A complete generated-output/asset redistribution review remains pending; prepare private sharing first and do not mark this dataset publicly licensed until the project owner resolves it.
