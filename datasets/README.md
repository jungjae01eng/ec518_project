# Datasets

One sample is one synchronized scene and its complete rig of **1–6 RGB images**. Sample counts and image counts differ. Dataset payloads are local or downloaded; this guide and the linked release cards are versioned with the source.

## Available data

| Dataset | TRAIN / validation / TEST samples | Purpose |
| --- | --- | --- |
| Vehicle-only DISeR reconstruction | 25,000 / 1,000 / none | Baseline vehicle supervision; [release card](../docs/datasets/diser_carla_vehicles.md) |
| Vehicle-only training subset | 10,000 / 1,000 / none | Historical training subset; manifests reference the full vehicle dataset |
| Current three-task CARLA collection | 5,153 collected toward 25,000 / 1,500 / 1,500 | Vehicle, lane-marking and governing-signal supervision; TRAIN is incomplete |
| Frozen three-task preview | 3,653 / 1,500 / 1,500 | Immutable `preview-20261115-train3653`; [release card](../docs/datasets/ec518_carla_multitask_preview.md) |
| Retained three-task pilot v2 | 10 TRAIN / none / none | Original TRAIN lane-review reference captures; excluded from production counts and training/evaluation |

Vehicle data uses Town03_Opt for TRAIN and Town05_Opt for validation. Three-task data adds Town04_Opt for held-out TEST. Validation supports selection; TEST stays outside training and camera selection. The vehicle dataset has no final TEST split.

Existing canonical roots are `datasets/diser_carla_pretrain_20261114_verified/` and `datasets/ec518_multitask_20261115/`. The vehicle subset is `datasets/diser_carla_pretrain_10k_seed20261115/`; its relative manifest paths require the full vehicle dataset to stay in place. Prepared upload views live under `datasets/huggingface_prepared/`. Use `--status` for updated collection counts. The linked cards describe frozen releases, including historical pause positions; they are not current resume instructions.

Keep `datasets/ec518_multitask_20261115_pilot_v2/` unchanged. All ten manifest-listed samples remain intact, and samples 0, 1, 2 and 9 plus their teacher images are the original evidence cited by the current TRAIN lane review. This historical pilot is separate from the production dataset and is not a collection-resume root.

The original pilot and pilots v3–v5 were retired after their development checks were superseded. Ten original v4/v5 metadata files, their path/hash index and a short explanation are retained locally under `outputs/archive/provenance/multitask_pilot_validation/`. Those archived manifests describe retired captures; they cannot load samples or resume collection.

Both shipped EC518 Stage 1/2 profiles require complete 25,000/1,500/1,500 three-task data. Neither the current TRAIN prefix nor the preview passes that production gate. The vehicle-only reconstruction lacks lane/signal labels and uses a separate baseline workflow.

## Structure and labels

Each available split has `manifest.json` and NPZ samples. Always follow each manifest row's `path`: raw collections and sharded publication views can use different layouts. Load NPZ with `allow_pickle=False`.

| Fields | Meaning |
| --- | --- |
| `image` | RGB uint8 `[N,3,224,400]` |
| `intrinsics`, `extrinsics` | Per-camera calibration, `[N,3,3]` and `[N,4,4]` |
| `bev` | Vehicle mask `[1,200,200]` |
| `lane_bev`, `lane_valid` | Three-task painted lane markings and known-cell mask |
| `signal_state`, `signal_eligible` | Three-task red=0/yellow=1/green=2, absent=-1, and supervision validity |
| Frame IDs, poses, `metadata_json` | Synchronization, label evidence and collection provenance |

BEV grids cover 100 × 100 m at 0.5 m/cell, with ego-forward up and ego-right right. Vehicle-only labels cover spawned NPCs; three-task labels also include static map vehicle components, excluding ego. Lane markings are painted lines; unknown cells are masked. Confirmed signal absence is ineligible; valid governing signals remain supervised when invisible or visibility is unknown.

PM prediction inputs are **RGB and calibration only**. Boxes, semantic/depth annotation images, actor/map identities and signal metadata are supervision or verification data. The manifest-backed loader scales RGB to float32 `[0,1]` once; CVT applies its normalization. Variable camera counts currently require batch size one.

## Collect, resume and verify

Use the [collection guide](../av_rig_design/data_collection/README.md) for scene settings, labels and new/resume/status/verify commands. The [main README](../README.md#iv-collect-the-three-task-dataset) provides the environment, ports and options.

Resume from the original raw dataset root, never a prepared release or download. Existing sample bytes, deterministic identities and recovery counters must remain intact. Status is read-only. Verification requires a stopped collection and writes reports, with nonzero exit for a valid partial dataset.

## Load a sample

Set `DATASET_ROOT` to the raw or downloaded dataset root. This representative check validates one manifest checksum before reading its arrays; it is not a full-dataset verification.

```bash
export DATASET_ROOT="$PWD/datasets/ec518_multitask_20261115"
python - <<'PYLOAD'
import hashlib, json, os
from pathlib import Path
import numpy as np
split = Path(os.environ['DATASET_ROOT']) / 'train'
row = json.loads((split / 'manifest.json').read_text())['samples'][0]
path = split / row['path']
assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
with np.load(path, allow_pickle=False) as sample:
    print(row['sample_id'], sample['image'].shape, sample['bev'].shape)
PYLOAD
```

See the [Stage 1/2 commands](../README.md#v-train-the-perception-model) for manifest-backed training. Detailed schemas and version-specific verification evidence remain in the release cards.

## Prepare and publish a release

Keep each snapshot immutable. The existing prepared vehicle and preview trees are `datasets/huggingface_prepared/diser_carla_vehicles_20261115/` and `datasets/huggingface_prepared/ec518_carla_multitask_preview_train3653_20261115/`.

For a new snapshot, write a **new reviewed card matching its exact counts, version and evidence**. The release utility copies and hashes the supplied card; it does not validate its prose against the manifests. Do not reuse the frozen 3,653-sample card for a 5,153-sample or completed release.

With collection stopped, choose a new output and matching card:

```bash
DATASET="$PWD/datasets/my_multitask_dataset"
RELEASE="$PWD/datasets/huggingface_prepared/my_release_v1"
CARD="/absolute/path/to/reviewed-matching-card.md"
python -B -m av_rig_design.data_collection.release \
  --source "$DATASET" --output "$RELEASE" --card "$CARD" --snapshot-label my-release-v1
```

Preparation refuses unsafe recovery state, an active writer, occupied output or invalid payloads. Use repeatable `--evidence <report.json>` for additional verification reports. It preserves NPZ bytes and original manifests, rewrites only publication paths, and records hashes in `release.json`.

Prepared NPZs are hardlinks: **never edit or chmod them**, since they share the originals' inodes. Preparation requires a shared filesystem for hardlinks. Releases are loading/upload views, not collection recovery roots.

Upload manually using an authenticated `hf` CLI in a separate upload environment. Keep initial sharing private while redistribution review is pending; no public dataset license is assigned by these cards. Choose the repository, then pin the uploaded commit when downloading. See the [official CLI instructions](https://huggingface.co/docs/huggingface_hub/guides/cli).

```bash
REPO=YOUR_ACCOUNT/YOUR_DATASET
hf repos create "$REPO" --repo-type dataset --private
hf upload "$REPO" "$RELEASE" --repo-type dataset
hf download "$REPO" --repo-type dataset --revision YOUR_COMMIT --local-dir /YOUR/FRESH/DOWNLOAD
```

Verify the fresh download against `release.json`, including payloads, original/published manifests, copied provenance and the card:

```bash
export RELEASE_ROOT=/YOUR/FRESH/DOWNLOAD
python - <<'PYVERIFY'
import hashlib, json, os
from pathlib import Path
root = Path(os.environ['RELEASE_ROOT'])
release = json.loads((root / 'release.json').read_text())
def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()
for row in release['samples'] + release['metadata']:
    assert digest(root / row['published_path']) == row['sha256'], row['published_path']
for split, row in release['manifests'].items():
    assert digest(root / row['published_path']) == row['published_sha256']
    assert digest(root / 'provenance/original_manifests' / (split + '.json')) == row['original_sha256']
assert digest(root / 'README.md') == release['card_sha256']
print('PASS:', release['total_samples'], 'samples')
PYVERIFY
```

Also load representative downloaded samples before claiming remote integrity. Upload/download verification has not been performed by this documentation cleanup. NPZ is retained for training compatibility; automatic Dataset Viewer support is not promised.
