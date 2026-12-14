# Datasets

One sample is one synchronized scene and its complete rig of **1–6 RGB images**. Sample counts and image counts differ. **No dataset payloads, model weights or V3 development captures are included in a fresh Git clone.** Obtain the recorded artifacts separately; this guide, configurations and release cards are versioned with the source.

## Dataset inventory

The table records historical dataset identities and configured/completed counts; it is not a claim that every directory exists on the current workstation or a public download service. Local availability must be checked before use. The date prefix identifies the collection or subset. The count in the name refers to TRAIN records. `diser` identifies vehicle-only pretraining data. `multitask` identifies vehicle BEV, lane markings and governing-signal annotations.

| Name under `datasets/` | TRAIN / VAL / TEST | Purpose |
| --- | --- | --- |
| `20261114_diser_pretrain_25k` | 25,000 / 1,000 / — | [Vehicle-only baseline](../docs/datasets/diser_carla_vehicles.md) with 1–6 cameras. |
| `20261115_diser_pretrain_10k` | 10,000 / 1,000 / — | Selected vehicle records. The manifests reference files in the 25k vehicle dataset. |
| `20261115_multitask_pretrain_25k` | 25,000 / 1,500 / 1,500 | Completed three-task dataset with 1–6 cameras and held-out TEST. |
| `20261115_multitask_pretrain_10_pilot` | 10 / — / — | Second pilot with 10 synchronized records and 35 rig RGB images. Records 0, 1, 2 and 9 supply evidence for the TRAIN lane review. |
| `20261121_multitask_pretrain_25k_v2` | 25,000 TRAIN target / 1,500 optional VAL / — | One six-camera record per independently seeded trajectory. The [desktop launcher](../docs/diser_six_collection.md) collects TRAIN. |
| `multitask_10k_v1` | 10,000 / 100 / — | SCC six-camera training snapshot, kept locally on bu-desktop. Its TRAIN records are the first 10k admitted from the Nov 21 acquisition. The VAL manifest matches the separately kept 100-scene validation subset. [Split fingerprints](../outputs/mucar_v2/scc-job-9120376/provenance.json) |
| `huggingface_prepared/ec518_carla_multitask_preview_train3653_20261115` | 3,653 / 1,500 / 1,500 | [Frozen three-task release preview](../docs/datasets/ec518_carla_multitask_preview.md). |

The completed vehicle and variable-camera three-task datasets use Town03_Opt for TRAIN and Town05_Opt for VAL. The latter uses Town04_Opt for TEST. Prepared upload views retain their publication names under `huggingface_prepared/`.

The retired six-camera catalog run contained 500 records from 50 trajectories. Its preserved diagnostic reports and the separate randomized ten-frame pilot are documented in the [six-camera guide](../docs/diser_six_collection.md#previous-protocols).

Use the physical directory `datasets/20261115_multitask_pretrain_25k/` for training and collection status. Native Stage 1/2 resume recognizes the original `ec518_multitask_20261115` directory in older checkpoints after verifying the TRAIN, VAL and TEST manifest hashes. Subsequent resumes of those runs retain the recorded contract.

The 10k subset manifests point directly into `20261114_diser_pretrain_25k`, recorded as `diser_carla_pretrain_20261114_verified` in older runs. The original manifests and selection config are in the subset's `provenance/original-paths/` directory. Its `index.json` records both sets of hashes and how to locate each original sample.

Two older records use retired directory names. For the archived vehicle run, set `DISER_DATA_ROOT="$PWD/datasets/20261115_diser_pretrain_10k"` in place of `diser_carla_pretrain_10k_seed20261115`. To open the four sample NPZs and four teacher RGBs cited by the frozen TRAIN lane review, substitute `20261115_multitask_pretrain_10_pilot` for `ec518_multitask_20261115_pilot_v2` in the recorded paths. Each file retains its recorded SHA-256.

The original pilot and pilots v3–v5 were retired after their development checks were superseded. Ten original v4/v5 metadata files, their path/hash index and a short explanation are retained locally under `outputs/archive/provenance/multitask_pilot_validation/`. Those archived manifests describe retired captures; they cannot load samples or resume collection.

The variable-camera Stage 1/2 production profiles require all 25,000 TRAIN, 1,500 VAL and 1,500 TEST records. Use `20261115_multitask_pretrain_25k` for these profiles. The vehicle-only baseline and fixed-six reconstruction have separate training configurations.

## Required V3 artifacts

V3 fresh TRAIN captures are generated online; it does **not** require regenerating the historical 25k dataset or replaying the 60-layout TRAIN bank. It does require the verified vehicle Stage 1 donor, cached EfficientNet constructor weights and the existing development-bank package. These private experiment artifacts must be obtained from the project owners; no public download is claimed.

| Artifact | Required identity/use |
| --- | --- |
| Vehicle Stage 1 donor | SHA-256 `6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676`; used separately for PM and policy encoder initialization |
| Development-bank `manifest.json` | SHA-256 `de37a124708c28d8a59ee5559f3357ab692918a8f0e809122c3daa60114a4e3d`; retain completion receipt and referenced NPZ paths |
| Nine `analysis_validation` payloads | Existing Town05 development reference layouts; never FIFO training inputs |
| EfficientNet-B4 constructor weights | `$TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth` |
| Official nuScenes CVT donor | Only for workflows requesting it; [download identity](../assets/checkpoints/cvt_nuscenes_vehicles_50k.json), distinct from the V3 Stage 1 donor |

The local handoff convention is:

```text
outputs/archive/deployments/vehicle_bank_long5004/assets/stage1.ckpt
outputs/archive/runs/camera_design/vehicle_bank_long_20261207/bank/
    manifest.json
    complete.json
    vehicle-analysis_validation-*.npz
```

Use explicit paths in settings preparation if artifacts are stored elsewhere. Preserve manifest-relative paths and original bytes. The [V3 pipeline guide](../av_rig_design/pipeline/README.md#mucar-v3-fresh-scene-protocol) checks the selected donor, bank and payload hashes during offline admission. Shell checksum checks from the repository root are:

```bash
DONOR="$PWD/outputs/archive/deployments/vehicle_bank_long5004/assets/stage1.ckpt"
BANK="$PWD/outputs/archive/runs/camera_design/vehicle_bank_long_20261207/bank/manifest.json"
printf '%s  %s\n' 6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676 "$DONOR" | sha256sum -c -
printf '%s  %s\n' de37a124708c28d8a59ee5559f3357ab692918a8f0e809122c3daa60114a4e3d "$BANK" | sha256sum -c -
```

Fresh V3 reserves Town01_Opt for TEST; this differs from the historical variable-camera dataset's Town04_Opt TEST split. Neither a data split's existence nor development-reference scoring establishes final selected-rig TEST performance.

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

BEV grids cover 100 × 100 m at 0.5 m/cell, with ego-forward up and ego-right right. Vehicle-only labels cover spawned NPCs. The variable-camera three-task dataset also labels static map vehicle components and excludes ego. Lane markings are painted lines; unknown cells are masked. Confirmed signal absence is ineligible; valid governing signals remain supervised when invisible or visibility is unknown.

PM prediction inputs are **RGB and calibration only**. Boxes, semantic/depth annotation images, actor/map identities and signal metadata are supervision or verification data. The manifest-backed loader scales RGB to float32 `[0,1]` once; CVT applies its normalization. Variable camera counts currently require batch size one.

## Collect, resume and verify

Use the [six-camera guide](../docs/diser_six_collection.md) for the one-record-per-trajectory pretraining collection. The [variable-camera collection guide](../av_rig_design/data_collection/README.md) covers the 1–6 camera cohort. The [main README](../README.md) provides the environment, ports and options.

Resume from the original raw dataset root, never a prepared release or download. Existing sample bytes, deterministic identities and recovery counters must remain intact. Status is read-only. Stop collection before verifying. The variable-camera verifier writes reports and returns a nonzero exit for a valid partial dataset. The six-camera verifier can check a partial split against its published trial receipts.

## Load a sample

Set `DATASET_ROOT` to the raw or downloaded dataset root. This representative check validates one manifest checksum before reading its arrays; it is not a full-dataset verification.

```bash
export DATASET_ROOT="$PWD/datasets/20261115_multitask_pretrain_25k"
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

See the [Stage 1/2 commands](../av_rig_design/perception/README.md#usage) for manifest-backed training. Detailed schemas and version-specific verification evidence remain in the release cards.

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

The Hub CLI is not part of the pinned CARLA runtime. Follow the linked CLI documentation in a separate upload environment; account setup, remote upload and download remain manual and unverified here.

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

## Verification scope and related documentation

The shell/Python examples are source-checked; the release CLI help and local donor/manifest checksums passed during this cleanup. No datasets were collected, copied, uploaded or altered. The sample checker is read-only. Release preparation writes a new publication tree and must be launched deliberately. [Collection guide](../av_rig_design/data_collection/README.md) · [Perception](../av_rig_design/perception/README.md) · [Evaluation](../av_rig_design/evaluation/README.md) · [Output archive conventions](../outputs/README.md).
