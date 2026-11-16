# Manual Hugging Face upload handoff

Both local upload trees are ready; no repository, account access or upload was created by this task. Use your own private Hugging Face dataset repositories initially. Redistribution review remains pending; CARLA code's MIT license is not a dataset license.

| Dataset | Prepared directory | Scenes | NPZ payload |
| --- | --- | --- | --- |
| Vehicle reconstruction | `/home/jungjae/project/ec518_project/datasets/huggingface_prepared/diser_carla_vehicles_20261115` | 25,000 train + 1,000 val | 10,829,265,488 bytes |
| Three-task **preview** | `/home/jungjae/project/ec518_project/datasets/huggingface_prepared/ec518_carla_multitask_preview_train3653_20261115` | 3,653 train + 1,500 val + 1,500 test | 35,225,413,072 bytes |

Each includes a dataset card, manifests, exact original manifests, configuration, source/provenance and verification reports. Checkpoints, credentials, simulator/runtime files and console/debug logs are excluded. The 3,653-sample report is included separately from the historical canonical 2,501-sample report.

## Layout and safety

Payloads are hardlinks to immutable original NPZ files: **never edit or chmod staged NPZ files**, because those changes would affect the originals. Upload/download is read-only. Original raw directories, file names and collection-resume paths are unchanged. The staging trees are loader inputs, never collector resume roots.

Within each split, `samples/shard_000/` contains at most 1,000 files. Published manifests differ from originals only in relative file paths. `release.json` maps all original/published paths and records checksums, sizes and preview state. `provenance/original_manifests/` retains the exact originals. The preview is frozen at 3,653 train samples; later collection will not add files to this snapshot.

## Upload manually

Commands below require your own authenticated `hf` CLI from `huggingface_hub`. Install it in a separate upload environment if needed; do not upgrade the tested CARLA/PyTorch environment for uploading. Replace `YOUR_ACCOUNT` with your chosen destination. These commands have not been executed here.

```bash
hf repos create YOUR_ACCOUNT/diser-carla-vehicles --repo-type dataset --private
hf upload YOUR_ACCOUNT/diser-carla-vehicles /home/jungjae/project/ec518_project/datasets/huggingface_prepared/diser_carla_vehicles_20261115 --repo-type dataset

hf repos create YOUR_ACCOUNT/ec518-carla-multitask-preview-v1 --repo-type dataset --private
hf upload YOUR_ACCOUNT/ec518-carla-multitask-preview-v1 /home/jungjae/project/ec518_project/datasets/huggingface_prepared/ec518_carla_multitask_preview_train3653_20261115 --repo-type dataset
```

Re-run the same upload after interruption; the supported Hub uploader skips already uploaded content. Use fresh repository names for immutable new releases rather than overwriting preview history. Do not upload either original collection directory directly.

HF currently recommends fewer than 100,000 files/repository and fewer than 10,000 entries/folder; these staged trees stay within those counts. Both current payloads total about 42.9 GiB, below the published 100 GB free private tier before other account usage, but only you can verify available account quota. See [storage limits](https://huggingface.co/docs/hub/storage-limits) and [resumable uploads](https://huggingface.co/docs/huggingface_hub/guides/upload). No account quota, remote integrity or download test is claimed.

## Download and verify after your upload

Pin the uploaded repository commit, then use a fresh download directory:

```bash
hf download YOUR_ACCOUNT/ec518-carla-multitask-preview-v1 --repo-type dataset --revision YOUR_COMMIT --local-dir /YOUR/FRESH/DOWNLOAD
```

Set the downloaded root and verify every published payload, original manifest and copied provenance item against `release.json`:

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

Each dataset card provides a representative NumPy loading example. The original manifest-backed CVT loader also accepts these nested paths. NPZ is preserved for training compatibility; no automatic Hugging Face Dataset Viewer support is promised.

## Recreate a release later

From the repository root on `master`, run `python -B av_rig_design/prepare_dataset_release.py --help`; provide a fresh output directory, the unchanged canonical source and the reviewed card. A repeatable `--evidence` argument includes external JSON verification reports. Preparation refuses an active writer, occupied lock, unresolved episode, changed checksum or existing output. Cross-filesystem hardlinks fail instead of silently copying large data.
