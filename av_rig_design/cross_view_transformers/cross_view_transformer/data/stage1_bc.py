"""Strict B+C Stage 1 data views and replayable, unpadded camera batches.

The stored six-view observations stay unchanged. Subsets are an explicit V3
training adaptation, not new CARLA scenes. Native decoding/calibration checks
remain in :class:`CarlaManifestDataset`.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .carla_dataset import CarlaManifestDataset


SAMPLER_PROTOCOL = 'bc30k_variable_camera_batches_v1'
TRAIN_MANIFESTS = (
    '2b9ae1821ce1a72aa04ec03b3512eb9ddc2f2c0386845947d862a2e9e1fe431e',
    '1302233fcdf40b330ded6011acd85aabbcc44894b1c0df83fe5956970832f2f0',
)
CONFIG_HASHES = (
    '9316fff8db0d904ba65e4f28960156eafa0a1199dcb4c561f9929ba1685598c4',
    '3f1d4bb137fcab96127c0290750b59c7aa90751dc3832048c679e24f4ecd6b3a',
)
VAL1189_MANIFEST = 'd4858cf65c287c81fa04a6a05c6e310eb36135ce8370c418b2b05d9130b4f42f'


def file_sha256(path):
    """Hash a file without loading a whole dataset into memory."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _identity_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _payload_path(root, row):
    """Disallow path escape and symlinks before trusting a manifest checksum."""
    relative = Path(row['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Payload path must remain inside its dataset split')
    path = root / relative
    if any(parent.is_symlink() for parent in (path, *path.parents) if parent != root.parent):
        raise ValueError('Dataset payload paths must not contain symlinks')
    if not path.is_file() or root not in path.resolve().parents:
        raise ValueError(f'Missing or escaped payload: {path}')
    return path


def _admit_split(root, split, count, offset, config_hash, manifest_hash=None, complete=True):
    """Admit native identities before using the existing strict payload reader."""
    root = Path(root).resolve()
    raw = (root / 'manifest.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if manifest_hash is not None and digest != manifest_hash:
        raise ValueError(f'Pinned {split} manifest identity differs: {root}')
    manifest = json.loads(raw)
    dataset = CarlaManifestDataset(root, load_lane_targets=True)
    expected_status = 'complete' if complete else 'collecting'
    if (dataset.format_version != 3 or dataset.split != split or dataset.pilot is not False
            or dataset.config_sha256 != config_hash or len(dataset) != count
            or dataset.status != expected_status
            or manifest.get('map_name') != ('Town03_Opt' if split == 'train' else 'Town05_Opt')
            or manifest.get('sample_index_offset', 0) != offset):
        raise ValueError(f'Native {split} dataset scope/semantics differ from the B+C protocol')
    if complete and manifest['target_samples'] != count:
        raise ValueError('Completed split target does not equal its record count')
    for local_index, row in enumerate(dataset.samples):
        index = offset + local_index
        expected_seed = (42 if split == 'train' else 1000042) + index
        if (row['index'] != index or row.get('scene_seed') != expected_seed
                or row.get('trial') != local_index or row.get('trial_step') != 50):
            raise ValueError(f'Global/local sample identity or acquisition step differs: {row["sample_id"]}')
        _payload_path(root, row)
    return dataset


def camera_indices(index, epoch, count, seed=2022, validation=False):
    """Select RGB/K/E indices together with no process-global RNG consumption.

    Per-scene permutations make subsets nested across counts. Six-camera
    observations necessarily retain all six original views. Smaller subsets may
    repeat by chance across epochs; they are independent deterministic draws.
    """
    if (any(type(value) is not int for value in (index, epoch, count, seed))
            or not 1 <= count <= 6 or index < 0 or epoch < 0 or seed < 0):
        raise ValueError('Expected a nonnegative scene/epoch and camera count 1..6')
    if validation and epoch != 0:
        raise ValueError('Validation camera subsets are fixed, never epoch-dependent')
    generator = np.random.default_rng(np.random.SeedSequence([seed, epoch, index, int(validation), 17]))
    return tuple(sorted(int(i) for i in generator.permutation(6)[:count]))


def _load_subset(native, local_index, global_index, epoch, count, seed, validation, source):
    """Hash then decode the unchanged native observation and slice only views."""
    row = native.samples[local_index]
    path = _payload_path(native.root.resolve(), row)
    before = path.stat()
    if file_sha256(path) != row['sha256']:
        raise ValueError(f'Payload checksum differs: {row["sample_id"]}')
    sample = native[local_index]
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f'Payload changed while reading: {row["sample_id"]}')
    selected = camera_indices(global_index, epoch, count, seed, validation)
    for key in ('image', 'intrinsics', 'extrinsics'):
        sample[key] = sample[key][list(selected)]
    # Metadata is for accounting; the CVT receives only its usual tensor inputs.
    sample.update(sample_id=row['sample_id'], global_index=global_index,
                  local_index=local_index, source_dataset=source,
                  selected_camera_indices=torch.tensor(selected, dtype=torch.long),
                  scene_seed=row['scene_seed'], sample_sha256=row['sha256'])
    return sample


class BCTrainDataset(torch.utils.data.Dataset):
    """Exactly 25k B + 5k C records; no historical 10k prefix is added."""

    def __init__(self, b_root, c_root, seed=2022, verify_payloads=True):
        if type(seed) is not int or seed < 0 or type(verify_payloads) is not bool:
            raise ValueError('Dataset seed must be a nonnegative integer; verification must be boolean')
        self.seed = seed
        self.children = [
            _admit_split(b_root, 'train', 25000, 0, CONFIG_HASHES[0], TRAIN_MANIFESTS[0]),
            _admit_split(c_root, 'train', 5000, 25000, CONFIG_HASHES[1], TRAIN_MANIFESTS[1]),
        ]
        # Disjoint IDs, seeds and payloads are checked independently, not inferred
        # from directory names. These sets include both source collections.
        for field in ('sample_id', 'scene_seed', 'sha256'):
            values = [row[field] for child in self.children for row in child.samples]
            if len(set(values)) != 30000:
                raise ValueError(f'B+C records duplicate {field}')
        self.identity = dict(protocol=SAMPLER_PROTOCOL, split='train', records=30000,
                             source_roots=[str(child.root.resolve()) for child in self.children],
                             manifests=list(TRAIN_MANIFESTS), configurations=list(CONFIG_HASHES),
                             offsets=[0, 25000], seed=self.seed,
                             vehicle_target='npc_only', lane_target='native_buffered_nonroad_validity')
        self.identity['sha256'] = _identity_hash(self.identity)
        if verify_payloads:
            self.verify_payloads()

    def __len__(self):
        return 30000

    def verify_identity(self):
        for child, expected in zip(self.children, TRAIN_MANIFESTS):
            if file_sha256(child.root / 'manifest.json') != expected:
                raise ValueError('TRAIN manifest changed after admission')

    def verify_payloads(self):
        self.verify_identity()
        for child in self.children:
            for row in child.samples:
                if file_sha256(_payload_path(child.root.resolve(), row)) != row['sha256']:
                    raise ValueError(f'TRAIN payload checksum differs: {row["sample_id"]}')

    def qualify_decoding(self):
        """Decode both collection boundaries through the actual subset path.

        Full admission verifies all 30k byte hashes. This additional bounded CPU
        check verifies native decoding, the C global/local offset, calibration,
        normalization and unmodified targets for 16 scenes from each source.
        It is not a model forward or GPU-capacity qualification.
        """
        self.verify_identity()
        target_hashes, records, batches = {}, {}, []
        for source, offset, count in (('B', 0, 25000), ('C', 25000, 5000)):
            indices = [offset + index for index in (*range(8), *range(count - 8, count))]
            for cameras in range(1, 7):
                samples = []
                for index in indices:
                    sample = self[index, 0, cameras]
                    if (sample['global_index'] != index or sample['local_index'] != index - offset
                            or sample['source_dataset'] != source
                            or sample['sample_id'] != f'train-{index:07d}'):
                        raise ValueError('Decoded B/C global/local identity differs')
                    hashes = {key: hashlib.sha256(sample[key].contiguous().numpy().tobytes()).hexdigest()
                              for key in ('vehicle_bev', 'lane_bev', 'lane_valid')}
                    if index in target_hashes and target_hashes[index] != hashes:
                        raise ValueError('Camera subset changed a vehicle/lane target or validity mask')
                    target_hashes[index] = hashes
                    records[index] = dict(source=source, sample_id=sample['sample_id'], global_index=index,
                                          local_index=sample['local_index'], sample_sha256=sample['sample_sha256'],
                                          target_sha256=hashes)
                    samples.append(sample)
                batch = torch.utils.data.default_collate(samples)
                expected = dict(image=(16, cameras, 3, 224, 400),
                                intrinsics=(16, cameras, 3, 3), extrinsics=(16, cameras, 4, 4))
                if any(tuple(batch[key].shape) != shape or not torch.isfinite(batch[key]).all()
                       for key, shape in expected.items()):
                    raise ValueError('Decoded native physical-batch image/calibration shape or values differ')
                if batch['image'].dtype != torch.float32 or not ((batch['image'] >= 0) & (batch['image'] <= 1)).all():
                    raise ValueError('Decoded native RGB must be float32 scaled once to [0,1]')
                batches.append(dict(source=source, camera_count=cameras, physical_batch=16,
                                    global_indices=indices, selected_camera_indices=batch['selected_camera_indices'].tolist()))
        self.verify_identity()
        return dict(status='passed', distinct_records=32, records_per_source={'B': 16, 'C': 16},
                    decoded_subsets=192, physical_batches=12, camera_counts=[1, 2, 3, 4, 5, 6],
                    targets_unchanged=True, model_execution=False, records=list(records.values()), batches=batches)

    def __getitem__(self, key):
        index, epoch, count = key
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError('B+C global sample index must be in [0,30000)')
        source = 0 if index < 25000 else 1
        local = index if source == 0 else index - 25000
        return _load_subset(self.children[source], local, index, epoch, count, self.seed, False, 'BC'[source])


def create_validation_snapshot(source_split, output):
    """Freeze a small manifest view, retaining and checking original payload bytes.

    This is an immutable *reference view*, not another 15 GB payload copy. Any
    later parent-manifest or selected-payload change makes this view fail closed.
    The source's collecting status and 1500-record acquisition target are kept.
    """
    source = Path(source_split).resolve()
    output = Path(output).resolve()
    native = _admit_split(source, 'val', 1189, 0, CONFIG_HASHES[0], VAL1189_MANIFEST, complete=False)
    for row in native.samples:
        if file_sha256(_payload_path(source, row)) != row['sha256']:
            raise ValueError(f'Validation payload checksum differs: {row["sample_id"]}')
    raw = (source / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != VAL1189_MANIFEST:
        raise ValueError('Validation source changed while creating its snapshot')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'manifest.json').write_bytes(raw)
    receipt = dict(format_version=1, kind='immutable_manifest_reference_view', split='val',
                   count=1189, source_split=str(source), source_manifest_sha256=VAL1189_MANIFEST,
                   manifest_sha256=VAL1189_MANIFEST, payload_hashes_verified=True,
                   source_status='collecting', source_target=1500,
                   note='No payload copies; admission and each access reject parent/selected-payload changes.')
    (output / 'frozen.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
    return receipt


class NativeValidationDataset(torch.utils.data.Dataset):
    """A complete native VAL1500 or the explicitly pinned immutable VAL1189 view."""

    def __init__(self, root, seed=2022, verify_payloads=True, expected_manifest_sha256=None):
        self.root = Path(root).resolve()
        if type(seed) is not int or seed < 0 or type(verify_payloads) is not bool:
            raise ValueError('Dataset seed must be a nonnegative integer; verification must be boolean')
        self.seed = seed
        receipt_path = self.root / 'frozen.json'
        self.receipt_sha256 = None
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_bytes())
            expected = dict(format_version=1, kind='immutable_manifest_reference_view', split='val',
                            count=1189, source_manifest_sha256=VAL1189_MANIFEST,
                            manifest_sha256=VAL1189_MANIFEST, payload_hashes_verified=True,
                            source_status='collecting', source_target=1500)
            if any(receipt.get(key) != value for key, value in expected.items()):
                raise ValueError('Validation snapshot receipt differs from the pinned cohort')
            if file_sha256(self.root / 'manifest.json') != VAL1189_MANIFEST:
                raise ValueError('Validation snapshot manifest changed')
            self.native = _admit_split(receipt['source_split'], 'val', 1189, 0,
                                       CONFIG_HASHES[0], VAL1189_MANIFEST, complete=False)
            self.receipt_sha256 = file_sha256(receipt_path)
        else:
            if (not isinstance(expected_manifest_sha256, str) or len(expected_manifest_sha256) != 64
                    or any(c not in '0123456789abcdef' for c in expected_manifest_sha256)):
                raise ValueError('Completed VAL1500 requires its independently verified manifest SHA-256')
            self.native = _admit_split(self.root, 'val', 1500, 0, CONFIG_HASHES[0], expected_manifest_sha256)
        self.identity = dict(protocol=SAMPLER_PROTOCOL, split='val', records=len(self.native),
                             source_root=str(self.native.root.resolve()),
                             manifest_sha256=self.native.manifest_sha256,
                             snapshot_receipt_sha256=self.receipt_sha256,
                             config_sha256=CONFIG_HASHES[0], seed=self.seed,
                             subset_epoch=0, camera_counts=[1, 2, 3, 4, 5, 6])
        self.identity['sha256'] = _identity_hash(self.identity)
        if verify_payloads:
            self.verify_payloads()

    def __len__(self):
        return len(self.native)

    def verify_identity(self):
        if file_sha256(self.native.root / 'manifest.json') != self.identity['manifest_sha256']:
            raise ValueError('Validation parent manifest changed after admission')
        if self.receipt_sha256 is not None and (
                file_sha256(self.root / 'frozen.json') != self.receipt_sha256
                or file_sha256(self.root / 'manifest.json') != VAL1189_MANIFEST):
            raise ValueError('Validation snapshot identity changed after admission')

    def verify_payloads(self):
        self.verify_identity()
        for row in self.native.samples:
            if file_sha256(_payload_path(self.native.root.resolve(), row)) != row['sha256']:
                raise ValueError(f'Validation payload checksum differs: {row["sample_id"]}')

    def __getitem__(self, key):
        index, epoch, count = key
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError('Validation sample index is outside the admitted cohort')
        self.verify_identity()
        return _load_subset(self.native, index, index, epoch, count, self.seed, True, 'B_val')


class CameraBatchSampler(torch.utils.data.Sampler):
    """Replayable global permutations with one real camera count per batch.

    The cursor advances only through ``set_progress`` after a committed update,
    never when workers prefetch. Therefore restoring a checkpoint resumes at the
    next unconsumed batch. Across 40 x 1875 batches each count appears 12500 times.
    """

    def __init__(self, size=30000, batch_size=16, seed=2022, epochs=40, epoch=0, start_batch=0):
        if (any(type(value) is not int for value in (size, batch_size, seed, epochs))
                or size <= 0 or batch_size <= 0 or size % batch_size or epochs <= 0 or seed < 0):
            raise ValueError('Sampler needs complete physical batches and positive epochs')
        self.size, self.batch_size, self.seed, self.epochs = int(size), int(batch_size), int(seed), int(epochs)
        self.batches_per_epoch = self.size // self.batch_size
        self.set_progress(epoch, start_batch)

    def set_progress(self, epoch, next_batch):
        if (type(epoch) is not int or type(next_batch) is not int
                or not 0 <= epoch <= self.epochs or not 0 <= next_batch <= self.batches_per_epoch
                or (epoch == self.epochs and next_batch != 0)):
            raise ValueError('Sampler cursor lies outside the training schedule')
        self.epoch, self.next_batch = epoch, next_batch

    def set_epoch(self, epoch):
        self.set_progress(epoch, 0)

    def __len__(self):
        if self.epoch == self.epochs:
            return 0
        return self.batches_per_epoch - self.next_batch

    def __iter__(self):
        if self.epoch == self.epochs:
            return
        # A private generator keeps worker timing and validation RNG irrelevant.
        permutation = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, 29])).permutation(self.size)
        for batch in range(self.next_batch, self.batches_per_epoch):
            count = (self.epoch * self.batches_per_epoch + batch) % 6 + 1
            yield [(int(index), self.epoch, count)
                   for index in permutation[batch * self.batch_size:(batch + 1) * self.batch_size]]

    def state_dict(self):
        return dict(protocol=SAMPLER_PROTOCOL, size=self.size, batch_size=self.batch_size,
                    seed=self.seed, epochs=self.epochs, epoch=self.epoch, next_batch=self.next_batch)

    def load_state_dict(self, state):
        expected = self.state_dict()
        if set(state) != set(expected) or any(type(state[key]) is not type(expected[key]) or state[key] != expected[key]
                for key in ('protocol', 'size', 'batch_size', 'seed', 'epochs')):
            raise ValueError('Sampler resume identity differs')
        self.set_progress(state['epoch'], state['next_batch'])
