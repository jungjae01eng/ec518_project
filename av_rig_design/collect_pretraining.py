"""Collect, resume, and verify vehicle-only random-rig CARLA pretraining data."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'av_rig_design/cross_view_transformers'))
from cross_view_transformer.data.carla_dataset import load_carla_manifest, vehicle_boxes_to_bev


def write_json(path, value):
    """Replace a metadata file atomically; sample files are never replaced."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def collection_lock(root):
    """Allow only one collector to update this dataset, including its manifests."""
    with (root / '.collection.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another collector is already writing to {root}') from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def sample_rig(config, split, index):
    """Reconstruct the released uniform random-action baseline's final nonempty rig."""
    split_number = 0 if split == 'train' else 1
    seed = [config['rig_seed'], split_number, index]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    empty_proposals = 0
    while True:
        actions = rng.uniform(-1, 1, (6, 7))
        placed = actions[:, 0] > 0  # rescaled placement confidence > 0.5
        if placed.any():
            break
        empty_proposals += 1
    bounds = np.array([config['bounds'][name] for name in ('x', 'y', 'z', 'pitch', 'yaw', 'fov')])
    rig = bounds[:, 0] + (actions[placed, 1:] + 1) * .5 * np.diff(bounds, axis=1)[:, 0]
    return rig, dict(rig_seed_components=seed, proposal_actions=actions.tolist(),
                     rejected_empty_proposals=empty_proposals)


def validate_sample(arrays):
    """Check correspondence and the CVT label frame before admitting a sample."""
    image = arrays['image']
    count = image.shape[0]
    if not (1 <= count <= 6 and image.shape == (count, 3, 224, 400) and image.dtype == np.uint8):
        raise ValueError('RGB must be uint8 [1..6,3,224,400]')
    K, E = arrays['intrinsics'], arrays['extrinsics']
    if K.shape != (count, 3, 3) or E.shape != (count, 4, 4):
        raise ValueError('Calibration does not match the ordered RGB views')
    for name in ('intrinsics', 'extrinsics', 'camera_world_poses_carla', 'camera_ego_poses_carla',
                 'ego_world_pose_carla', 'vehicle_boxes_ego_carla', 'rig_configuration'):
        if not np.isfinite(arrays[name]).all():
            raise ValueError(f'Nonfinite values in {name}')
    if not np.allclose(K[:, 2], [0, 0, 1]) or (K[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError('Invalid pinhole intrinsics')
    if not np.allclose(E[:, 3], [0, 0, 0, 1]) or (np.abs(np.linalg.det(E[:, :3, :3])) < .99).any():
        raise ValueError('Invalid rigid extrinsics')
    if arrays['rgb_frame_ids'].shape != (count,) or not (arrays['rgb_frame_ids'] == arrays['snapshot_frame']).all():
        raise ValueError('RGB and vehicle-label snapshot frames differ')
    if arrays['camera_world_poses_carla'].shape != (count, 4, 4) or arrays['camera_ego_poses_carla'].shape != (count, 4, 4):
        raise ValueError('Camera pose count mismatch')
    if not np.allclose(arrays['ego_world_pose_carla'] @ arrays['camera_ego_poses_carla'], arrays['camera_world_poses_carla'], atol=2e-4):
        raise ValueError('Camera, ego and world poses disagree')
    # Optical coordinates are x-right, y-down, z-forward; CVT ego coordinates use y-left.
    optical_from_carla = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1.]])
    expected_E = optical_from_carla @ np.linalg.inv(arrays['camera_ego_poses_carla']) @ np.diag([1, -1, 1, 1])
    if not np.allclose(E, expected_E, atol=1e-5):
        raise ValueError('Saved calibration disagrees with measured camera poses')
    target = arrays['bev']
    if target.shape != (1, 200, 200) or not np.isin(target, [0, 1]).all():
        raise ValueError('Vehicle target must be binary [1,200,200]')
    if not np.array_equal(target, vehicle_boxes_to_bev(arrays['vehicle_boxes_ego_carla'])):
        raise ValueError('BEV label does not reproduce from the same-frame boxes')
    return count


def read_sample(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    validate_sample(arrays)
    return arrays


def save_sample(path, arrays):
    """Publish a complete NPZ atomically without ever replacing an existing sample."""
    temporary = path.with_suffix('.npz.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        # A hard link publishes the completed file and fails if the destination exists.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return read_sample(path)


def entry_for(path, arrays):
    return dict(sample_id=str(arrays['sample_id']), path='samples/' + path.name,
                camera_count=int(arrays['image'].shape[0]), sha256=checksum(path),
                snapshot_frame=int(arrays['snapshot_frame']), split=str(arrays['split']),
                index=int(arrays['sample_index']))


def open_manifest(directory, config_hash, split, target):
    """Verify recorded files and recover complete sample files left by interruption."""
    directory.mkdir(parents=True, exist_ok=True)
    sample_dir = directory / 'samples'
    sample_dir.mkdir(exist_ok=True)
    manifest_path = directory / 'manifest.json'
    manifest = load_carla_manifest(manifest_path) if manifest_path.exists() else dict(
        format_version=1, status='collecting', split=split, config_sha256=config_hash,
        target_samples=target, samples=[])
    if (manifest['config_sha256'] != config_hash or manifest['split'] != split
            or manifest['target_samples'] != target):
        raise ValueError('Existing dataset has a different configuration, split or target')
    entries = {row['sample_id']: row for row in manifest['samples']}
    for row in entries.values():
        path = directory / row['path']
        if not path.is_file() or checksum(path) != row['sha256']:
            raise ValueError(f'Missing or changed sample: {path}; existing data left intact')
    indexed_paths = {row['path'] for row in entries.values()}
    for path in sorted(sample_dir.glob('*.npz')):
        if 'samples/' + path.name not in indexed_paths:
            arrays = read_sample(path)
            if str(arrays['config_sha256']) != config_hash or str(arrays['split']) != split:
                raise ValueError(f'Orphan sample has different provenance: {path}')
            row = entry_for(path, arrays)
            if (path.name != f'{row["sample_id"]}.npz'
                    or row['sample_id'] != f'{split}-{row["index"]:07d}' or row['index'] < 0):
                raise ValueError(f'Orphan sample has an inconsistent ID/index/filename: {path}')
            if row['sample_id'] in entries:
                raise ValueError(f'Duplicate orphan ID: {row["sample_id"]}')
            entries[row['sample_id']] = row
    if len(entries) > target:
        raise ValueError('Recovered samples exceed the declared target')
    manifest['samples'] = sorted(entries.values(), key=lambda row: row['index'])
    manifest['status'] = 'complete' if len(entries) == target else 'collecting'
    write_json(manifest_path, manifest)
    return manifest


def record_attempt(directory, record):
    with (directory / 'attempts.jsonl').open('a') as log:
        log.write(json.dumps(record) + '\n')


def resources_snapshot(root):
    """Record lightweight Linux memory and disk measurements during collection."""
    memory = {line.split(':')[0]: int(line.split()[1])
              for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
    return dict(available_ram_gib=round(memory['MemAvailable'] / 1024**2, 3),
                peak_python_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                free_disk_gib=round(shutil.disk_usage(root).free / 1024**3, 3))


def create_training_subset(config, source, output, size, seed):
    """Select complete scene/rig samples without copying or changing their NPZ files."""
    source, output = source.resolve(), output.resolve()
    datasets = (PROJECT / 'datasets').resolve()
    if datasets not in output.parents:
        raise ValueError('New subsets must be saved under the project datasets/ directory')
    if output.exists() or source == output or source in output.parents:
        raise ValueError('Choose a new subset directory outside the source dataset')
    if size <= 0 or seed < 0:
        raise ValueError('Subset size must be positive and seed must be nonnegative')
    if (source / 'selection_config.json').exists():
        raise ValueError('Select from the original complete dataset, not another subset')
    if (json.loads((source / 'generation_config.json').read_text()) != config
            or yaml.safe_load((source / 'generation_config.yaml').read_text()) != config):
        raise ValueError('Source generation configuration does not match the supplied configuration')

    # Check parent identities/provenance before selecting any training records.
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifests, parent_hashes, identities = {}, {}, {}
    for split in ('train', 'val'):
        path = source / split / 'manifest.json'
        parent_hashes[split] = checksum(path)
        manifest = load_carla_manifest(path)
        samples = manifest['samples']
        identities[split] = {row['sample_id'] for row in samples}
        if (manifest['status'] != 'complete'
                or manifest['split'] != split or manifest['config_sha256'] != config_hash
                or len(samples) != config[split + '_samples']
                or manifest.get('derived_subset', False)):
            raise ValueError(f'Source {split} manifest is incomplete or has inconsistent provenance')
        manifests[split] = manifest
    if identities['train'] & identities['val']:
        raise ValueError('Source training and validation sample IDs overlap')
    population = len(manifests['train']['samples'])
    if size > population:
        raise ValueError(f'Cannot select {size} distinct samples from {population}')

    # Largest-remainder allocation preserves the observed camera-count proportions.
    strata = {count: sorted((row for row in manifests['train']['samples']
                            if row['camera_count'] == count), key=lambda row: row['index'])
              for count in range(1, 7)}
    quotas = {count: size * len(rows) // population for count, rows in strata.items()}
    remainders = sorted(strata, key=lambda count: (-(size * len(strata[count]) % population), count))
    for count in remainders[:size - sum(quotas.values())]:
        quotas[count] += 1
    selected = []
    for count, rows in strata.items():
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, count])))
        positions = rng.choice(len(rows), size=quotas[count], replace=False)
        selected.extend(rows[int(position)] for position in positions)
    selected.sort(key=lambda row: row['index'])

    # Keep the entire rig/scene and all validation cases, changing only relative file paths.
    selected_ids = {}
    subset_manifests = {}
    referenced_files = set()
    for split, rows in (('train', selected), ('val', manifests['val']['samples'])):
        samples = []
        selected_ids[split] = [row['sample_id'] for row in rows]
        for row in rows:
            path = (source / split / row['path']).resolve()
            if not path.is_file() or checksum(path) != row['sha256']:
                raise ValueError(f'Missing or changed subset reference: {path}')
            if path in referenced_files:
                raise ValueError(f'Training/validation references repeat a sample file: {path}')
            referenced_files.add(path)
            samples.append(dict(row, path=Path(os.path.relpath(path, output / split)).as_posix()))
        subset_manifests[split] = dict(format_version=1, status='complete', split=split,
            config_sha256=config_hash, target_samples=len(samples), samples=samples,
            derived_subset=True, source_manifest_sha256=parent_hashes[split])

    selection = dict(format_version=1, purpose='reduced_budget_training_subset',
        algorithm='proportional camera-count strata; largest remainder; uniform without replacement',
        seed=seed, rng='PCG64 SeedSequence([seed, camera_count])', numpy_version=np.__version__,
        source=Path(os.path.relpath(source, output)).as_posix(),
        source_manifest_sha256=parent_hashes, source_config_sha256=config_hash,
        source_generation_config_file_sha256=checksum(source / 'generation_config.json'),
        implementation_sha256=checksum(Path(__file__)),
        population_by_camera_count={count: len(rows) for count, rows in strata.items()},
        selected_by_camera_count=quotas, training_samples=size,
        training_images=sum(count * amount for count, amount in quotas.items()),
        validation_samples=len(selected_ids['val']), selected_sample_ids=selected_ids,
        selected_ids_sha256=hashlib.sha256(json.dumps(selected_ids, sort_keys=True).encode()).hexdigest(),
        storage='relative references to immutable original NPZ files; no sample copies')
    if any(checksum(source / split / 'manifest.json') != parent_hashes[split] for split in manifests):
        raise ValueError('Source manifests changed during subset selection')

    # Refuse replacement; the marker also prevents accidental live collection into this subset.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'selection_config.json', selection)
    for name in ('generation_config.json', 'generation_config.yaml'):
        shutil.copyfile(source / name, output / name)
    for split, manifest in subset_manifests.items():
        (output / split).mkdir()
        write_json(output / split / 'manifest.json', manifest)
    print(json.dumps(dict(status='subset_created', output=str(output), training_samples=size,
        validation_samples=len(selected_ids['val']), camera_count_histogram=quotas,
        training_images=selection['training_images'], selected_ids_sha256=selection['selected_ids_sha256'])), flush=True)


def collect_split(config, root, split, limit, config_hash):
    """One owner controls CARLA; successful files survive interruption and retries."""
    directory = root / split
    target = config[split + '_samples']
    stop_at = min(target, limit) if limit is not None else target
    manifest = open_manifest(directory, config_hash, split, target)
    start_count = len(manifest['samples'])
    if start_count >= stop_at:
        print(json.dumps(dict(split=split, status='already_collected', samples=start_count)), flush=True)
        return
    # Completed datasets and offline commands do not need simulator dependencies.
    os.environ.setdefault('CARLAPATH', str(PROJECT / 'assets/carla/0.9.15/PythonAPI/carla'))
    from src.sim_nuscenes import VehicleDataCollector
    used_indexes = [row['index'] for row in manifest['samples']]
    attempts = directory / 'attempts.jsonl'
    if attempts.exists():
        for line in attempts.read_text().splitlines():
            try:
                used_indexes.append(json.loads(line)['index'])
            except (ValueError, KeyError):
                continue
    index = max(used_indexes, default=-1) + 1
    map_name = config[split + '_map']
    collector = VehicleDataCollector(host=config['host'], port=config['port'], tm_port=config['tm_port'],
        map_name=map_name, width=config['width'], height=config['height'], timeout=config['timeout'],
        warmup_frames=config['warmup_frames'], num_npcs=config['num_npcs'],
        traffic_cache_dir=str(root / 'traffic_manager_cache'))
    started = time.monotonic()
    try:
        while len(manifest['samples']) < stop_at:
            if shutil.disk_usage(root).free < config['min_free_disk_gib'] * 1024**3:
                raise RuntimeError('Disk space guard reached; resume after providing more storage')
            rig, rig_metadata = sample_rig(config, split, index)
            sample_id = f'{split}-{index:07d}'
            if rig_metadata['rejected_empty_proposals']:
                record_attempt(directory, dict(index=index, sample_id=sample_id, status='rejected_empty_rig', **rig_metadata))
            for attempt in range(config['max_attempts_per_sample']):
                scene_components = [config['scene_seed'], int(split == 'val'), index, attempt]
                scene_seed = int(np.random.SeedSequence(scene_components).generate_state(1)[0])
                record = dict(index=index, sample_id=sample_id, attempt=attempt, scene_seed=scene_seed)
                try:
                    captured = collector.capture(rig.tolist(), scene_seed, index)
                    metadata = captured.pop('metadata', {})
                    metadata['cleanup'] = captured.pop('cleanup')
                    metadata.update(rig_metadata, scene_seed_components=scene_components,
                                    reconstruction='DISeR bounded uniform actions, conditioned nonempty')
                    arrays = {name: np.asarray(value) for name, value in captured.items()}
                    arrays.update(bev=vehicle_boxes_to_bev(arrays['vehicle_boxes_ego_carla']),
                        sample_id=np.asarray(sample_id), sample_index=np.asarray(index), split=np.asarray(split),
                        config_sha256=np.asarray(config_hash), metadata_json=np.asarray(json.dumps(metadata)))
                    validate_sample(arrays)
                    path = directory / 'samples' / f'{sample_id}.npz'
                    # Admission includes reading the exact persisted arrays back from disk.
                    saved = save_sample(path, arrays)
                    manifest['samples'].append(entry_for(path, saved))
                    record_attempt(directory, dict(record, status='accepted', camera_count=len(rig)))
                    break
                except Exception as error:
                    record_attempt(directory, dict(record, status='failed', error=repr(error)))
                    print(json.dumps(dict(record, status='failed', error=str(error))), flush=True)
                    if (isinstance(error, (OSError, ValueError))
                            or not collector.last_cleanup.get('completed', False)):
                        raise  # contract/geometry failures require review before more collection
            else:
                raise RuntimeError(f'{sample_id} failed all capture attempts; collection stopped for review')
            index += 1
            count = len(manifest['samples'])
            if count % config['manifest_every'] == 0:
                manifest['elapsed_this_run_seconds'] = time.monotonic() - started
                manifest['resources'] = resources_snapshot(root)
                write_json(directory / 'manifest.json', manifest)
                print(json.dumps(dict(split=split, accepted=count, target=target,
                    elapsed_seconds=round(time.monotonic()-started, 1),
                    resources=manifest['resources'])), flush=True)
    finally:
        cleanup = collector.close()
        manifest.update(status='complete' if len(manifest['samples']) == target else 'collecting',
                        elapsed_this_run_seconds=time.monotonic()-started,
                        resources=resources_snapshot(root))
        write_json(directory / 'manifest.json', manifest)
        with (directory / 'cleanup.jsonl').open('a') as log:
            log.write(json.dumps(cleanup, default=str) + '\n')
        if not cleanup.get('completed', False):
            raise RuntimeError(f'Collector cleanup/restoration failed: {cleanup}')
    print(json.dumps(dict(split=split, accepted=len(manifest['samples']),
                          new_samples=len(manifest['samples'])-start_count, status=manifest['status'])), flush=True)


def verify_split(root, split, config_hash=None):
    """Verify every file's checksum, shapes, frame association and BEV reconstruction."""
    directory = root / split
    manifest = load_carla_manifest(directory / 'manifest.json')
    if manifest['split'] != split or (config_hash is not None and manifest['config_sha256'] != config_hash):
        raise ValueError('Manifest configuration or split differs from the requested verification')
    counts = Counter()
    positive_cells = []
    for entry in manifest['samples']:
        path = directory / entry['path']
        if checksum(path) != entry['sha256']:
            raise ValueError(f'Checksum mismatch: {path}')
        arrays = read_sample(path)
        if str(arrays['split']) != split or str(arrays['sample_id']) != entry['sample_id']:
            raise ValueError('Sample identity/partition mismatch')
        if (str(arrays['config_sha256']) != manifest['config_sha256']
                or int(arrays['sample_index']) != entry['index']
                or arrays['image'].shape[0] != entry['camera_count']
                or int(arrays['snapshot_frame']) != entry['snapshot_frame']):
            raise ValueError('Sample provenance differs from its manifest entry')
        counts[entry['camera_count']] += 1
        positive_cells.append(int(arrays['bev'].sum()))
    sample_count = len(manifest['samples'])
    report = dict(status='passed', split=split, samples=sample_count, target=manifest['target_samples'],
        complete=sample_count == manifest['target_samples'], camera_count_histogram=dict(counts),
        empty_vehicle_masks=sum(value == 0 for value in positive_cells))
    write_json(directory / 'verification.json', report)
    print(json.dumps(report), flush=True)
    return report


def check_model(root, split):
    """Exercise the original CVT module and focal loss without training a model."""
    import torch
    from hydra import compose, initialize_config_dir
    from cross_view_transformer.common import setup_experiment

    os.environ['DISER_DATA_ROOT'] = str(root)
    os.environ['DISER_TRAIN_OUT'] = str(root / 'unused-training-output')
    config_dir = PROJECT / 'av_rig_design/cross_view_transformers/config'
    with initialize_config_dir(config_dir=str(config_dir)):
        cfg = compose(config_name='config', overrides=[
            '+experiment=cvt_carla_pretrain', 'data.require_complete=false', 'loader.num_workers=0'])
    torch.manual_seed(cfg.experiment.seed)
    model, data, _ = setup_experiment(cfg)
    model.eval()
    dataset = data.get_split(split, loader=False)
    checks = []
    for count in sorted({entry['camera_count'] for entry in dataset.samples}):
        index = next(i for i, entry in enumerate(dataset.samples) if entry['camera_count'] == count)
        batch = {key: value.unsqueeze(0) for key, value in dataset[index].items()}
        inputs = {key: batch[key] for key in ('image', 'intrinsics', 'extrinsics')}
        with torch.no_grad():
            prediction = model(inputs)
            loss, _ = model.loss_func(prediction, batch)
        if not prediction['bev'].isfinite().all() or not loss.isfinite():
            raise ValueError('Nonfinite CVT output/loss')
        checks.append(dict(camera_count=count, sample_id=dataset.samples[index]['sample_id'],
                           input_shape=list(inputs['image'].shape), loss=float(loss)))
    report = dict(status='passed', scope='Disposable CVT forward and original focal loss; no training', checks=checks)
    write_json(root / split / 'model-check.json', report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val'), default='train')
    parser.add_argument('--limit', type=int, help='Stop after this many valid samples, including existing ones')
    parser.add_argument('--verify', action='store_true', help='Check saved samples without CARLA')
    parser.add_argument('--check-model', action='store_true', help='With --verify, check CVT forward/loss without training')
    parser.add_argument('--source', type=Path, help='Complete dataset to reference when creating an offline training subset')
    parser.add_argument('--subset-size', type=int, help='Create this many camera-count-stratified training samples')
    parser.add_argument('--seed', type=int, help='Subset-selection seed (default: 20261115); capture seeds stay in the config')
    args = parser.parse_args()
    if args.check_model and not args.verify:
        parser.error('--check-model requires --verify')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.verify and args.limit is not None:
        parser.error('--limit does not apply to verification')
    if (args.source is None) != (args.subset_size is None):
        parser.error('--source and --subset-size must be supplied together')
    if args.source is not None and (args.verify or args.limit is not None or args.split != 'train'):
        parser.error('Subset creation cannot be combined with --verify, --limit or --split val')
    if args.seed is not None and args.source is None:
        parser.error('--seed applies only to offline subset selection')
    config = yaml.safe_load(args.config.read_text())
    if config['camera_count_distribution'] != 'conditioned_binomial_6_half':
        raise ValueError('Unsupported camera-count distribution')
    if config['scene_distribution'] != 'original_waypoints_1m':
        raise ValueError('Unsupported scene distribution')
    if (config['width'], config['height']) != (400, 224):
        raise ValueError('This reproduction uses width400,height224')
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = args.output.resolve()
    if args.source is not None:
        create_training_subset(config, args.source, root, args.subset_size,
                               20261115 if args.seed is None else args.seed)
        return
    if args.verify:
        verify_split(root, args.split, config_hash)
        if args.check_model:
            check_model(root, args.split)
        return
    if (root / 'selection_config.json').exists():
        raise ValueError('Derived subsets are read-only capture references; live collection/resumption is forbidden')
    root.mkdir(parents=True, exist_ok=True)
    with collection_lock(root):
        config_path = root / 'generation_config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError('Output already belongs to a different generation configuration')
        if not config_path.exists():
            write_json(config_path, config)
            shutil.copyfile(args.config, root / 'generation_config.yaml')
        collect_split(config, root, args.split, args.limit, config_hash)


if __name__ == '__main__':
    main()
