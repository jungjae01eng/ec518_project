"""Collect, resume and verify map-separated EC518 three-task scene/rig samples."""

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
import signal
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from time import monotonic, sleep

import numpy as np
from PIL import Image

from av_rig_design.data_collection.capture import (capture_dataset_sample, dataset_catalog,
                                                visibility_any, source_inventory)
from av_rig_design.simulation.labels import (build_lane_bev, dataset_signal_visibility, lane_coverage, load_dataset_plan,
                                 validate_dataset_sample)


SOURCE = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'val', 'test')


def write_json(path, value):
    """Replace metadata atomically; immutable sample files are never replaced."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sample_rig(plan, split, index):
    """Use six released uniform actions conditioned on at least one placement."""
    components = [plan['rig_seed'], SPLITS.index(split), index]
    rng = np.random.default_rng(np.random.SeedSequence(components))
    rejected = 0
    while True:
        actions = rng.uniform(-1., 1., (6, 7))
        keep = actions[:, 0] > 0.
        if keep.any():
            break
        rejected += 1
    bounds = np.array([plan['camera']['bounds'][key] for key in ('x', 'y', 'z', 'pitch', 'yaw', 'fov')])
    rig = bounds[:, 0] + (actions[keep, 1:] + 1) * .5 * np.diff(bounds, axis=1)[:, 0]
    return rig, dict(rig_seed_components=components, proposal_actions=actions.tolist(),
                     rejected_empty_proposals=rejected)


def sample_scene(plan, catalog, split, index):
    """Keep scene seeds unique and phases/counts independent of rig sampling."""
    if index >= plan['scene_seed_stride']:
        raise ValueError('Sample index exceeds the predeclared disjoint scene-seed range')
    scene_seed = plan['scene_seed'] + SPLITS.index(split) * plan['scene_seed_stride'] + index
    rng = np.random.default_rng(scene_seed)
    # Each block contains nine controlled samples (three per phase) and one absent.
    required = index % 10 != 9
    pool = [item for item in catalog['approaches'] if item['status'] == ('unique' if required else 'absent')]
    approach = pool[int(rng.integers(len(pool)))]
    phase_rng = np.random.default_rng(np.random.SeedSequence([plan['phase_seed'], SPLITS.index(split), index // 10]))
    phases = phase_rng.permutation(3)
    phase = int(phases[index % 10 % 3]) if required else -1
    return approach, scene_seed, phase


def manifest_entry(path, arrays):
    metadata = json.loads(str(arrays['metadata_json']))
    return dict(sample_id=str(arrays['sample_id']), index=int(arrays['sample_index']),
                path='samples/' + path.name, sha256=checksum(path), split=str(arrays['split']),
                camera_count=len(arrays['image']), snapshot_frame=int(arrays['snapshot_frame']),
                scene_seed=metadata['scene_seed'], approach_id=metadata['approach_id'],
                junction_id=metadata['junction_id'], signal_state=int(arrays['signal_state']),
                signal_required=metadata['signal_presence'], lane_valid_cells=int(arrays['lane_valid'].sum()))


def read_sample(path):
    with np.load(path, allow_pickle=False) as source:
        arrays = dict(source)
    validate_dataset_sample(arrays)
    return arrays


def check_provenance(arrays, manifest, root=None):
    """A recovered payload retains its original pilot/review/catalog designation."""
    metadata = json.loads(str(arrays['metadata_json']))
    if (str(arrays['split']) != manifest['split']
            or str(arrays['config_sha256']) != manifest['config_sha256']
            or metadata.get('task') != 'ec518_multitask' or metadata.get('data_format_version') != 2
            or metadata.get('pilot') is not manifest['pilot']
            or metadata.get('catalog_sha256') != manifest['catalog_sha256']
            or metadata.get('lane_review_sha256') != manifest['lane_review_sha256']
            or metadata.get('vehicle_label_scope') != manifest.get('vehicle_label_scope')
            or metadata.get('rejected', False) or metadata.get('reference_only', False)):
        raise ValueError('Sample payload has different partition, catalog, pilot or lane-review provenance')
    from av_rig_design.data_collection.lane_amendment import verify_review_binding
    verify_review_binding(root, arrays, metadata)


def validate_sample_identity(arrays, plan, split, catalog, filename=None):
    """A durable row must belong to its original deterministic scene/rig index."""
    saved_index = np.asarray(arrays['sample_index'])
    if saved_index.shape != () or not np.issubdtype(saved_index.dtype, np.integer):
        raise ValueError('Sample index must be one integer')
    index = int(saved_index)
    expected_id = f'{split}-{index:07d}'
    metadata = json.loads(str(arrays['metadata_json']))
    if (index < 0 or index >= plan['splits'][split]['target_samples']
            or str(arrays['sample_id']) != expected_id or str(arrays['split']) != split
            or (filename is not None and Path(filename).name != expected_id + '.npz')):
        raise ValueError('Sample ID, index, partition or filename disagree')
    approach, seed, phase = sample_scene(plan, catalog, split, index)
    rig, _ = sample_rig(plan, split, index)
    if (metadata['scene_seed'] != seed or metadata['approach_id'] != approach['approach_id']
            or int(arrays['signal_state']) != phase
            or not np.array_equal(arrays['rig_configuration'], rig)):
        raise ValueError('Sample does not match its scheduled scene, phase or camera rig')
    return index


@contextmanager
def writer_lease(root, inherited_fd=None):
    """One dataset writer; the worker retains the same lease if its manager dies."""
    lock_path = root / '.collection.lock'
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600) if inherited_fd is None else inherited_fd
    try:
        actual, expected = os.fstat(descriptor), lock_path.stat()
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError('Inherited writer lease belongs to another file')
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another collector holds this dataset writer lease') from error
        yield descriptor
    finally:
        # Closing a duplicate keeps the shared open-file-description lease alive.
        os.close(descriptor)


def atomic_sample_commit(temporary, final):
    """Publish an fsynced same-filesystem NPZ without replacing an existing row."""
    os.link(temporary, final)
    directory_fd = os.open(final.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    temporary.unlink()


def open_manifest(root, plan, split, catalog, pilot, review_hash):
    """Check admitted files and recover complete NPZ files left before a manifest save."""
    directory = root / split
    (directory / 'samples').mkdir(parents=True, exist_ok=True)
    path = directory / 'manifest.json'
    expected = dict(format_version=2, task='ec518_multitask', split=split,
        config_sha256=content_hash(plan), catalog_sha256=content_hash(catalog),
        vehicle_label_scope=plan['vehicle_label_scope'],
        target_samples=plan['splits'][split]['target_samples'], pilot=pilot, lane_review_sha256=review_hash)
    manifest = json.loads(path.read_text()) if path.exists() else dict(expected, status='collecting', samples=[])
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError('Existing manifest has different generation settings, catalog or review')
    entries = {entry['sample_id']: entry for entry in manifest['samples']}
    if len(entries) != len(manifest['samples']):
        raise ValueError('Duplicate sample ID in manifest')
    for entry in entries.values():
        if type(entry['index']) is not int or entry['sample_id'] != f"{split}-{entry['index']:07d}":
            raise ValueError('Manifest sample ID does not match its integer index')
        sample = directory / entry['path']
        if entry['path'] != 'samples/' + entry['sample_id'] + '.npz':
            raise ValueError('Manifest sample path differs from its ID')
        if not sample.is_file() or checksum(sample) != entry['sha256']:
            raise ValueError(f'Missing or changed admitted sample: {sample}')
        with np.load(sample, allow_pickle=False) as payload:
            check_provenance(payload, manifest, root)
            index = validate_sample_identity(payload, plan, split, catalog, sample.name)
            if index != entry['index'] or str(payload['sample_id']) != entry['sample_id']:
                raise ValueError('Manifest and payload identities disagree')
            metadata = json.loads(str(payload['metadata_json']))
            expected_fields = dict(split=split, camera_count=len(payload['rig_configuration']),
                snapshot_frame=int(payload['snapshot_frame']), scene_seed=metadata['scene_seed'],
                approach_id=metadata['approach_id'], junction_id=metadata['junction_id'],
                signal_state=int(payload['signal_state']), signal_required=metadata['signal_presence'],
                lane_valid_cells=int(payload['lane_valid'].sum()))
            if any(entry.get(key) != value for key, value in expected_fields.items()):
                raise ValueError('Manifest summary differs from its saved sample')
    paths = {entry['path'] for entry in entries.values()}
    adopted = []
    for sample in sorted((directory / 'samples').glob('*.npz')):
        if 'samples/' + sample.name in paths:
            continue
        arrays = read_sample(sample)
        check_provenance(arrays, manifest, root)
        validate_sample_identity(arrays, plan, split, catalog, sample.name)
        coverage = lane_coverage(arrays['lane_bev'], arrays['lane_valid'])
        metadata = json.loads(str(arrays['metadata_json']))
        if metadata.get('lane_coverage') != coverage or (
                (not pilot or review_hash is not None) and not coverage['passes']):
            raise ValueError('Recovered orphan fails the existing lane coverage admission rule')
        entry = manifest_entry(sample, arrays)
        if entry['sample_id'] in entries:
            raise ValueError('Duplicate orphan sample identity')
        entries[entry['sample_id']] = entry
        adopted.append(entry['sample_id'])
    manifest['samples'] = sorted(entries.values(), key=lambda entry: entry['index'])
    if [entry['index'] for entry in manifest['samples']] != list(range(len(entries))):
        raise ValueError('Manifest must contain one contiguous prefix without duplicate indices')
    manifest['status'] = 'complete' if len(entries) == manifest['target_samples'] else 'collecting'
    write_json(path, manifest)
    if adopted:
        with (directory / 'recovery-events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
                event='validated_orphans_adopted', sample_ids=adopted,
                event_only_not_original_capture_acceptance=True)) + '\n')
    return manifest


def preview(directory, arrays, teacher_rgb):
    """Save inspection images; these are examples, never prediction inputs."""
    directory.mkdir(parents=True, exist_ok=False)
    for index, image in enumerate(arrays['image']):
        Image.fromarray(image.transpose(1, 2, 0)).save(directory / f'camera_{index}.png')
    for key in ('bev', 'lane_bev', 'lane_valid'):
        Image.fromarray(arrays[key][0].astype(np.uint8) * 255).save(directory / (key + '.png'))
    overlay = teacher_rgb.copy()
    roadline = json.loads(str(arrays['metadata_json']))['roadline_tag']
    overlay[arrays['teacher_semantic_ids'] == roadline] = [255, 0, 255]
    Image.fromarray(teacher_rgb).save(directory / 'teacher_rgb.png')
    Image.fromarray(overlay).save(directory / 'teacher_roadlines_overlay.png')
    write_json(directory / 'metadata.json', json.loads(str(arrays['metadata_json'])))


def lane_review_masks(review_path, catalog):
    """Require per-approach reviewed negatives; an unreviewed pilot uses unknowns."""
    if review_path is None:
        return {}, None
    review = json.loads(review_path.read_text())
    if (review.get('status') != 'passed_scoped_lane_geometry_review'
            or review.get('catalog_sha256') != content_hash(catalog)
            or review.get('map_fingerprint') != catalog['map_fingerprint']):
        raise ValueError('Lane review does not approve this frozen map/approach catalog')
    masks = {}
    for approach in catalog['approaches']:
        entry = review['approaches'][approach['approach_id']]
        path = review_path.parent / entry['path']
        if checksum(path) != entry['sha256']:
            raise ValueError('Reviewed lane validity mask changed')
        mask = np.load(path, allow_pickle=False)
        if mask.shape != (200, 200) or mask.dtype != bool:
            raise ValueError('Reviewed negative mask must be bool [200,200]')
        if not mask.any():
            raise ValueError('Every selected anchor requires a nonempty reviewed negative ROI')
        if int(mask.sum()) < 2000:
            raise ValueError('Reviewed negative ROI is below the declared 2000-cell floor')
        masks[approach['approach_id']] = mask
    return masks, checksum(review_path)


def replay_saved_lane(arrays, metadata, reviewed_mask):
    """Reproject a source frame with its recorded or specifically approved review."""
    teacher = dict(semantic=arrays['teacher_semantic_ids'], depth_m=arrays['teacher_depth_m'],
        intrinsics=arrays['teacher_intrinsics'], sensor_to_world=arrays['teacher_sensor_to_world'],
        lane_negative_valid=reviewed_mask, roadline_tag=metadata['roadline_tag'],
        ground_z=metadata['teacher_ground_z'], depth_convention=metadata['teacher_depth_convention'],
        max_ground_error_m=metadata['max_ground_error_m'])
    teacher.update({key: int(arrays['teacher_frame']) for key in ('frame', 'rgb_frame', 'semantic_frame', 'depth_frame')})
    lane, valid, evidence = build_lane_bev(teacher, arrays['ego_world_pose_carla'],
        dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.))
    return lane[0], valid[0], evidence


def verify_sample(root, manifest, entry, *, path=None):
    """Run the native per-sample checks on an admitted or staged file."""
    split = manifest['split']
    path = root / split / entry['path'] if path is None else path
    if checksum(path) != entry['sha256']:
        raise ValueError(f'Changed file: {path}')
    arrays = read_sample(path)
    check_provenance(arrays, manifest, root)
    metadata = json.loads(str(arrays['metadata_json']))
    count = len(arrays['image'])
    for key in ('semantic_frame_ids', 'depth_frame_ids'):
        if arrays[key].shape != (count,) or not (arrays[key] == arrays['snapshot_frame']).all():
            raise ValueError('Saved rig annotation frames differ from the capture')
    if (arrays['camera_semantic_ids'].shape != (count, 224, 400)
            or arrays['camera_semantic_ids'].dtype != np.uint8
            or arrays['camera_depth_m'].shape != (count, 224, 400)
            or arrays['camera_depth_m'].dtype != np.float32
            or not np.isfinite(arrays['camera_depth_m']).all()):
        raise ValueError('Invalid saved rig semantic/depth annotations')
    views = [dataset_signal_visibility(metadata['governing_signal_boxes_world_carla'], K, E,
                arrays['ego_world_pose_carla'], semantic, depth, metadata['traffic_light_semantic_tag'],
                signal_present=metadata['signal_presence']) for K, E, semantic, depth in
             zip(arrays['intrinsics'], arrays['extrinsics'], arrays['camera_semantic_ids'], arrays['camera_depth_m'])]
    for saved, reproduced in zip(metadata['signal_visibility'], views):
        if any(saved.get(key) != reproduced.get(key) for key in
               ('visible', 'in_fov', 'reason', 'projection_valid', 'visibility_valid')):
            raise ValueError('Saved signal visibility does not reproduce from semantics/depth/calibration')
    if (metadata['signal_visible'] is not visibility_any([view['visible'] for view in views])
            or metadata['signal_any_in_fov'] is not visibility_any([view['in_fov'] for view in views])):
        raise ValueError('Rig visibility summary discarded unknown-view evidence')
    if (str(arrays['sample_id']) != entry['sample_id'] or str(arrays['split']) != split
            or str(arrays['config_sha256']) != manifest['config_sha256']
            or int(arrays['sample_index']) != entry['index'] or metadata['scene_seed'] != entry['scene_seed']):
        raise ValueError('Sample identity differs from its manifest')
    lane, valid, _ = replay_saved_lane(arrays, metadata, arrays['teacher_negative_valid'])
    if not np.array_equal(lane, arrays['lane_bev']) or not np.array_equal(valid, arrays['lane_valid']):
        raise ValueError('Saved lane target does not reproduce from annotation source')
    coverage = lane_coverage(arrays['lane_bev'], arrays['lane_valid'])
    if metadata.get('lane_coverage') != coverage:
        raise ValueError('Saved lane coverage statistics differ from the masks')
    if (not manifest['pilot'] or manifest['lane_review_sha256'] is not None) and not coverage['passes']:
        raise ValueError('Reviewed bulk sample fails the declared actual-frame lane coverage floor')
    return count, int(arrays['signal_state'])


def verify_split(root, split):
    """Reproduce saved targets and provenance without simulator/model execution."""
    directory = root / split
    manifest = json.loads((directory / 'manifest.json').read_text())
    ids, scene_seeds, counts, phases = set(), set(), Counter(), Counter()
    for entry in manifest['samples']:
        count, phase = verify_sample(root, manifest, entry)
        if entry['sample_id'] in ids or entry['scene_seed'] in scene_seeds:
            raise ValueError('Duplicate sample ID or scene seed')
        ids.add(entry['sample_id'])
        scene_seeds.add(entry['scene_seed'])
        counts[count] += 1
        phases[phase] += 1
    report = dict(status='passed', split=split, samples=len(ids), target=manifest['target_samples'],
        complete=len(ids) == manifest['target_samples'], camera_count_histogram=dict(counts),
        signal_state_histogram=dict(phases), pilot=manifest['pilot'], lane_review_sha256=manifest['lane_review_sha256'])
    write_json(directory / 'verification.json', report)
    return report


def collect(plan, root, split, catalog, client, limit, pilot, review_path, run_provenance=None, progress_path=None):
    """Persist one complete scene/rig at a time; interruptions keep admitted files."""
    masks, review_hash = lane_review_masks(review_path, catalog)
    if not pilot and not masks:
        raise ValueError('Bulk collection requires a scoped per-approach lane review; use --pilot first')
    target = plan['splits'][split]['target_samples']
    stop = min(target, limit if limit is not None else target)
    if pilot and (limit is None or limit > 200):
        raise ValueError('An unreviewed pilot requires an explicit --limit of at most 200')
    manifest = open_manifest(root, plan, split, catalog, pilot, review_hash)
    directory = root / split
    if len(manifest['samples']) >= stop:
        return dict(status='already_collected', split=split, samples=len(manifest['samples']))
    indexes = [entry['index'] for entry in manifest['samples']]
    attempts_path = directory / 'attempts.jsonl'
    # A failed, unadmitted index is retried unchanged; phase quotas remain exact.
    index = max(indexes, default=-1) + 1
    started = monotonic()
    try:
        while len(manifest['samples']) < stop:
            if shutil.disk_usage(root).free < plan['min_free_disk_gib'] * 1024**3:
                raise RuntimeError('Free disk space guard reached')
            approach, scene_seed, phase = sample_scene(plan, catalog, split, index)
            rig, rig_metadata = sample_rig(plan, split, index)
            sample_id = f'{split}-{index:07d}'
            record = dict(index=index, sample_id=sample_id, scene_seed=scene_seed,
                          approach_id=approach['approach_id'], signal_state=phase, cleanup={}, stage='capture')
            if progress_path is not None:
                write_json(progress_path, dict(status='capturing', stage='capture', utc=datetime.now(timezone.utc).isoformat(),
                    index=index, scene_seed=scene_seed, signal_state=phase, approach_id=approach['approach_id'],
                    rig_configuration=rig.tolist(), admitted=len(manifest['samples'])))
            try:
                arrays = capture_dataset_sample(client, plan, catalog, approach, rig.tolist(), scene_seed, phase,
                    lane_negative_valid=masks.get(approach['approach_id']), cleanup_record=record['cleanup'])
                record['stage'] = 'labels'
                teacher_rgb = arrays.pop('teacher_rgb')
                metadata = arrays.pop('metadata')
                metadata.update(rig_metadata, split=split, sample_id=sample_id,
                    task='ec518_multitask', data_format_version=2,
                    lane_status='reviewed_scoped' if review_hash is not None else 'candidate_unverified',
                    run_provenance=run_provenance,
                    catalog_sha256=content_hash(catalog), pilot=pilot, lane_review_sha256=review_hash,
                    sampling='Static EC518 scenes; nonempty DISeR Experiment B random rigs; not authors data')
                arrays.update(sample_id=np.array(sample_id), sample_index=np.array(index), split=np.array(split),
                    config_sha256=np.array(content_hash(plan)), metadata_json=np.array(json.dumps(metadata, allow_nan=False)))
                validate_dataset_sample(arrays)
                if (not pilot or review_hash is not None) and not metadata['lane_coverage']['passes']:
                    rejected = root / 'rejected' / f"{sample_id}-frame-{int(arrays['snapshot_frame'])}"
                    rejected.mkdir(parents=True, exist_ok=False)
                    metadata.update(rejected=True, rejection_reason='lane_coverage_below_floor')
                    arrays['metadata_json'] = np.array(json.dumps(metadata, allow_nan=False))
                    with (rejected / 'capture.npz').open('xb') as stream:
                        np.savez_compressed(stream, **arrays)
                    preview(rejected / 'preview', arrays, teacher_rgb)
                    record.update(status='rejected', reason='lane_coverage_below_floor',
                                  coverage=metadata['lane_coverage'], rejected_path=str(rejected))
                    raise ValueError('Actual-frame lane coverage fails the declared bulk floor: '
                                     + json.dumps(metadata['lane_coverage']))
                save_started = monotonic()
                record['stage'] = 'save'
                path = directory / 'samples' / f'{sample_id}.npz'
                if path.exists():
                    raise FileExistsError(f'Refusing to replace {path}')
                with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, prefix=path.name + '.',
                                                  suffix='.tmp', delete=False) as stream:
                    temporary = Path(stream.name)
                    np.savez_compressed(stream, **arrays)
                    stream.flush()
                    os.fsync(stream.fileno())
                atomic_sample_commit(temporary, path)
                saved = read_sample(path)
                manifest['samples'].append(manifest_entry(path, saved))
                record.update(status='accepted', camera_count=len(rig), rejected_empty_proposals=rig_metadata['rejected_empty_proposals'])
                record['timing_seconds'] = dict(metadata.get('timing_seconds', {}), save_and_reload=monotonic()-save_started)
                preview_started = monotonic()
                record['stage'] = 'preview'
                if pilot or index % plan['preview_every'] == 0:
                    preview(root / 'previews' / sample_id, saved, teacher_rgb)
                record['timing_seconds']['previews'] = monotonic()-preview_started
                record['stage'] = 'admitted'
            except BaseException as error:
                record.setdefault('status', 'failed')
                record.update(error=repr(error), error_type=type(error).__name__, error_stage=record['stage'])
                record['fatal_for_recovery'] = worker_failure_is_fatal(record)
                raise
            finally:
                with attempts_path.open('a') as log:
                    log.write(json.dumps(record, allow_nan=False) + '\n')
                if progress_path is not None:
                    write_json(progress_path, dict(record, admitted=len(manifest['samples'])))
            index += 1
            if len(manifest['samples']) % plan['manifest_every'] == 0:
                write_json(directory / 'manifest.json', manifest)
                print(json.dumps(dict(split=split, accepted=len(manifest['samples']), target=stop,
                    seconds=monotonic()-started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), flush=True)
    finally:
        memory = {line.split(':')[0]: int(line.split()[1])
                  for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
        manifest.update(status='complete' if len(manifest['samples']) == target else 'collecting',
            elapsed_this_run_seconds=monotonic()-started,
            resources=dict(peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           available_ram_gib=memory['MemAvailable'] / 1024**2,
                           free_disk_gib=shutil.disk_usage(root).free / 1024**3))
        write_json(directory / 'manifest.json', manifest)
    return dict(status=manifest['status'], split=split, samples=len(manifest['samples']))


def worker_failure_is_fatal(status):
    """A native death never excuses a known label, provenance, disk or cleanup defect."""
    if status.get('fatal_for_recovery') or status.get('status') == 'rejected' or status.get('reason'):
        return True
    if not status.get('error'):
        return False  # A killed capture worker may not have produced a Python exception.
    primary = status.get('cleanup', {}).get('primary_error') or status['error']
    if primary.startswith('KeyboardInterrupt('):
        return False  # The manager can interrupt a scan/save after native death as well.
    if status.get('error_stage', status.get('stage')) != 'capture':
        return True
    # These are operational interruptions only when an owned native death is observed.
    return not (primary.startswith("TimeoutError('No RGB callback for simulation frame ")
                or (primary.startswith('RuntimeError(') and 'time-out of ' in primary
                    and 'while waiting for the simulator' in primary))


def record_native_failure(state, index, max_retries=2, controlled=False):
    """Persisted budgets allow initial attempt plus retries; five deaths stop a policy."""
    state['total_native_failures'] += 1
    if index is not None:
        key = str(index)
        state['per_index'][key] = state['per_index'].get(key, 0) + 1
    state['controlled_terminations'] += int(controlled)
    return (index is None or state['per_index'][str(index)] <= max_retries) and state['total_native_failures'] < 5


def process_identity(pid):
    """Linux start ticks distinguish an owned process from a recycled PID."""
    try:
        text = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        status = dict(line.split(':', 1) for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line)
        return dict(pid=pid, start_ticks=int(text[19]), state=text[0],
            rss_kib=int(status.get('VmRSS', '0 kB').split()[0]),
            peak_rss_kib=int(status.get('VmHWM', '0 kB').split()[0]), threads=int(status['Threads']))
    except (FileNotFoundError, ProcessLookupError):
        return None


def native_process_failed(process, episode, *, starting=False):
    """Distinguish an owned native crash from loss of its optional GDB supervisor."""
    identity_path = episode / 'native-start.json'
    if not identity_path.exists():
        if starting and process.poll() is None:
            return False  # GDB may still be loading symbols before starting its inferior.
        raise RuntimeError('Native identity is missing; automatic retry prohibited')
    native = json.loads(identity_path.read_text())
    if not native or 'pid' not in native or 'start_ticks' not in native:
        raise RuntimeError('Native identity is incomplete; automatic retry prohibited')
    stop_path = episode / 'native-stop.json'
    if stop_path.exists():
        stopped = json.loads(stop_path.read_text())
        if stopped.get('signal') == 'SIGSEGV' and not stopped.get('owned_stop_requested'):
            return True  # GDB has stopped the actual fault before UE4's crash handler.
        raise RuntimeError('Planned or non-crash debugger stop; automatic retry prohibited')
    actual = process_identity(native['pid'])
    if actual is None or actual['start_ticks'] != native['start_ticks'] or actual['state'] == 'Z':
        return True
    if process.poll() is not None:
        raise RuntimeError('Debugger exited while its owned native remains alive; automatic retry prohibited')
    return False


def stop_owned_process(process, grace=5.):
    """Join this Popen session before allowing any replacement world to start."""
    if process.poll() is None:
        try:
            if os.getpgid(process.pid) != process.pid:
                raise RuntimeError('Refusing to signal a process outside its owned session')
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
        except ProcessLookupError:
            process.wait(timeout=10)
    return process.returncode


def stop_owned_server(process, episode):
    """Also join/stop the known GDB inferior, which can use a separate process group."""
    native_path = episode / 'native-start.json'
    native = json.loads(native_path.read_text()) if native_path.exists() else None
    if not (episode / 'stop-request.json').exists():
        before = process_identity(native['pid']) if native is not None else None
        healthy = (before is not None and before['start_ticks'] == native['start_ticks']
                   and before['state'] not in ('T', 't', 'Z', 'X') and process.poll() is None
                   and not (episode / 'native-stop.json').exists())
        try:
            write_json(episode / 'stop-request.json', dict(utc=datetime.now(timezone.utc).isoformat(),
                reason='owned_server_teardown', native_identity_before_stop=before,
                native_healthy_before_stop=healthy))
        except OSError as error:
            print('Could not record owned shutdown request: ' + repr(error), file=sys.stderr)
    if native is not None:
        actual = process_identity(native['pid'])
        if actual is not None and actual['start_ticks'] == native['start_ticks'] and actual['state'] != 'Z':
            try:
                os.kill(native['pid'], signal.SIGTERM)
            except ProcessLookupError:
                pass
    try:
        process.wait(timeout=10.)
    except subprocess.TimeoutExpired:
        stop_owned_process(process)
    if native is not None:
        actual = process_identity(native['pid'])
        if actual is not None and actual['start_ticks'] == native['start_ticks'] and actual['state'] != 'Z':
            try:
                os.kill(native['pid'], signal.SIGKILL)
            except ProcessLookupError:
                pass
        deadline = monotonic() + 5.
        while monotonic() < deadline:
            actual = process_identity(native['pid'])
            if actual is None or actual['start_ticks'] != native['start_ticks'] or actual['state'] == 'Z':
                break
            sleep(.05)
        else:
            raise RuntimeError('Owned native did not terminate; replacement server prohibited')
    write_json(episode / 'server-exit.json', dict(returncode=process.returncode,
        native_identity_after=process_identity(native['pid']) if native is not None else None,
        utc=datetime.now(timezone.utc).isoformat()))


def managed_resources(root):
    """Passive telemetry; historical cgroup OOM counters are not crash attribution."""
    memory = {line.split(':')[0]: int(line.split()[1]) for line in
              Path('/proc/meminfo').read_text().splitlines() if ':' in line}
    relative = Path('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
    scope = Path('/sys/fs/cgroup') / relative
    cgroups = {}
    for directory in (scope, *scope.parents):
        if not str(directory).startswith('/sys/fs/cgroup'):
            break
        cgroups[str(directory)] = {name: (directory / name).read_text().strip() for name in
            ('memory.max', 'memory.current', 'memory.events', 'memory.swap.current')
            if (directory / name).is_file()}
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.free,utilization.gpu',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
    return dict(utc=datetime.now(timezone.utc).isoformat(), available_ram_kib=memory['MemAvailable'],
        swap_free_kib=memory['SwapFree'], free_disk_bytes=shutil.disk_usage(root).free,
        gpu_csv=gpu.stdout.strip(), cgroups=cgroups)


def start_owned_server(args, plan, episode):
    """Start the inspected CARLA launcher equivalent, optionally under installed GDB."""
    for port in range(plan['port'], plan['port'] + 3):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((plan['host'], port))  # Occupied/foreign ports fail before launch.
    for directory in Path('/proc').iterdir():
        if directory.name.isdigit():
            try:
                if (directory / 'comm').read_text().startswith('CarlaUE4'):
                    raise RuntimeError('Refusing to share CARLA resources with an existing native process')
            except (FileNotFoundError, ProcessLookupError):
                pass
    carla_root = args.managed_server.resolve()
    binary = carla_root / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
    if not binary.is_file():
        raise FileNotFoundError(binary)
    if resource.getrlimit(resource.RLIMIT_CORE)[0] != 0:
        raise RuntimeError('Launch with shell ulimit -c0; managed collection preserves the verified no-core policy')
    command = [str(binary), 'CarlaUE4', '-RenderOffScreen', '-quality-level=Low', '-ResX=320', '-ResY=180',
        '-nosound', '-unattended', '-stdout', '-FullStdOutLogOutput', f"-carla-rpc-port={plan['port']}"]
    if args.managed_gdb:
        # Stop before UE4's SIGSEGV handler and preserve bounded stacks, without downloads.
        commands = episode / 'gdb-commands.txt'
        commands.write_text('''set pagination off
set confirm off
set print thread-events off
set print frame-arguments none
set disable-randomization off
set startup-with-shell off
handle SIGPIPE nostop noprint pass
handle SIGTERM nostop print pass
handle SIGSEGV stop print nopass
python
import gdb,json,os,datetime
from pathlib import Path
OUT=Path(%r)
def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value))
    os.replace(temporary,path)
def continued(event):
    pid=int(gdb.selected_inferior().pid)
    path=OUT/'native-start.json'
    if pid and not path.exists():
        fields=Path('/proc/%%d/stat'%%pid).read_text().rsplit(')',1)[1].split()
        save(path,dict(pid=pid,start_ticks=int(fields[19]),utc=stamp()))
def stopped(event):
    save(OUT/'native-stop.json',dict(signal=getattr(event,'stop_signal',None),utc=stamp(),
        owned_stop_requested=(OUT/'stop-request.json').exists()))
gdb.events.cont.connect(continued)
gdb.events.stop.connect(stopped)
end
run
python
if int(gdb.selected_inferior().pid):
    for command in ('bt 25','thread apply all bt 25','info sharedlibrary'):
        try: gdb.execute(command)
        except gdb.error as error: print('STACK_COMMAND_ERROR',str(error))
    gdb.execute('kill')
end
quit
''' % str(episode))
        command = ['gdb', '-q', '-nx', '-nh', '-batch', '-iex', 'set auto-load off',
            '-iex', 'set debuginfod enabled off', '-iex', 'set index-cache enabled off',
            '-x', str(commands), '--args'] + command
    environment = dict(os.environ)
    environment.setdefault('VK_ICD_FILENAMES', '/usr/share/vulkan/icd.d/nvidia_icd.json')
    with (episode / 'native.log').open('x') as log:
        process = subprocess.Popen(command, cwd=carla_root, env=environment, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    try:
        identity = process_identity(process.pid)
        write_json(episode / 'launch.json', dict(command=command, process=identity,
            utc=datetime.now(timezone.utc).isoformat(), core_limit=resource.getrlimit(resource.RLIMIT_CORE)))
        if not args.managed_gdb:
            write_json(episode / 'native-start.json', identity)
        return process
    except BaseException:
        # A failed metadata write must not orphan a child before the caller owns it.
        try:
            stop_owned_server(process, episode)
        finally:
            stop_owned_process(process)
        raise


def managed_world_status(plan):
    """Observe a fresh asynchronous snapshot; this parent never advances a world."""
    import carla
    client = carla.Client(plan['host'], plan['port'])
    client.set_timeout(2.)
    world = client.get_world()
    world.wait_for_tick(2.)
    settings = world.get_settings()
    actors = [actor.id for actor in world.get_actors()
              if actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.'))]
    frozen = [actor.id for actor in world.get_actors().filter('traffic.traffic_light') if actor.is_frozen()]
    result = dict(world_episode_id=world.id, frame=world.get_snapshot().frame, task_actor_ids=actors,
        frozen_light_ids=frozen, synchronous_mode=settings.synchronous_mode,
        fixed_delta_seconds=settings.fixed_delta_seconds, map_name=world.get_map().name)
    if actors or frozen or settings.synchronous_mode or settings.fixed_delta_seconds is not None:
        raise RuntimeError('Managed world is not empty, asynchronous and restored: ' + json.dumps(result))
    return result


def initial_recovery_state(plan, split, catalog, review_hash, retries=2):
    """Bind a new policy to one split without resetting a saved policy's budget."""
    policy = dict(version=1, split=split, config_sha256=content_hash(plan),
        catalog_sha256=content_hash(catalog), lane_review_sha256=review_hash,
        retries_per_index=retries, maximum_native_failures=5)
    return dict(policy=policy, historical_events_excluded=True, total_native_failures=0,
                controlled_terminations=0, per_index={}, active_episode=None)


def managed_collect(args, plan, root, lease_fd, state_path=None):
    """Supervise isolated workers; native death never skips a scene index."""
    if args.pilot or args.catalog or args.approach_ids or not 1 <= args.managed_batch_size <= 500:
        raise ValueError('Managed bulk mode requires frozen reviewed catalogs and batch size1..500')
    if not 0 <= args.managed_retries <= 2:
        raise ValueError('Managed recovery allows at most two retries per unadmitted index')
    logs = args.managed_log_dir.resolve()
    logs.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((root / 'catalogs' / (args.split + '.json')).read_text())
    _, review_hash = lane_review_masks(args.review, catalog)
    if review_hash is None:
        raise ValueError('Managed collection requires reviewed lane masks')
    # Legacy callers retain the exact root state file; the full workflow isolates splits.
    state_path = root / 'managed-recovery-state.json' if state_path is None else Path(state_path)
    if root.resolve() not in state_path.resolve().parents:
        raise ValueError('Managed recovery state must remain inside its dataset')
    initial = initial_recovery_state(plan, args.split, catalog, review_hash, args.managed_retries)
    policy = initial['policy']
    state = json.loads(state_path.read_text()) if state_path.exists() else initial
    if state['policy'] != policy:
        raise ValueError('Managed recovery state has a different policy or dataset identity')
    if state.get('active_episode') is not None or state.get('blocked_reason'):
        raise RuntimeError('Prior managed episode is unclosed or fatal; inspect state before another launch')
    if state['total_native_failures'] >= 5:
        raise RuntimeError('Persistent native failure budget exhausted; inspect recovery evidence')
    write_json(state_path, state)
    stop = min(plan['splits'][args.split]['target_samples'], args.limit or plan['splits'][args.split]['target_samples'])
    server = worker = None
    episode = None
    interrupted = False

    def interrupt(signum, frame):
        raise KeyboardInterrupt('Managed collection interrupted')

    previous_handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        while True:
            manifest = open_manifest(root, plan, args.split, catalog, False, review_hash)
            index = len(manifest['samples'])
            if index >= stop:
                return dict(status=manifest['status'], samples=index, split=args.split)
            if state['per_index'].get(str(index), 0) > args.managed_retries:
                raise RuntimeError('Persistent retry budget exhausted for sample index ' + str(index))
            episode = logs / ('episode-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
            episode.mkdir(exist_ok=False)
            progress = episode / 'worker-status.json'
            write_json(episode / 'resources-before.json', managed_resources(root))
            # This intent survives a controller death before failure accounting.
            state['active_episode'] = dict(path=str(episode), initial_index=index,
                utc=datetime.now(timezone.utc).isoformat(), source_sha256=checksum(Path(__file__)))
            write_json(state_path, state)
            server = start_owned_server(args, plan, episode)
            state['active_episode']['supervisor_pid'] = server.pid
            write_json(state_path, state)
            native_died = False
            deadline = monotonic() + 120.
            while monotonic() < deadline:
                if native_process_failed(server, episode, starting=True):
                    native_died = True
                    break
                try:
                    write_json(episode / 'ready.json', managed_world_status(plan))
                    break
                except RuntimeError:
                    sleep(.25)
            else:
                raise TimeoutError('Owned CARLA did not become ready in120seconds')
            native_path = episode / 'native-start.json'
            if not native_path.exists():
                raise RuntimeError('CARLA has no recorded native identity; inspect launch or debugger failure')
            native = json.loads(native_path.read_text())
            observed = dict(index=index, stage='startup')
            worker_returncode = None
            if not native_died:
                batch_stop = min(index + args.managed_batch_size, stop)
                command = [sys.executable, '-B', '-u', '-m', 'av_rig_design.data_collection.collector', str(args.config.resolve()),
                    '--output', str(root), '--split', args.split, '--limit', str(batch_stop), '--load-map',
                    '--review', str(args.review.resolve()), '--managed-worker-fd', str(lease_fd),
                    '--managed-status', str(progress), '--managed-episode', str(episode)]
                write_json(episode / 'worker-command.json', dict(command=command, initial_index=index,
                    cumulative_limit=batch_stop, native=native, policy=policy))
                with (episode / 'worker.log').open('x') as log:
                    worker = subprocess.Popen(command, cwd=SOURCE.parent, stdout=log, stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(lease_fd,))
                last_progress, last_mtime, next_telemetry = monotonic(), None, monotonic()
                while worker.poll() is None:
                    if native_process_failed(server, episode):
                        native_died = True
                        stop_owned_process(worker)
                        break
                    mtime = progress.stat().st_mtime_ns if progress.exists() else None
                    if mtime != last_mtime:
                        last_mtime, last_progress = mtime, monotonic()
                    if monotonic() - last_progress > 300.:
                        raise TimeoutError('Live-server worker made no progress for300seconds; inspect logs before retry')
                    if monotonic() >= next_telemetry:
                        observation = managed_resources(root)
                        observation.update(native=process_identity(native['pid']), worker=process_identity(worker.pid))
                        with (episode / 'resources.jsonl').open('a') as stream:
                            stream.write(json.dumps(observation) + '\n')
                        next_telemetry = monotonic() + 10.
                    sleep(.25)
                worker_returncode = worker.wait()
                worker = None
                if progress.exists():
                    observed = json.loads(progress.read_text())
                native_died = native_died or native_process_failed(server, episode)
            fatal = worker_failure_is_fatal(observed)
            if not native_died and worker_returncode != 0:
                fatal = True
            write_json(episode / 'worker-exit.json', dict(returncode=worker_returncode,
                native_died=native_died, original_failed_attempt_may_be_absent=native_died, observed=observed))
            if not native_died:
                try:
                    write_json(episode / 'clean-close.json', managed_world_status(plan))
                except RuntimeError as error:
                    fatal = True
                    write_json(episode / 'clean-close.json', dict(restoration='UNVERIFIED', error=repr(error)))
            write_json(episode / 'resources-after.json', managed_resources(root))
            if native_died and args.managed_gdb and server.poll() is None:
                # Preserve completed bounded stacks before debugger teardown.
                try:
                    server.wait(timeout=30.)
                except subprocess.TimeoutExpired:
                    pass
            stop_owned_server(server, episode)
            server = None
            # Only a joined worker and closed native permit final-orphan adoption.
            recovered = open_manifest(root, plan, args.split, catalog, False, review_hash)
            next_index = len(recovered['samples'])
            observed_index = int(observed.get('index', index))
            failed_index = next_index if observed_index >= next_index else None
            allowed = False
            if native_died:
                allowed = record_native_failure(state, failed_index, args.managed_retries,
                    controlled=(episode / 'controlled-stop-request.json').exists())
                write_json(episode / 'recovery.json', dict(native=native, observed=observed,
                    observed_index=observed_index, recovered_next_index=next_index,
                    charged_unadmitted_index=failed_index, retry_allowed=allowed and not fatal,
                    restoration='UNVERIFIED: native died', state=state))
            if fatal:
                state['blocked_reason'] = dict(episode=str(episode), message='Scientific, I/O, provenance or live-server failure')
            state['active_episode'] = None
            write_json(state_path, state)
            if fatal:
                raise RuntimeError('Worker has a fatal failure; automatic retry prohibited. See ' + str(episode))
            if native_died and not allowed:
                raise RuntimeError('Native failure retry budget exhausted; collection remains partial')
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        # Cleanup ordering holds even when one process disappears during a signal.
        try:
            if worker is not None:
                stop_owned_process(worker, grace=150. if server is not None and server.poll() is None else 5.)
        finally:
            try:
                if server is not None:
                    clean_interruption = False
                    if server.poll() is None and not (episode / 'native-stop.json').exists() and not (episode / 'clean-close.json').exists():
                        try:
                            write_json(episode / 'interrupted-close.json', managed_world_status(plan))
                            clean_interruption = True
                        except RuntimeError as error:
                            write_json(episode / 'interrupted-close.json', dict(restoration='UNVERIFIED', error=repr(error)))
                    stop_owned_server(server, episode)
                    if interrupted and (episode / 'clean-close.json').exists():
                        close = json.loads((episode / 'clean-close.json').read_text())
                        result = json.loads((episode / 'worker-exit.json').read_text())
                        requested = json.loads((episode / 'stop-request.json').read_text())
                        native_stop = json.loads((episode / 'native-stop.json').read_text()) if (episode / 'native-stop.json').exists() else None
                        # A prior successful close remains evidence if interruption lands during teardown.
                        clean_interruption = (result['returncode'] == 0 and result['native_died'] is False
                            and not worker_failure_is_fatal(result['observed'])
                            and close.get('task_actor_ids') == [] and close.get('frozen_light_ids') == []
                            and close.get('synchronous_mode') is False and close.get('fixed_delta_seconds') is None
                            and 'fixed_delta_seconds' in close and requested.get('native_healthy_before_stop') is True
                            and (native_stop is None or native_stop.get('owned_stop_requested') is True))
                    if interrupted and clean_interruption:
                        requested = json.loads((episode / 'stop-request.json').read_text())
                        last_status = json.loads(progress.read_text()) if progress.exists() else {}
                        native_stop = json.loads((episode / 'native-stop.json').read_text()) if (episode / 'native-stop.json').exists() else None
                        clean_interruption = (requested.get('native_healthy_before_stop') is True
                            and not worker_failure_is_fatal(last_status)
                            and (native_stop is None or native_stop.get('owned_stop_requested') is True))
                    if interrupted and clean_interruption:
                        # Reconcile only this known closed run; never auto-adopt a prior unclean intent.
                        open_manifest(root, plan, args.split, catalog, False, review_hash)
                        state['active_episode'] = None
                        state['last_result'] = 'user_interruption_after_verified_cleanup'
                        write_json(state_path, state)
            finally:
                signal.signal(signal.SIGTERM, previous_handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, default='train')
    parser.add_argument('--catalog', action='store_true', help='Inventory approaches only; no actors or ticks')
    parser.add_argument('--approach-ids', nargs='+', help='Freeze a small explicit subset of inventoried approach IDs')
    parser.add_argument('--load-map', action='store_true', help='Load the declared map only in an empty asynchronous world')
    parser.add_argument('--validate-config', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--pilot', action='store_true', help='At most 200 records with unreviewed negatives masked')
    parser.add_argument('--review', type=Path, help='Frozen per-approach lane-negative review JSON')
    parser.add_argument('--managed-server', type=Path, help='Own CARLA installation and restart isolated collection batches')
    parser.add_argument('--managed-batch-size', type=int, default=500)
    parser.add_argument('--managed-retries', type=int, default=2)
    parser.add_argument('--managed-log-dir', type=Path)
    parser.add_argument('--managed-gdb', action='store_true', help='Record native SIGSEGV stacks using existing GDB/symbols')
    parser.add_argument('--managed-worker-fd', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--managed-status', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--managed-episode', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = load_dataset_plan(args.config)
    if args.validate_config:
        print(json.dumps(dict(status='valid_offline_dataset_plan', live_verified=False)))
        return
    if args.verify:
        print(json.dumps(verify_split(args.output.resolve(), args.split)))
        return
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.managed_server and args.managed_log_dir is None:
        parser.error('--managed-server requires --managed-log-dir')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with writer_lease(root, args.managed_worker_fd) as lease_fd:
        if args.managed_server:
            print(json.dumps(managed_collect(args, plan, root, lease_fd)), flush=True)
        else:
            try:
                run_native_collection(args, plan, root)
            except BaseException as error:
                if args.managed_status is not None:
                    status = json.loads(args.managed_status.read_text()) if args.managed_status.exists() else {}
                    status.update(status='rejected' if status.get('status') == 'rejected' else 'failed',
                        error=repr(error), error_type=type(error).__name__,
                        error_stage=status.get('error_stage', status.get('stage', 'initialization')))
                    status['fatal_for_recovery'] = worker_failure_is_fatal(status)
                    write_json(args.managed_status, status)
                raise


def run_native_collection(args, plan, root):
    """The original native collection path, also used by an isolated managed worker."""
    # Freeze the generation settings before any simulator changes.
    config_path = root / 'generation_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != plan:
        raise ValueError('Output root already has different generation settings')
    if not config_path.exists():
        write_json(config_path, plan)
        shutil.copyfile(args.config, root / 'generation_config.yaml')
    import carla
    client = carla.Client(plan['host'], plan['port'])
    client.set_timeout(plan['timeout'])
    if args.load_map:
        world = client.get_world()
        if world.get_settings().synchronous_mode or any(
                actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for actor in world.get_actors()):
            raise ValueError('Refusing to reload a world containing actors or a synchronous owner')
        client.load_world(plan['splits'][args.split]['map_name'])
    catalog = dataset_catalog(client, plan, args.split)
    catalogs = root / 'catalogs'
    catalogs.mkdir(exist_ok=True)
    inventory_path = catalogs / (args.split + '-inventory.json')
    if inventory_path.exists() and json.loads(inventory_path.read_text()) != catalog:
        raise ValueError('Raw map inventory differs from the recorded inventory')
    if not inventory_path.exists():
        write_json(inventory_path, catalog)
    catalog_path = catalogs / (args.split + '.json')
    selected_ids = args.approach_ids
    if selected_ids is None and catalog_path.exists():
        selected_ids = [entry['approach_id'] for entry in json.loads(catalog_path.read_text())['approaches']]
    if selected_ids is not None:
        selected = [entry for entry in catalog['approaches'] if entry['approach_id'] in selected_ids]
        if len(selected) != len(set(selected_ids)) or len(selected_ids) != len(set(selected_ids)):
            raise ValueError('Approach selection has absent or duplicated IDs')
        if {entry['status'] for entry in selected} != {'unique', 'absent'}:
            raise ValueError('Selected anchors must include controlled and confirmed uncontrolled approaches')
        catalog = dict(catalog, approaches=selected,
                       approach_counts={status: sum(entry['status'] == status for entry in selected)
                                        for status in ('unique', 'absent')})
        if catalog_path.exists() and json.loads(catalog_path.read_text()) != catalog:
            raise ValueError('Selected catalog differs from the frozen anchors')
        if not catalog_path.exists():
            write_json(catalog_path, catalog)
    # Save runtime/source evidence separately from immutable generation settings.
    run = dict(utc=datetime.now(timezone.utc).isoformat(), command=[sys.executable] + sys.argv,
        python=sys.version, numpy=np.__version__, carla_client=client.get_client_version(),
        carla_server=client.get_server_version(), split=args.split, map_name=catalog['map_name'],
        world_episode_id=client.get_world().id,
        catalog_sha256=content_hash(catalog),
        source_sha256=source_inventory())
    if args.managed_episode is not None:
        run.update(managed_episode=str(args.managed_episode),
            managed_native_identity=json.loads((args.managed_episode / 'native-start.json').read_text()))
    with (root / 'run-records.jsonl').open('a') as stream:
        stream.write(json.dumps(run) + '\n')
    if args.catalog:
        print(json.dumps(dict(status='cataloged', split=args.split, map=catalog['map_name'],
            approach_counts=catalog['approach_counts'], catalog_sha256=content_hash(catalog),
            frozen_selection=selected_ids is not None,
            approaches=[dict(approach_id=entry['approach_id'], status=entry['status'],
                             junction_id=entry['junction_id']) for entry in catalog['approaches']])))
        return
    if selected_ids is None:
        raise ValueError('Freeze a small reviewed set with --catalog --approach-ids before capturing')
    # SIGTERM becomes an ordinary interruption so capture finally blocks still run.
    def interrupt(signum, frame):
        raise KeyboardInterrupt('SIGTERM')
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        result = collect(plan, root, args.split, catalog, client, args.limit, args.pilot, args.review,
                         run_provenance=run, progress_path=args.managed_status)
        if args.managed_status is not None:
            last = json.loads(args.managed_status.read_text()) if args.managed_status.exists() else {}
            write_json(args.managed_status, dict(last, status='complete', result=result))
        print(json.dumps(result))
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    main()
