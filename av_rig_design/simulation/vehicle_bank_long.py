"""Expanded, resumable vehicle-layout bank for the 5,004-decision PPO experiment.

The completed nine-scene bank and its collector remain byte-identical. This
module copies those verified records into a new bank, then uses the same native
CARLA sampler to add 54 TRAIN and nine independent validation layouts. PPO
samples six TRAIN layouts per nonempty decision; the original three validation
layouts remain the inexpensive per-decision reward panel.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from av_rig_design.simulation import vehicle_bank as base


PROTOCOL = 'vehicle_bank_long_v1'
NEW_SEEDS = {
    'train': tuple(range(2026120706, 2026120760)),
    'analysis_validation': tuple(range(2026121703, 2026121712)),
}
SAMPLE_SIZE = 6
SAMPLING_MODE = 'uniform_without_replacement_per_nonempty_decision'
PRIOR_MODULE_SHA256 = '5d77ffd882e2b9f09afd618b93bf426d1b7fe17c7efdd91e3954bd9fd877a19c'
PRIOR_PARTIAL_SHA256 = '4a135d87539cb7c3428b27264260f8c6536c8eb96ea867052460d24d8aad6a53'
QUARANTINED_ORPHAN_SHA256 = '3a652b7231c993eb324284eed2bbfc700b8f0988d24a35ac7eb785008922906b'
ORPHAN_NAME = 'vehicle-analysis_validation-006.npz'


def source_hashes():
    """Bind the new collector and every inherited capture/geometry implementation."""
    return dict(base.source_hashes(), **{
        'simulation/vehicle_bank_long.py': base.file_hash(__file__)})


def _replace_partial(path, value):
    """Publish completed scene metadata atomically for manual recovery."""
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def _expected_identity(role, index):
    if role == 'train':
        return f'vehicle-train-{index + 6:03d}', NEW_SEEDS[role][index]
    return f'vehicle-analysis_validation-{index:03d}', NEW_SEEDS[role][index]


def _check_rendered_rgb(image):
    """Reject blank views while retaining genuinely dark rendered viewpoints.

    Spatial statistics are computed within each color plane. This avoids
    mistaking a spatially constant tinted frame for a useful RGB image.
    """
    if image.shape != (6, 3, 224, 400) or image.dtype != np.uint8:
        raise ValueError('Expanded-bank RGB shape or dtype changed')
    plane_std = image.std(axis=(2, 3)).max(axis=1)
    plane_range = (image.max(axis=(2, 3)).astype(np.int16)
                   - image.min(axis=(2, 3)).astype(np.int16)).max(axis=1)
    nonzero_pixels = np.any(image != 0, axis=1).mean(axis=(1, 2))
    if (np.any(plane_std < 1.) or np.any(plane_range < 16)
            or np.any(nonzero_pixels < .01)):
        raise ValueError('Expanded-bank RGB contains a blank or near-constant view')
    return dict(max_channel_spatial_std=plane_std.tolist(),
                max_channel_spatial_range=plane_range.tolist(),
                nonzero_pixel_fraction=nonzero_pixels.tolist())


def _verify_source_migration(bank, output):
    """Keep the single approved quality-rule migration inspectable offline."""
    migration = bank.get('source_migration')
    if migration is None:
        return
    if (set(migration) != {'old_module_sha256', 'old_partial_sha256', 'backup_path',
                           'quarantine_path', 'quarantine_sha256', 'reason'}
            or migration['old_module_sha256'] != PRIOR_MODULE_SHA256
            or migration['old_partial_sha256'] != PRIOR_PARTIAL_SHA256
            or migration['quarantine_sha256'] != QUARANTINED_ORPHAN_SHA256
            or migration['backup_path'] != 'source-migration/partial-before-quality.json'
            or migration['quarantine_path'] != 'quarantine/' + ORPHAN_NAME):
        raise ValueError('Expanded-bank source migration receipt changed')
    backup = output / migration['backup_path']
    orphan = output / migration['quarantine_path']
    if (base.file_hash(backup) != PRIOR_PARTIAL_SHA256
            or base.file_hash(orphan) != QUARANTINED_ORPHAN_SHA256):
        raise ValueError('Expanded-bank source migration evidence changed')
    previous = json.loads(backup.read_text())
    prior_source = dict(source_hashes(), **{'simulation/vehicle_bank_long.py': PRIOR_MODULE_SHA256})
    if (previous.get('source_sha256') != prior_source
            or len(previous['panels']['train']) != 60
            or len(previous['analysis_validation']) != 6):
        raise ValueError('Expanded-bank source migration backup is inconsistent')


def _validate_new_entry(entry, role, path):
    """Check raw RGB, frame, calibration, actor poses and NPC-only mask."""
    from av_rig_design.data_collection.diser_annotations import corrected_vehicle_bev
    from av_rig_design.simulation.contracts import rig_calibration

    expected_map = base.MAPS['train' if role == 'train' else 'design_validation']
    if (entry.get('role') != role or entry.get('map_name') != expected_map
            or entry.get('requested_npcs') != 15 or not 1 <= len(entry.get('npcs', [])) <= 15
            or entry.get('positive_vehicle_cells', 0) < 1
            or entry.get('acquisition_cleanup', {}).get('completed') is not True
            or entry['acquisition_cleanup'].get('cleanup_errors')):
        raise ValueError('Expanded-bank scene metadata or cleanup is invalid')
    for actor in [entry['ego'], *entry['npcs']]:
        if not actor['blueprint'].startswith('vehicle.'):
            raise ValueError('Expanded-bank actor is not a vehicle')
        base._rigid_pose(actor['pose'])
    raw_path = (path.parent / entry['raw_path']).resolve()
    if not raw_path.is_relative_to(path.parent) or base.file_hash(raw_path) != entry['raw_sha256']:
        raise ValueError('Expanded-bank raw path or checksum changed')
    raw = base._read_raw(raw_path)
    _check_rendered_rgb(raw['image'])
    mask = corrected_vehicle_bev(raw['vehicle_boxes_ego_carla'])
    frame = int(raw['snapshot_frame'])
    if (not np.array_equal(mask, raw['bev']) or base.mask_hash(mask) != entry['vehicle_mask_sha256']
            or int(mask.sum()) != entry['positive_vehicle_cells']
            or not np.all(raw['rgb_frame_ids'] == frame) or frame != entry['acquisition_frame']):
        raise ValueError('Expanded-bank RGB, frame or vehicle target changed')
    K, E = rig_calibration(raw['rig_configuration'])
    if (not np.allclose(raw['intrinsics'], K[0], atol=1e-3, rtol=1e-5)
            or not np.allclose(raw['extrinsics'], E[0], atol=1e-3, rtol=0)
            or not np.allclose(raw['ego_world_pose_carla'], entry['ego']['pose'], atol=2e-4, rtol=0)
            or not np.allclose(raw['npc_world_poses_carla'],
                               [actor['pose'] for actor in entry['npcs']], atol=2e-4, rtol=0)):
        raise ValueError('Expanded-bank calibration or actor poses changed')
    return raw['vehicle_boxes_ego_carla']


def load_long_bank(manifest_path, *, require_complete=True):
    """Verify the source, copied historical bank, and every new scene offline."""
    manifest_path = Path(manifest_path).resolve()
    bank = json.loads(manifest_path.read_text())
    origin_path = manifest_path.parent / 'origin' / 'manifest.json'
    origin = base.load_bank(origin_path)
    if (bank.get('protocol') != PROTOCOL or bank.get('maps') != base.MAPS
            or bank.get('requested_npcs') != 15 or bank.get('retained_tick') != 1
            or bank.get('sample_size') != SAMPLE_SIZE
            or bank.get('sampling_mode') != SAMPLING_MODE
            or bank.get('source_sha256') != source_hashes()
            or bank.get('origin_manifest_sha256') != base.file_hash(origin_path)
            or set(bank.get('panels', {})) != {'train', 'design_validation'}
            or len(bank['panels']['train']) != 60
            or len(bank['panels']['design_validation']) != 3
            or len(bank.get('analysis_validation', [])) != 9):
        raise ValueError('Expanded vehicle bank protocol, source or panel size differs')
    _verify_source_migration(bank, manifest_path.parent)
    for role in ('train', 'design_validation'):
        expected = origin['panels'][role]
        for index, (copied, original) in enumerate(zip(bank['panels'][role][:len(expected)], expected)):
            restored = dict(copied, raw_path=copied['raw_path'].removeprefix('origin/'))
            original = {key: value for key, value in original.items() if not key.startswith('_')}
            if copied['raw_path'] != 'origin/' + original['raw_path'] or restored != original:
                raise ValueError('Historical bank entry changed in the expanded copy')
            copied['_boxes'] = expected[index]['_boxes']
    identities, seeds, masks = set(), set(), set()
    for role, entries in [('train', bank['panels']['train']),
                          ('design_validation', bank['panels']['design_validation']),
                          ('analysis_validation', bank['analysis_validation'])]:
        for entry in entries:
            if (entry['scene_id'] in identities or entry['scene_seed'] in seeds
                    or entry['vehicle_mask_sha256'] in masks):
                raise ValueError('Expanded bank repeats a scene, seed or vehicle target')
            identities.add(entry['scene_id'])
            seeds.add(entry['scene_seed'])
            masks.add(entry['vehicle_mask_sha256'])
    for role in NEW_SEEDS:
        entries = (bank['panels']['train'][6:] if role == 'train' else bank['analysis_validation'])
        expected_fingerprint = origin['panels'][
            'train' if role == 'train' else 'design_validation'][0]['map_fingerprint']
        for index, entry in enumerate(entries):
            scene_id, seed = _expected_identity(role, index)
            if (entry['scene_id'] != scene_id or entry['scene_seed'] != seed
                    or entry['map_fingerprint'] != expected_fingerprint):
                raise ValueError('Expanded bank seed or scene order changed')
            entry['_boxes'] = _validate_new_entry(entry, role, manifest_path)
    if require_complete:
        receipt = json.loads((manifest_path.parent / 'complete.json').read_text())
        expected_receipt = dict(status='passed', train_layouts=60, design_validation_layouts=3,
            analysis_validation_layouts=9, unique_vehicle_masks=72,
            origin_manifest_sha256=bank['origin_manifest_sha256'],
            manifest_sha256=base.file_hash(manifest_path))
        if receipt != expected_receipt:
            raise ValueError('Expanded vehicle bank has no matching completion receipt')
    bank['_manifest_sha256'] = base.file_hash(manifest_path)
    return bank


def _capture_entry(collector, seed, scene_id, role, output):
    """Retain one native synchronized frame, then publish its scene record."""
    collector.tm.set_random_device_seed(seed)
    with collector.capture_trial(seed, auxiliary=False) as frames:
        raw = next(frames)
        lights = base._light_snapshot(collector.world)
        waypoint = collector.road_map.get_waypoint(
            collector.carla.Location(*np.asarray(raw['ego_world_pose_carla'])[:3, 3].tolist()))
        junction = waypoint.get_junction().id if waypoint.is_junction else -1
        try:
            next(frames)
        except StopIteration:
            pass
        else:
            raise RuntimeError('Expanded bank retains exactly one frame per layout')
    metadata = raw['metadata']
    raw_path = output / (scene_id + '.npz')
    keys = ('image', 'intrinsics', 'extrinsics', 'rig_configuration', 'bev',
            'snapshot_frame', 'rgb_frame_ids', 'ego_world_pose_carla',
            'npc_world_poses_carla', 'vehicle_boxes_ego_carla')
    with raw_path.open('xb') as stream:
        np.savez_compressed(stream, **{key: raw[key] for key in keys})
    entry = dict(scene_id=scene_id, layout_id=scene_id, role=role, scene_seed=seed,
        map_name=base.MAPS['train' if role == 'train' else 'design_validation'],
        map_fingerprint=metadata['opendrive_sha256'], junction_id=int(junction),
        acquisition_frame=int(raw['frame']), requested_npcs=15,
        ego=dict(blueprint=metadata['ego_blueprint'], color=metadata['ego_color'],
                 pose=raw['ego_world_pose_carla'].tolist()),
        npcs=[dict(blueprint=actor['blueprint'], color=actor['color'],
                   pose=actor['world_pose_carla']) for actor in metadata['npc_actors']],
        weather=metadata['weather'], lights=lights,
        vehicle_mask_sha256=base.mask_hash(raw['bev']), positive_vehicle_cells=int(raw['bev'].sum()),
        raw_path=raw_path.name, raw_sha256=base.file_hash(raw_path),
        acquisition_cleanup=deepcopy(metadata['cleanup']))
    _validate_new_entry(entry, role, output / 'partial.json')
    return entry


def _verify_partial(bank, output, *, expected_source=None):
    """On manual resume, reject altered prior scenes and orphaned raw captures."""
    expected_source = source_hashes() if expected_source is None else expected_source
    if (bank.get('protocol') != PROTOCOL or bank.get('source_sha256') != expected_source
            or bank.get('maps') != base.MAPS or bank.get('requested_npcs') != 15
            or bank.get('retained_tick') != 1 or bank.get('sample_size') != SAMPLE_SIZE
            or bank.get('sampling_mode') != SAMPLING_MODE
            or bank.get('origin_manifest_sha256') != base.file_hash(output / 'origin' / 'manifest.json')):
        raise ValueError('Partial expanded bank source or origin changed')
    if expected_source == source_hashes():
        _verify_source_migration(bank, output)
    origin = base.load_bank(output / 'origin' / 'manifest.json')
    if len(bank['panels']['train']) < 6 or len(bank['panels']['design_validation']) != 3:
        raise ValueError('Partial expanded bank lost historical scenes')
    for role in ('train', 'design_validation'):
        for copied, original in zip(bank['panels'][role], origin['panels'][role]):
            original = {key: value for key, value in original.items() if not key.startswith('_')}
            if dict(copied, raw_path=copied['raw_path'].removeprefix('origin/')) != original:
                raise ValueError('Partial expanded bank changed a historical scene')
    for role in NEW_SEEDS:
        entries = bank['panels']['train'][6:] if role == 'train' else bank['analysis_validation']
        expected_fingerprint = origin['panels'][
            'train' if role == 'train' else 'design_validation'][0]['map_fingerprint']
        if len(entries) > len(NEW_SEEDS[role]):
            raise ValueError('Partial bank exceeds declared seed plan')
        for index, entry in enumerate(entries):
            if ((entry['scene_id'], entry['scene_seed']) != _expected_identity(role, index)
                    or entry['map_fingerprint'] != expected_fingerprint):
                raise ValueError('Partial bank has a seed/order mismatch')
            _validate_new_entry(entry, role, output / 'partial.json')
    all_entries = bank['panels']['train'] + bank['panels']['design_validation'] + bank['analysis_validation']
    for field in ('scene_id', 'scene_seed', 'vehicle_mask_sha256'):
        if len({entry[field] for entry in all_entries}) != len(all_entries):
            raise ValueError('Partial bank has a duplicate scene, seed or target')
    referenced = {entry['raw_path'] for entry in bank['panels']['train'][6:] + bank['analysis_validation']}
    on_disk = {path.name for path in output.glob('vehicle-*.npz')}
    if referenced != on_disk:
        raise ValueError('Partial bank has an orphaned or missing raw capture; inspect before resume')


def migrate_partial_source(output):
    """Upgrade only the pinned interrupted bank after its raw orphan is quarantined.

    This performs no CARLA RPC and preserves both the original partial manifest
    and rejected raw frame as checksum-verified evidence.
    """
    output = Path(output).resolve()
    partial = output / 'partial.json'
    if (not output.is_dir() or (output / 'manifest.json').exists()
            or (output / 'complete.json').exists()
            or base.file_hash(partial) != PRIOR_PARTIAL_SHA256):
        raise ValueError('Source migration requires the exact interrupted partial bank')
    previous = json.loads(partial.read_text())
    prior_source = dict(source_hashes(), **{'simulation/vehicle_bank_long.py': PRIOR_MODULE_SHA256})
    if previous.get('source_sha256') != prior_source:
        raise ValueError('Only the pinned quality-rule source revision can be migrated')
    quarantined = output / 'quarantine' / ORPHAN_NAME
    if base.file_hash(quarantined) != QUARANTINED_ORPHAN_SHA256:
        raise ValueError('Quarantined rejected RGB evidence is absent or changed')
    _verify_partial(previous, output, expected_source=prior_source)
    backup = output / 'source-migration' / 'partial-before-quality.json'
    backup.parent.mkdir(parents=True, exist_ok=True)
    with backup.open('xb') as stream:
        stream.write(partial.read_bytes())
    previous['source_sha256'] = source_hashes()
    previous['source_migration'] = dict(old_module_sha256=PRIOR_MODULE_SHA256,
        old_partial_sha256=PRIOR_PARTIAL_SHA256,
        backup_path='source-migration/partial-before-quality.json',
        quarantine_path='quarantine/' + ORPHAN_NAME,
        quarantine_sha256=QUARANTINED_ORPHAN_SHA256,
        reason='Accept spatially nonconstant dark natural-weather RGB; reject blank renderer frames')
    _replace_partial(partial, previous)
    _verify_partial(json.loads(partial.read_text()), output)
    return dict(status='migrated_without_rpc', partial_sha256=base.file_hash(partial),
                old_partial_sha256=PRIOR_PARTIAL_SHA256,
                quarantined_orphan_sha256=QUARANTINED_ORPHAN_SHA256)


def capture_long_bank(output, origin_manifest, *, host='127.0.0.1', port=2070,
                      tm_port=8070, timeout=120., exclusive=False, check=False, resume=False):
    """Collect only missing fresh layouts, with explicit manual resume after failure."""
    from av_rig_design.data_collection.diser_capture import DiserCapture
    from av_rig_design.data_collection.diser_rigs import PAPER_RIG
    from av_rig_design.simulation.provider import ExclusiveCarlaOwner
    output = Path(output).resolve()
    origin = base.load_bank(origin_manifest)
    if check:
        if output.exists() or resume:
            raise ValueError('Preflight requires a fresh output path')
        existing_parent = output.parent
        while not existing_parent.exists():
            existing_parent = existing_parent.parent
        free = shutil.disk_usage(existing_parent).free
        required_free = 256 * 1024 * 1024
        if free < required_free:
            raise ValueError('Expanded bank needs at least 256 MiB free before capture')
        print(json.dumps(dict(status='preflight_passed_without_rpc', output=str(output),
            origin_manifest_sha256=origin['_manifest_sha256'], train_layouts=60,
            design_validation_layouts=3, analysis_validation_layouts=9,
            fresh_captures=63, estimated_raw_bytes=63 * 1_000_000,
            required_free_bytes=required_free, free_bytes=free), indent=2))
        return
    tm_ports = base.traffic_manager_ports(tm_port)
    if any(value in range(port, port + 3) for value in tm_ports.values()):
        raise ValueError('Traffic Manager port overlaps CARLA RPC/streaming ports')
    base._require_unused_tm_ports(host, tm_ports)
    owner = ExclusiveCarlaOwner(host, port, base.MAPS, owned=exclusive, timeout=timeout)
    if resume:
        if not output.is_dir() or (output / 'complete.json').exists():
            raise ValueError('Resume requires an incomplete existing expanded bank')
        bank = json.loads((output / 'partial.json').read_text())
        _verify_partial(bank, output)
    else:
        output.mkdir(parents=True, exist_ok=False)
        shutil.copytree(Path(origin_manifest).resolve().parent, output / 'origin')
        bank = dict(protocol=PROTOCOL, maps=base.MAPS, requested_npcs=15, retained_tick=1,
            source_sha256=source_hashes(), origin_manifest_sha256=origin['_manifest_sha256'],
            sample_size=SAMPLE_SIZE, sampling_mode=SAMPLING_MODE,
            panels={role: [dict({k: v for k, v in entry.items() if not k.startswith('_')},
                                raw_path='origin/' + entry['raw_path']) for entry in entries]
                    for role, entries in origin['panels'].items()},
            analysis_validation=[], traffic_manager_ports=tm_ports,
            matching=origin['matching'], target_scope=origin['target_scope'],
            acquisition=origin['acquisition'])
        _replace_partial(output / 'partial.json', bank)
    try:
        for role in NEW_SEEDS:
            seeds = NEW_SEEDS[role]
            entries = bank['panels']['train'] if role == 'train' else bank['analysis_validation']
            completed = len(entries) - (6 if role == 'train' else 0)
            if completed == len(seeds):
                continue
            owner.client_for('train' if role == 'train' else 'design_validation')
            collector = DiserCapture(host=host, port=port, tm_port=tm_ports['train' if role == 'train' else 'design_validation'],
                map_name=base.MAPS['train' if role == 'train' else 'design_validation'],
                timeout=timeout, pref=1, start_ix=0, skipframes=1, fix_nnpcs=15,
                camera_rig=PAPER_RIG, traffic_cache_dir=output / 'traffic-cache')
            try:
                for index in range(completed, len(seeds)):
                    scene_id, seed = _expected_identity(role, index)
                    entry = _capture_entry(collector, seed, scene_id, role, output)
                    entries.append(entry)
                    _replace_partial(output / 'partial.json', bank)
                    print(f'{scene_id}: {len(entry["npcs"])}/15 NPCs, '
                          f'{entry["positive_vehicle_cells"]} vehicle cells', flush=True)
            finally:
                base._close_preserving_error(collector)
    finally:
        base._close_preserving_error(owner)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != bank:
            raise ValueError('Existing incomplete manifest differs from verified partial bank')
    else:
        _replace_partial(manifest_path, bank)
    load_long_bank(manifest_path, require_complete=False)
    _replace_partial(output / 'complete.json', dict(status='passed', train_layouts=60,
        design_validation_layouts=3, analysis_validation_layouts=9,
        unique_vehicle_masks=72, origin_manifest_sha256=bank['origin_manifest_sha256'],
        manifest_sha256=base.file_hash(manifest_path)))


class LongVehicleBankProvider(base.VehicleBankProvider):
    """Sample six TRAIN layouts per decision and save the exact sampling state."""
    variable_train_panel = True

    def __init__(self, manifest_path, owner, *, sampling_seed, capture_fn=None):
        if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**32:
            raise ValueError('Sampling seed must be a uint32 integer')
        self.bank = load_long_bank(manifest_path)
        self.owner, self.capture_fn = owner, capture_fn or base.render_entry
        self.panels = self.bank['panels']
        self._all_train = self.panels['train']
        self._analysis_validation = self.bank['analysis_validation']
        self.partitions = {role: {(entry['map_fingerprint'], entry['junction_id']) for entry in panel}
                           for role, panel in self.panels.items()}
        self.partitions['design_validation'].update(
            (entry['map_fingerprint'], entry['junction_id']) for entry in self._analysis_validation)
        self.provenance = dict(protocol=PROTOCOL, manifest_sha256=self.bank['_manifest_sha256'],
            source_sha256=self.bank['source_sha256'], unique_train_vehicle_masks=len(self._all_train),
            matching=self.bank['matching'], sampling=dict(seed=sampling_seed, size=SAMPLE_SIZE,
                                                          mode=SAMPLING_MODE))
        self._closed, self._failed, self._active = False, False, False
        self.sampling_seed = sampling_seed
        self.rng = np.random.default_rng(sampling_seed)
        self.draw_counter = 0
        self.exposure_counts = {entry['scene_id']: 0 for entry in self._all_train}

    def capture(self, rig, role):
        if role != 'train':
            return self._capture_with_role_owner(rig, role)
        # Draw once before rendering; a failed capture cannot be checkpointed.
        indices = self.rng.choice(len(self._all_train), size=SAMPLE_SIZE, replace=False)
        selected = [self._all_train[int(index)] for index in indices]
        self.panels['train'] = selected
        try:
            cases = self._capture_with_role_owner(rig, role)
        finally:
            self.panels['train'] = self._all_train
        self.draw_counter += 1
        for entry in selected:
            self.exposure_counts[entry['scene_id']] += 1
        return cases

    def _capture_with_role_owner(self, rig, role):
        """Use the matching fixed-map owner for RPC, timeout and light cleanup."""
        outer = self.owner
        self.owner = outer.owners[role] if hasattr(outer, 'owners') else outer
        try:
            return super().capture(rig, role)
        finally:
            self.owner = outer

    def capture_historical_train(self, rig):
        """Frozen baseline on the original six cases, without a sampler draw."""
        self.panels['train'] = self._all_train[:6]
        try:
            return self._capture_with_role_owner(rig, 'train')
        finally:
            self.panels['train'] = self._all_train

    def capture_extended_validation(self, rig):
        """Score the extra Town05 layouts without changing the training sampler."""
        original = self.panels['design_validation']
        self.panels['design_validation'] = self._analysis_validation
        try:
            return self._capture_with_role_owner(rig, 'design_validation')
        finally:
            self.panels['design_validation'] = original

    def state_dict(self):
        return dict(format_version=2, provenance=deepcopy(self.provenance),
            closed=self._closed, failed=self._failed,
            rng_state=deepcopy(self.rng.bit_generator.state),
            draw_counter=self.draw_counter, exposure_counts=deepcopy(self.exposure_counts))

    def load_state_dict(self, state):
        if (self._closed or self._failed or self._active or not isinstance(state, dict)
                or set(state) != {'format_version', 'provenance', 'closed', 'failed',
                                  'rng_state', 'draw_counter', 'exposure_counts'}
                or state['format_version'] != 2 or state['provenance'] != self.provenance
                or state['closed'] is not False or state['failed'] is not False
                or type(state['draw_counter']) is not int or state['draw_counter'] < 0
                or set(state['exposure_counts']) != set(self.exposure_counts)
                or any(type(value) is not int or value < 0 for value in state['exposure_counts'].values())
                or sum(state['exposure_counts'].values()) != state['draw_counter'] * SAMPLE_SIZE):
            raise ValueError('Cannot restore an unhealthy or mismatched long-bank sampler')
        self.rng.bit_generator.state = deepcopy(state['rng_state'])
        self.draw_counter = state['draw_counter']
        self.exposure_counts = deepcopy(state['exposure_counts'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    capture = commands.add_parser('capture', help='Collect the expanded bank on an owned CARLA server')
    capture.add_argument('--origin-manifest', type=Path, required=True)
    capture.add_argument('--output', type=Path, required=True)
    capture.add_argument('--host', default='127.0.0.1')
    capture.add_argument('--port', type=int, default=2070)
    capture.add_argument('--tm-port', type=int, default=8070)
    capture.add_argument('--timeout', type=float, default=120.)
    capture.add_argument('--exclusive-server', action='store_true', required=True)
    capture.add_argument('--check', action='store_true', help='Verify origin and disk plan without CARLA RPC')
    capture.add_argument('--resume', action='store_true', help='Continue a verified incomplete capture')
    migrate = commands.add_parser('migrate', help='Upgrade the one pinned interrupted partial bank offline')
    migrate.add_argument('--output', type=Path, required=True)
    verify = commands.add_parser('verify', help='Offline source, RGB, geometry and target verification')
    verify.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'capture':
        capture_long_bank(args.output, args.origin_manifest, host=args.host, port=args.port,
            tm_port=args.tm_port, timeout=args.timeout, exclusive=args.exclusive_server,
            check=args.check, resume=args.resume)
    elif args.command == 'migrate':
        print(json.dumps(migrate_partial_source(args.output), indent=2))
    else:
        bank = load_long_bank(args.manifest)
        print(json.dumps(dict(status='passed', manifest_sha256=bank['_manifest_sha256'],
            unique_vehicle_masks=dict(train=len(bank['panels']['train']),
                design_validation=len(bank['panels']['design_validation']),
                analysis_validation=len(bank['analysis_validation']))), indent=2))


if __name__ == '__main__':
    main()
