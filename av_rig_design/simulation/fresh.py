"""V3 TRAIN observations from the existing live CARLA traffic generator.

Construction and checkpoint admission are offline. The first capture borrows an
exclusive, already loaded world. Scene RNG is separate from policy sampling.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np

from av_rig_design.camera_design.space import validate_rig
from av_rig_design.simulation.contracts import validate_capture_case
from av_rig_design.simulation.provider import _empty_async, _file_hash, _hash

PROTOCOL = 'mucar_v3_fresh_v1'


@contextmanager
def _scene_randomness(seed):
    """Isolate legacy NumPy/Python global draws from the PPO random streams."""
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        np.random.seed(seed)
        random.seed(seed)
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


class FreshCarlaProvider:
    """Generate one new NPC-only vehicle scene per TRAIN capture request."""
    kind = 'live'

    def __init__(self, configuration, *, client_factory=None):
        root = Path(__file__).resolve().parents[1]
        defaults = dict(map_name='Town03_Opt', development_map='Town05_Opt', test_map='Town01_Opt',
            seed=2022, host='127.0.0.1', port=2070, tm_port=8070, timeout=120.,
            calibf=str(root / 'nusccalib.json'), ncarcalib=str(root / 'nuscncars.json'),
            warmup_frames=0, spawn_clearance=.05, ego_spawn_clearance=.10,
            max_spawn_attempts=8)
        if not isinstance(configuration, dict) or set(configuration) - set(defaults):
            raise ValueError('Unknown fresh-scene configuration fields')
        self.configuration = dict(defaults, **deepcopy(configuration))
        c = self.configuration
        maps = [c['map_name'], c['development_map'], c['test_map']]
        if (any(not isinstance(n, str) or not n or '/' in n for n in maps)
                or len({n.removesuffix('_Opt') for n in maps}) != 3):
            raise ValueError('Declare three distinct whole-map TRAIN/development/TEST partitions')
        for key in ('seed', 'port', 'tm_port', 'warmup_frames', 'max_spawn_attempts'):
            if type(c[key]) is not int or c[key] < 0:
                raise ValueError('Fresh scene integers must be nonnegative: ' + key)
        if not 0 < c['port'] < 65536 or not 0 < c['tm_port'] < 65536 or c['port'] == c['tm_port']:
            raise ValueError('Declare separate valid simulator and Traffic Manager ports')
        if not 1 <= c['max_spawn_attempts'] <= 12:
            raise ValueError('V3 ego spawn attempts must be within 1..12')
        if not 0 <= c['seed'] < 2**32 or not np.isfinite(c['timeout']) or c['timeout'] <= 0:
            raise ValueError('Invalid scene seed or RPC timeout')
        for key in ('spawn_clearance', 'ego_spawn_clearance'):
            if not np.isfinite(c[key]) or c[key] < 0:
                raise ValueError('Spawn clearance must be finite nonnegative meters: ' + key)
        self.partitions = {role: [('whole-map:' + name, -1)] for role, name in
                           zip(('train', 'design_validation', 'test'), maps)}
        # Paths are operator details; asset bytes and sampling parameters identify a run.
        identity = {k: v for k, v in c.items() if k not in ('host', 'port', 'tm_port', 'timeout', 'calibf', 'ncarcalib')}
        identity['assets'] = {k: _file_hash(c[k]) for k in ('calibf', 'ncarcalib')}
        self.provenance = dict(protocol=PROTOCOL, configuration=identity,
            capture_configuration_sha256=_hash(identity), requested_npcs=15,
            label_protocol='corrected_vehicle_bev_npc_only_200x200_100m',
            weather='normalized DISeR preset mixture: 20% each ClearNoon/ClearSunset/night; 3.333% each other preset',
            scene_behavior='ordinary ego/NPC autopilot; exact-frame observation after declared warmup',
            partition_protocol='disjoint whole maps; recorded junction_id remains actual',
            supervision='vehicle only; lane and governing signal unverified')
        self.rng = np.random.RandomState(c['seed'])
        self.draw_counter = 0
        self._client, self._factory = None, client_factory
        self._closed = self._failed = self._active = False
        self._map_fingerprint = None
        self._traffic_cache = None
        self.last_failure = None

    def _connect(self):
        """Admit an empty asynchronous world before taking sole tick ownership."""
        c = self.configuration
        factory = self._factory
        if factory is None:
            import carla
            from av_rig_design.simulation.carla import CarlaClient
            probe = carla.Client(c['host'], c['port'])
            probe.set_timeout(c['timeout'])
            _empty_async(probe.get_world())
            factory = CarlaClient
        # Never reuse the shipped/shared TM cache; keep this private directory
        # for native TM lifetime: close() restores the world but does not destroy
        # CARLA's process-global TM. Retain this small cache for diagnostics.
        self._traffic_cache = tempfile.mkdtemp(prefix='mucar-v3-tm-')
        self._client = factory(host=c['host'], port=c['port'], tm_port=c['tm_port'],
            timeout=c['timeout'], map_name=c['map_name'], calibf=c['calibf'], ncarcalib=c['ncarcalib'],
            rnd_seed=c['seed'], reuse_world=True, bs=1, ntrials=1, num_npcs=15, fix_nnpcs=15,
            filter_occluded=False, warmup_frames=c['warmup_frames'], spawn_clearance=c['spawn_clearance'],
            max_spawn_attempts=c['max_spawn_attempts'], max_rollout_attempts=1, strict_npc_setup=True,
            traffic_cache_dir=self._traffic_cache, ego_spawn_clearance=c['ego_spawn_clearance'],
            **self._client_options())
        from av_rig_design.simulation.labels import canonical_opendrive_sha256
        actual = canonical_opendrive_sha256(self._client.world.get_map().to_opendrive())
        if self._map_fingerprint is not None and self._map_fingerprint != actual:
            self._client.close()
            raise ValueError('Restored TRAIN map OpenDRIVE fingerprint differs')
        self._map_fingerprint = actual

    def _client_options(self):
        """Optional acquisition extensions; the historical vehicle path is unchanged."""
        return {}

    def _complete_case(self, case, record, rig):
        validate_capture_case(case, 'train', self.partitions, self.kind, rig, supervision='vehicle')
        return case

    def capture(self, rig, role):
        """Capture and validate a new scene; failures make this provider unusable."""
        if role != 'train' or self._closed or self._failed or self._active:
            raise RuntimeError('Fresh provider admits only open TRAIN captures')
        rig = validate_rig(rig, False)
        if not rig:
            raise ValueError('Empty rigs cannot request a fresh observation')
        self._active = True
        try:
            seed = int(self.rng.randint(0, 2**31 - 1))
            self.draw_counter += 1
            scene_id = f'fresh-train-{self.draw_counter:08d}-{seed}'
            if self._client is None:
                # Constructor work must not consume the scene draw or policy RNG.
                with _scene_randomness(self.configuration['seed']):
                    self._connect()
            with _scene_randomness(seed):
                self._client._world_context['traffic_manager'].set_random_device_seed(seed)
                session = self._client.rollout(rig)[0]
            record = self._client.last_capture
            if record['cleanup'].get('cleanup_errors') or not record['cleanup'].get('completed'):
                raise RuntimeError('Fresh capture lacks successful owned cleanup')
            from av_rig_design.data_collection.diser_annotations import corrected_vehicle_bev
            boxes = np.asarray(session[2][0], np.float64).reshape(-1, 4, 8)
            target = corrected_vehicle_bev(boxes).reshape(1, 1, 200, 200).astype(np.float32)
            metadata = deepcopy(record['metadata'])
            for key in ('scene_selection', 'ego_spawn_attempts'):
                if key in record:
                    metadata[key] = deepcopy(record[key])
            if 'traffic_cache' in self._client._world_context:
                metadata['traffic_cache'] = deepcopy(self._client._world_context['traffic_cache'])
            if metadata['map_name'] != self.configuration['map_name']:
                raise ValueError('Captured scene belongs to another map')
            if metadata['requested_npcs'] != 15 or metadata['actual_npcs'] != len(boxes):
                raise ValueError('Captured NPC count and target boxes disagree')
            for attempt in metadata.get('ego_spawn_attempts', []):
                attempt.update(scene_id=scene_id, scene_seed=seed)
            metadata['ego_spawn_attempts_consumed'] = len(metadata.get('ego_spawn_attempts', []))
            metadata['ego_spawn_rejections'] = sum(not a['success'] for a in metadata.get('ego_spawn_attempts', []))
            frame = metadata['snapshot_frame']
            metadata.update(scene_id=scene_id, layout_id=scene_id, scene_seed=seed,
                scene_draw=self.draw_counter, map_fingerprint=self._map_fingerprint,
                role='train', split='train', fresh_scene_protocol=PROTOCOL,
                capture_configuration_sha256=self.provenance['capture_configuration_sha256'],
                task_scope='vehicle_only', vehicle_target_scope='npc_only', auxiliary_tasks='unverified',
                rig_configuration=deepcopy(rig), label_frame=frame, calibration_frame=frame,
                vehicle_boxes_ego_carla=boxes.tolist(),
                vehicle_positive_cells=int(np.count_nonzero(target)),
                vehicle_mask_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                scene_signature=_hash(dict(ego=metadata['ego_world_pose_carla'],
                    npcs=metadata['npc_actors'], weather=metadata['weather'], boxes=boxes.tolist())))
            case = dict(inputs=dict(image=np.asarray(session[0], np.float32),
                intrinsics=np.asarray(record['intrinsics'], np.float32)[None],
                extrinsics=np.asarray(record['extrinsics'], np.float32)[None]),
                targets=dict(vehicle_bev=target), metadata=metadata)
            return [self._complete_case(case, record, rig)]
        except BaseException as error:
            self._failed = True
            record = getattr(self._client, 'last_capture', None)
            attempts = deepcopy(record.get('ego_spawn_attempts', [])) if record else []
            for attempt in attempts:
                attempt.update(scene_id=scene_id, scene_seed=seed)
            self.last_failure = dict(error=repr(error), scene_id=scene_id,
                scene_seed=seed, scene_draw=self.draw_counter,
                attempts_consumed=len(attempts),
                configuration=deepcopy(self.configuration),
                capture={key: deepcopy(record[key]) for key in
                         ('scene_selection', 'cleanup') if record and key in record},
                ego_spawn_attempts=attempts)
            raise
        finally:
            self._active = False

    def state_dict(self):
        """Record the next scene draw without claiming deterministic live physics."""
        if self._active or self._closed or self._failed:
            raise RuntimeError('Cannot checkpoint an active or failed fresh provider')
        return dict(format_version=1, provenance=deepcopy(self.provenance),
                    rng_state=deepcopy(self.rng.get_state()), draw_counter=self.draw_counter,
                    map_fingerprint=self._map_fingerprint)

    def load_state_dict(self, state):
        """Validate restoration before replacing the provider random stream."""
        if (self._active or self._closed or self._failed or self._client is not None
                or set(state) != {'format_version', 'provenance', 'rng_state', 'draw_counter', 'map_fingerprint'}
                or state['format_version'] != 1 or state['provenance'] != self.provenance
                or type(state['draw_counter']) is not int or state['draw_counter'] < 0):
            raise ValueError('Fresh provider checkpoint configuration or state differs')
        fingerprint = state['map_fingerprint']
        if ((state['draw_counter'] > 0 and fingerprint is None)
                or (fingerprint is not None and (not isinstance(fingerprint, str)
                    or len(fingerprint) != 64 or any(c not in '0123456789abcdef' for c in fingerprint)))):
            raise ValueError('Missing or invalid restored map fingerprint')
        restored = np.random.RandomState()
        restored.set_state(deepcopy(state['rng_state']))
        self.rng, self.draw_counter = restored, state['draw_counter']
        self._map_fingerprint = fingerprint

    def close(self):
        if self._active:
            raise RuntimeError('Cannot close a capture in progress')
        if self._client is not None:
            self._client.close()
        self._closed = True


# V3 reuses only these nine development layouts, not the historical TRAIN bank.
# Acquisition source remains immutable; current runtime/evaluator source is
# recorded separately by the experiment provenance and compatibility receipt.
DEVELOPMENT_MANIFEST = 'de37a124708c28d8a59ee5559f3357ab692918a8f0e809122c3daa60114a4e3d'


def load_development_bank(manifest_path):
    """Verify the pinned historical nine-scene development subset, without RPC.

    This is a V3-only reader, not a replacement for the strict historical bank
    verifier. No receipt or source hash is rewritten and no TRAIN payload is used.
    """
    from av_rig_design.simulation import vehicle_bank as base
    from av_rig_design.simulation.vehicle_bank_long import _validate_new_entry
    path = Path(manifest_path).resolve()
    if base.file_hash(path) != DEVELOPMENT_MANIFEST:
        raise ValueError('V3 development requires the reviewed immutable bank manifest')
    bank = json.loads(path.read_text())
    receipt = json.loads((path.parent / 'complete.json').read_text())
    expected = dict(status='passed', train_layouts=60, design_validation_layouts=3,
        analysis_validation_layouts=9, unique_vehicle_masks=72,
        origin_manifest_sha256=bank['origin_manifest_sha256'], manifest_sha256=DEVELOPMENT_MANIFEST)
    if receipt != expected:
        raise ValueError('Historical development bank completion receipt differs')
    root = Path(__file__).resolve().parents[1]
    # These three modules have reviewed V3 additions. The acquisition bytes are
    # still pinned by the manifest. All unmodified acquisition/geometry dependencies
    # must retain their original exact bytes. The current replay renderer is
    # identified separately in the experiment source manifest.
    additions = {'simulation/carla.py', 'simulation/scene.py', 'simulation/contracts.py'}
    current = {name: base.file_hash(root / name) for name in bank['source_sha256']}
    for name, original in bank['source_sha256'].items():
        if name not in additions and current[name] != original:
            raise ValueError('Development geometry/acquisition compatibility changed: ' + name)
    entries = deepcopy(bank['analysis_validation'])
    if len(entries) != 9 or {entry['map_name'] for entry in entries} != {'Town05_Opt'}:
        raise ValueError('Expected nine held-out Town05 development layouts')
    for entry in entries:
        entry['_boxes'] = _validate_new_entry(entry, 'analysis_validation', path)
    bank['panels'] = {'design_validation': entries}
    bank['_manifest_sha256'] = DEVELOPMENT_MANIFEST
    bank['_v3_compatibility'] = dict(scope='nine analysis_validation payloads only; no TRAIN payload audit',
        acquisition_source_sha256=deepcopy(bank['source_sha256']),
        evaluation_source_sha256=current, reviewed_v3_additions=sorted(additions))
    return bank


from av_rig_design.simulation.vehicle_bank import VehicleBankProvider


class FreshDevelopmentProvider(VehicleBankProvider):
    """Use the existing strict replay renderer with only pinned held-out layouts."""
    def __init__(self, manifest_path, owner, *, capture_fn=None):
        from av_rig_design.simulation.vehicle_bank_replay import render_entry
        self.bank = load_development_bank(manifest_path)
        self.owner, self.capture_fn = owner, capture_fn or render_entry
        self.panels = self.bank['panels']
        self.partitions = {'design_validation': {
            (entry['map_fingerprint'], entry['junction_id']) for entry in self.panels['design_validation']}}
        self.provenance = dict(protocol='mucar_v3_development_subset_v1',
            manifest_sha256=DEVELOPMENT_MANIFEST, compatibility=self.bank['_v3_compatibility'])
        self._closed = self._failed = self._active = False

    def capture_extended_validation(self, rig):
        return self.capture(rig, 'design_validation')


# Two-task acquisition reuses the reviewed Stage 1 collector. Its static actor
# protocol is deliberately separate from the historical moving-traffic path.
VEHICLE_LANE_PROTOCOL = 'mucar_v3_vehicle_lane_fresh_v1'
VEHICLE_LANE_DEVELOPMENT_PROTOCOL = 'mucar_v3_vehicle_lane_development_v1'


def _two_task_assets(configuration):
    """Admit existing TRAIN/VAL catalogs and reviewed anchor masks without RPC."""
    from av_rig_design.simulation.provider import _read_assets
    root = Path(__file__).resolve().parents[1]
    defaults = dict(protocol=VEHICLE_LANE_PROTOCOL, reference_root=str(root / 'configs/multitask_reference'),
        plan_path=str(root / 'configs/multitask_dataset.yaml'), map_name='Town03_Opt',
        development_map='Town05_Opt', test_map='Town04_Opt', seed=2022,
        host='127.0.0.1', port=2070, tm_port=8070, timeout=120.)
    if not isinstance(configuration, dict) or set(configuration) - set(defaults):
        raise ValueError('Unknown two-task fresh-scene configuration fields')
    config = dict(defaults, **deepcopy(configuration))
    if (config['protocol'] != VEHICLE_LANE_PROTOCOL or type(config['seed']) is not int
            or not 0 <= config['seed'] < 2**32 or type(config['tm_port']) is not int
            or not 0 < config['tm_port'] < 65536):
        raise ValueError('Invalid two-task acquisition protocol or seed/port')
    plan, assets, provenance = _read_assets(config['reference_root'], config['plan_path'])
    maps = [config[key] for key in ('map_name', 'development_map', 'test_map')]
    if maps != [plan['splits'][split]['map_name'] for split in ('train', 'val', 'test')]:
        raise ValueError('Two-task whole-map partitions must match the reviewed collector plan')
    if (plan['scene']['npc_count'] != [15, 15] or plan['scene']['spawn_clearance_m'] != .3
            or plan['fixed_delta_seconds'] != .05 or plan['paint_teacher'] != dict(
                width=2048, height=2048, height_m=60., fov=90., depth_convention='optical_z',
                max_ground_error_m=.15)):
        raise ValueError('Preserve reviewed Stage 1 actor, teacher and timing geometry')
    # Review matrices bind negative ROIs to exact ego anchors, not arbitrary roads.
    for role, split in (('train', 'train'), ('design_validation', 'val')):
        review = json.loads((Path(config['reference_root']) / 'reviews' / split / 'review.json').read_text())
        assets[role]['review'] = review
        for approach in assets[role]['catalog']['approaches']:
            pose = np.asarray(review['approaches'][approach['approach_id']]['pose'])
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError('Reviewed ego pose is missing or invalid')
    identity = {key: config[key] for key in ('protocol', 'map_name', 'development_map', 'test_map', 'seed')}
    identity['assets'] = {key: value for key, value in provenance.items() if key != 'dataset_root'}
    provenance = dict(protocol=VEHICLE_LANE_PROTOCOL, configuration=identity,
        capture_configuration_sha256=_hash(identity), requested_npcs=15,
        label_protocol='reviewed_teacher_vehicle_static_and_npc_200x200_100m',
        scene_behavior='uniform reviewed TRAIN anchors; fresh seeded NPC placements/weather; physics disabled',
        supervision='vehicle and lane; no signal targets or inference inputs',
        partition_protocol='disjoint whole maps; no TEST assets opened',
        acquisition_difference='static reviewed ego anchors, 0.3m clearance; differs from moving vehicle-only V3',
        traffic_manager='unused: collector freezes actors and exclusively owns synchronous ticks',
        assets=identity['assets'])
    return config, plan, assets, provenance


def _two_task_case(arrays, provider, role, rig, specification, episode):
    """Reconstruct both labels from synchronized collector evidence before admission."""
    if getattr(provider, 'native_vehicle_lane', False):
        return _native_development_case(arrays, provider, role, rig, specification, episode)
    from av_rig_design.data_collection.collector import replay_saved_lane
    from av_rig_design.simulation.labels import build_vehicle_bev, static_vehicle_boxes_to_ego
    asset = provider.assets[role]
    catalog, review = asset['catalog'], asset['review']
    approach_id = specification['approach_id']
    approach = next(item for item in catalog['approaches'] if item['approach_id'] == approach_id)
    reviewed = review['approaches'][approach_id]
    metadata = deepcopy(arrays['metadata'])
    frame = int(arrays['snapshot_frame'])
    count = len(rig)
    if (np.asarray(arrays['image']).shape != (count, 3, 224, 400)
            or np.asarray(arrays['image']).dtype != np.uint8
            or any(not np.array_equal(arrays[key], np.full(count, frame))
                   for key in ('rgb_frame_ids', 'semantic_frame_ids', 'depth_frame_ids'))
            or int(arrays['teacher_frame']) != frame
            or metadata.get('snapshot_frame') != frame
            or any(metadata.get(key) != frame for key in ('label_frame', 'lane_source_frame'))
            or metadata.get('map_fingerprint') != catalog['map_fingerprint']
            or metadata.get('map_name') != catalog['map_name']
            or metadata.get('approach_id') != approach_id
            or metadata.get('scene_seed') != specification['scene_seed']
            or metadata.get('actual_signal_state') != (('Red', 'Yellow', 'Green')[specification['signal_state']]
                if specification['signal_state'] >= 0 else None)
            or metadata.get('junction_id') != approach['junction_id']
            or not np.allclose(arrays['rig_configuration'], rig, atol=1e-8, rtol=0)
            or not np.allclose(arrays['ego_world_pose_carla'], reviewed['pose'], atol=2e-4, rtol=0)
            or not np.array_equal(arrays['teacher_negative_valid'], asset['masks'][approach_id])):
        raise ValueError('Two-task frame, reviewed ego anchor, map or rig evidence differs')
    # Teacher and camera annotations remain supervision witnesses, never PM inputs.
    if (np.asarray(arrays['teacher_semantic_ids']).shape != (2048, 2048)
            or np.asarray(arrays['teacher_depth_m']).shape != (2048, 2048)
            or np.asarray(arrays['camera_semantic_ids']).shape != (count, 224, 400)
            or np.asarray(arrays['camera_depth_m']).shape != (count, 224, 400)):
        raise ValueError('Missing synchronized semantic/depth evidence')
    for key in ('bev', 'lane_bev'):
        value = np.asarray(arrays[key])
        if value.shape != (1, 200, 200) or value.dtype != np.uint8 or not np.isin(value, [0, 1]).all():
            raise ValueError('Two-task masks must be binary uint8 [1,200,200]')
    valid = np.asarray(arrays['lane_valid'])
    if (valid.shape != (1, 200, 200) or valid.dtype != bool or not valid.any()
            or np.any(arrays['lane_bev'][~valid])):
        raise ValueError('Missing/empty lane validity or paint outside valid cells')
    lane, rebuilt_valid, _ = replay_saved_lane(arrays, metadata, asset['masks'][approach_id])
    if not np.array_equal(lane, arrays['lane_bev']) or not np.array_equal(rebuilt_valid, valid):
        raise ValueError('Lane targets do not reconstruct from current-frame reviewed teacher')
    static = static_vehicle_boxes_to_ego(arrays['static_vehicle_boxes_world_carla'], arrays['ego_world_pose_carla'])
    npc = np.asarray(arrays['npc_vehicle_boxes_ego_carla']).reshape(-1, 4, 8)
    boxes = np.concatenate((npc, static), axis=0)
    if (metadata.get('vehicle_label_scope') != 'npc_and_static_vehicle_components_excluding_ego'
            or metadata.get('static_vehicle_geometry_sha256') != catalog['static_vehicle_geometry_sha256']
            or len(static) != catalog['static_vehicle_component_count']
            or metadata.get('static_vehicle_component_count') != len(static)
            or metadata.get('actual_npcs') != len(npc) or metadata.get('requested_npcs') != 15
            or len(npc) != 15 or len(metadata.get('npc_actors', [])) != 15
            or not np.array_equal(static, arrays['static_vehicle_boxes_ego_carla'])
            or not np.array_equal(boxes, arrays['vehicle_boxes_ego_carla'])
            or not np.array_equal(build_vehicle_bev(boxes, provider.plan['bev'])[0], arrays['bev'])):
        raise ValueError('Vehicle target must reconstruct from current NPC and static component union')
    cleanup = metadata.get('cleanup', {})
    if cleanup.get('completed') is not True or cleanup.get('cleanup_errors'):
        raise RuntimeError('Two-task capture lacks successful owned cleanup')
    metadata.update(specification, role=role, split='train' if role == 'train' else 'val',
        world_episode_id=episode, calibration_frame=frame, rgb_frame_ids=[frame] * count,
        rig_configuration=deepcopy(rig), task_scope='vehicle_lane',
        fresh_scene_protocol=VEHICLE_LANE_PROTOCOL, target_protocol='fresh_same_frame_v1',
        capture_configuration_sha256=provider.provenance['capture_configuration_sha256'],
        vehicle_target_scope='npc_and_static_vehicle_components_excluding_ego',
        lane_status='reviewed_scoped', lane_source_frame=frame, teacher_frame_ids=[frame] * 3,
        semantic_frame_ids=[frame] * count, depth_frame_ids=[frame] * count,
        lane_review_sha256=provider.provenance['assets'][role]['review_sha256'],
        lane_catalog_sha256=provider.provenance['assets'][role]['catalog_sha256'],
        lane_negative_mask_sha256=reviewed['sha256'], lane_review_approach_id=approach_id,
        lane_review_ego_pose_carla=deepcopy(reviewed['pose']),
        ego_world_pose_carla=np.asarray(arrays['ego_world_pose_carla']).tolist(),
        vehicle_boxes_ego_carla=boxes.tolist(), vehicle_positive_cells=int(np.count_nonzero(arrays['bev'])),
        vehicle_mask_sha256=hashlib.sha256(np.asarray(arrays['bev'], np.float32)[None].tobytes()).hexdigest())
    geometry = _two_task_geometry(arrays, metadata, approach)
    metadata['scene_signature'] = _hash(geometry)
    case = dict(inputs=dict(image=arrays['image'].astype(np.float32)[None] / 255.,
                            intrinsics=arrays['intrinsics'].astype(np.float32)[None],
                            extrinsics=arrays['extrinsics'].astype(np.float32)[None]),
        targets=dict(vehicle_bev=arrays['bev'].astype(np.float32)[None],
                     lane_bev=arrays['lane_bev'].astype(np.float32)[None], lane_valid=valid[None]),
        metadata=metadata)
    validate_capture_case(case, role, provider.partitions, 'live', rig, supervision='vehicle_lane')
    return case


def _two_task_geometry(arrays, metadata, approach):
    """Use actual actor and nuisance state, excluding transient actor IDs."""
    from av_rig_design.simulation.provider import CarlaCaptureProvider
    geometry = CarlaCaptureProvider._geometry(arrays, metadata, approach)
    geometry['signal_state'] = metadata.get('actual_signal_state')
    geometry['ambient_signals'] = metadata.get('frame_observation', {}).get('signals')
    return geometry


class FreshVehicleLaneProvider(FreshCarlaProvider):
    """Fresh seeded static TRAIN layouts at exact reviewed Stage 1 ego anchors.

    Each request draws a new layout. Uniform anchor sampling and frozen actors
    differ explicitly from vehicle-only V3; RGB/calibration and both target masks
    are measured on one frame by the unchanged Stage 1 capture function.
    """

    def __init__(self, configuration, *, capture_owner=None, capture_fn=None):
        from av_rig_design.simulation.provider import _PinnedCarlaOwner
        self.configuration, self.plan, self.assets, self.provenance = _two_task_assets(configuration)
        c = self.configuration
        maps = dict(train=c['map_name'], design_validation=c['development_map'])
        self.owner = capture_owner or _PinnedCarlaOwner(c['host'], c['port'], maps, owned=True, timeout=c['timeout'])
        self.capture_fn = capture_fn
        self.partitions = {role: [('whole-map:' + name, -1)] for role, name in
            (('train', c['map_name']), ('design_validation', c['development_map']), ('test', c['test_map']))}
        self.rng = np.random.RandomState(c['seed'])
        self.draw_counter = 0
        self._client = None
        self._closed = self._failed = self._active = False
        self._map_fingerprint = None
        self.last_failure = None

    def _capture_specification(self, rig, role, specification, *, recorded_npcs=None):
        from av_rig_design.data_collection.capture import capture_dataset_sample
        from av_rig_design.simulation.provider import CarlaCaptureProvider
        from av_rig_design.simulation.labels import canonical_opendrive_sha256
        asset = self.assets[role]
        catalog = asset['catalog']
        approach = next(item for item in catalog['approaches'] if item['approach_id'] == specification['approach_id'])
        client, episode = self.owner.client_for(role)
        actual = canonical_opendrive_sha256(client.get_world().get_map().to_opendrive())
        if actual != catalog['map_fingerprint']:
            raise ValueError('Live OpenDRIVE differs from reviewed lane catalog')
        if role == 'train':
            if self._map_fingerprint is not None and self._map_fingerprint != actual:
                raise ValueError('Restored TRAIN map fingerprint differs')
            self._map_fingerprint, self._client = actual, client
        plan = deepcopy(self.plan)
        plan['timeout'] = self.configuration['timeout']
        cleanup = {}
        try:
            with self.owner.ambient_lights(client, role) as ambient:
                arrays = (self.capture_fn or capture_dataset_sample)(client, plan, deepcopy(catalog), deepcopy(approach),
                    rig, specification['scene_seed'], specification['signal_state'],
                    lane_negative_valid=asset['masks'][approach['approach_id']].copy(),
                    cleanup_record=cleanup, frame_observer=lambda world, snapshot: CarlaCaptureProvider._observe(self, world, snapshot),
                    **({'recorded_npcs': deepcopy(recorded_npcs)} if recorded_npcs is not None else {}),
                    **({'native_vehicle_lane': True} if getattr(self, 'native_vehicle_lane', False) else {}))
            observation = arrays['metadata'].get('frame_observation', {})
            expected = deepcopy(ambient)
            if approach['signal_opendrive_id'] is not None:
                expected[str(approach['signal_opendrive_id'])] = dict(
                    state=('Red', 'Yellow', 'Green')[specification['signal_state']], frozen=True)
            if (observation.get('snapshot_frame') != int(arrays['snapshot_frame'])
                    or observation.get('world_episode_id') != episode or observation.get('signals') != expected):
                raise ValueError('Captured ambient/controller state or world/frame identity differs')
            case = _two_task_case(arrays, self, role, rig, specification, episode)
            return arrays, case
        except BaseException:
            self.last_failure = dict(specification=deepcopy(specification), cleanup=deepcopy(cleanup))
            raise

    def capture(self, rig, role):
        if role != 'train' or self._closed or self._failed or self._active:
            raise RuntimeError('Two-task fresh provider admits only open TRAIN captures')
        rig = validate_rig(rig, False)
        if not rig:
            raise ValueError('Empty rigs cannot request a fresh observation')
        self._active = True
        try:
            seed = int(self.rng.randint(0, 2**31 - 1))
            self.draw_counter += 1
            local = np.random.RandomState(seed)
            approaches = self.assets['train']['catalog']['approaches']
            approach = approaches[int(local.randint(len(approaches)))]
            scene_id = f'fresh-lane-train-{self.draw_counter:08d}-{seed}'
            spec = dict(scene_id=scene_id, layout_id=scene_id, scene_seed=seed, scene_draw=self.draw_counter,
                        approach_id=approach['approach_id'], signal_state=0 if approach['status'] == 'unique' else -1)
            _, case = self._capture_specification(rig, role, spec)
            return [case]
        except BaseException as error:
            self._failed = True
            self.last_failure = dict(self.last_failure or {}, error=repr(error), scene_draw=self.draw_counter)
            raise
        finally:
            self._active = False

    def close(self):
        if self._active:
            raise RuntimeError('Cannot close a capture in progress')
        self.owner.close()
        self._closed = True


def _lane_development_sources(native=False):
    """Pin owning acquisition/geometry sources, separately from model execution."""
    root = Path(__file__).resolve().parents[1]
    names = ('simulation/fresh.py', 'simulation/carla.py', 'simulation/contracts.py',
             'simulation/labels.py', 'simulation/provider.py', 'data_collection/capture.py',
             'data_collection/collector.py', 'simulation/scene.py', 'camera_design/space.py')
    if native:
        names += ('data_collection/diser_annotations.py',)
    return {name: _file_hash(root / name) for name in names}


def _read_lane_payload(path):
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files if key != 'metadata_json'}
        arrays['metadata'] = json.loads(str(source['metadata_json']))
    return arrays


def _json_arrays(value):
    """Keep simulator evidence numeric and JSON-safe without pickled objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError('Unsupported capture metadata type: ' + type(value).__name__)


def prepare_vehicle_lane_development_bank(output, configuration, owner, *, rig,
                                         scene_seed=1000042, capture_fn=None,
                                         _provider_type=FreshVehicleLaneProvider,
                                         _protocol=VEHICLE_LANE_DEVELOPMENT_PROTOCOL):
    """Capture one lane-qualified VAL layout per reviewed anchor, only when invoked.

    This is a live preparation operation, not an offline qualification. Payloads
    retain same-frame teacher/geometry evidence; replay uses recorded NPC poses.
    A missing completion receipt leaves a failed preparation inadmissible.
    """
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new development-bank output directory')
    if type(scene_seed) is not int or not 0 <= scene_seed < 2**31:
        raise ValueError('Development seed must be a nonnegative int32')
    rig = validate_rig(rig, False)
    if not rig:
        raise ValueError('Development preparation needs a genuine camera rig')
    provider = _provider_type(configuration, capture_owner=owner, capture_fn=capture_fn)
    output.mkdir(parents=True)
    (output / 'INCOMPLETE').write_text('Live development capture and cleanup have not completed.\n')
    entries = []
    close_attempted = False
    try:
        for index, approach in enumerate(provider.assets['design_validation']['catalog']['approaches']):
            spec = dict(scene_id=f'lane-dev-{index:03d}', layout_id=f'lane-dev-{index:03d}',
                        approach_id=approach['approach_id'], scene_seed=scene_seed + index,
                        signal_state=0 if approach['status'] == 'unique' else -1)
            arrays, case = provider._capture_specification(rig, 'design_validation', spec)
            filename = f'layout-{index:03d}.npz'
            excluded = ('metadata',) if getattr(provider, 'native_vehicle_lane', False) else ('metadata', 'teacher_rgb')
            payload = {key: value for key, value in arrays.items() if key not in excluded}
            payload['metadata_json'] = np.array(json.dumps(arrays['metadata'], default=_json_arrays, allow_nan=False))
            np.savez_compressed(output / filename, **payload)
            entries.append(dict(specification=spec, payload=filename, sha256=_file_hash(output / filename)))
        # Successful owned cleanup is required before publishing a usable bank.
        close_attempted = True
        provider.close()
        manifest = dict(protocol=_protocol, configuration=provider.configuration,
            provenance=provider.provenance, source_sha256=_lane_development_sources(getattr(provider, 'native_vehicle_lane', False)),
            maps=dict(train=provider.configuration['map_name'], design_validation=provider.configuration['development_map']),
            evaluation_cohort='reviewed VAL anchors; recorded static layouts; no TEST',
            rig=rig, entries=entries)
        path = output / 'manifest.json'
        path.write_text(json.dumps(manifest, indent=2, default=_json_arrays, allow_nan=False) + '\n')
        (output / 'complete.json').write_text(json.dumps(dict(status='passed',
            manifest_sha256=_file_hash(path), layouts=len(entries))) + '\n')
        (output / 'INCOMPLETE').unlink()
        return path
    except BaseException as error:
        # Preserve the capture failure when cleanup also fails; a failed close is
        # never retried implicitly and cannot publish a completion receipt.
        failure = dict(error=repr(error), cleanup_errors=[], captured_layouts=len(entries))
        if not close_attempted:
            close_attempted = True
            try:
                provider.close()
            except BaseException as cleanup_error:
                failure['cleanup_errors'].append(repr(cleanup_error))
        elif not provider._closed:
            failure['cleanup_errors'].append(repr(error))
        (output / 'failure.json').write_text(json.dumps(failure, indent=2) + '\n')
        raise


def load_vehicle_lane_development_bank(manifest_path, *, _provider_type=FreshVehicleLaneProvider,
                                       _protocol=VEHICLE_LANE_DEVELOPMENT_PROTOCOL):
    """Offline admission of same-frame, reviewed VAL payloads; no historical bank fallback."""
    path = Path(manifest_path).resolve()
    bank = json.loads(path.read_text())
    if bank.get('protocol') != _protocol:
        raise ValueError('Development requires a separately prepared lane-qualified bank')
    digest = _file_hash(path)
    receipt = json.loads((path.parent / 'complete.json').read_text())
    if ((path.parent / 'INCOMPLETE').exists() or receipt != dict(
            status='passed', manifest_sha256=digest, layouts=len(bank['entries']))
            or bank.get('source_sha256') != _lane_development_sources(_protocol == 'diser_aligned_vehicle_lane_development_v1')):
        raise ValueError('Lane development completion, manifest or acquisition source identity differs')
    provider = _provider_type(bank['configuration'])
    try:
        if provider.provenance != bank['provenance'] or bank['maps'] != dict(
                train=provider.configuration['map_name'], design_validation=provider.configuration['development_map']):
            raise ValueError('Development reviewed assets or map partitions changed')
        catalog = provider.assets['design_validation']['catalog']
        expected = {item['approach_id'] for item in catalog['approaches']}
        if ({entry['specification']['approach_id'] for entry in bank['entries']} != expected
                or len(bank['entries']) != len(expected)
                or len({entry['specification']['scene_id'] for entry in bank['entries']}) != len(expected)
                or len({entry['specification']['layout_id'] for entry in bank['entries']}) != len(expected)):
            raise ValueError('Development bank must contain exactly one layout per reviewed VAL anchor')
        for entry in bank['entries']:
            payload = (path.parent / entry['payload']).resolve()
            if not payload.is_relative_to(path.parent) or _file_hash(payload) != entry['sha256']:
                raise ValueError('Lane development payload path/checksum differs')
            arrays = _read_lane_payload(payload)
            spec = entry['specification']
            case = _two_task_case(arrays, provider, 'design_validation', bank['rig'], spec,
                                  arrays['metadata']['frame_observation']['world_episode_id'])
            approach = next(item for item in catalog['approaches'] if item['approach_id'] == spec['approach_id'])
            entry['_geometry'] = _two_task_geometry(arrays, arrays['metadata'], approach)
            entry['_target_sha256'] = {key: hashlib.sha256(value.tobytes()).hexdigest()
                                      for key, value in case['targets'].items()}
            entry['_boxes'] = np.asarray(arrays['vehicle_boxes_ego_carla'])
            if _protocol == DISER_DEVELOPMENT_PROTOCOL:
                # Re-rendered depth can move a boundary cell. The bank fixes
                # both DEV paint and known-cell support across candidate rigs.
                entry['_fixed_lane_bev'] = case['targets']['lane_bev'].copy()
                entry['_fixed_lane_valid'] = case['targets']['lane_valid'].copy()
                entry['_fixed_lane_source_frame'] = int(case['metadata']['snapshot_frame'])
                entry['_fixed_lane_teacher_sha256'] = case['metadata']['lane_teacher_sha256']
        bank['panels'] = {'design_validation': bank['entries']}
        bank['_manifest_sha256'] = digest
        bank['_v3_compatibility'] = dict(protocol=_protocol,
            acquisition_source_sha256=bank['source_sha256'], semantics=provider.provenance['label_protocol'],
            assets=deepcopy(provider.provenance['assets']),
            capture_configuration_sha256=provider.provenance['capture_configuration_sha256'],
            cohort=bank['evaluation_cohort'], replay=(
                'recorded NPCs; exact geometry and vehicle; at most one adjacent replay paint cell differs; frozen bank lane paint and validity'
                if _protocol == DISER_DEVELOPMENT_PROTOCOL else
                'recorded NPCs, checked actual geometry and exact target hashes'))
        return bank
    finally:
        provider.close()


class FreshVehicleLaneDevelopmentProvider:
    """Render held-out recorded layouts at requested rigs with fail-closed matching."""
    kind = 'live'

    def __init__(self, manifest_path, owner, *, capture_fn=None,
                 _provider_type=FreshVehicleLaneProvider, _protocol=VEHICLE_LANE_DEVELOPMENT_PROTOCOL):
        self.bank = load_vehicle_lane_development_bank(manifest_path, _provider_type=_provider_type, _protocol=_protocol)
        self.provider = _provider_type(self.bank['configuration'], capture_owner=owner, capture_fn=capture_fn)
        self.owner, self.partitions = owner, self.provider.partitions
        self.panels = self.bank['panels']
        self.provenance = dict(protocol=_protocol,
                               manifest_sha256=self.bank['_manifest_sha256'],
                               compatibility=self.bank['_v3_compatibility'])
        self._closed = self._failed = self._active = False

    def capture(self, rig, role):
        from av_rig_design.simulation.provider import CarlaCaptureProvider
        if role != 'design_validation' or self._closed or self._failed or self._active:
            raise RuntimeError('Lane development captures are held-out and require an open provider')
        rig = validate_rig(rig, False)
        if not rig:
            raise ValueError('Development replay requires a nonempty rig')
        self._active = True
        try:
            cases = []
            catalog = self.provider.assets[role]['catalog']
            for entry in self.panels[role]:
                spec = entry['specification']
                arrays, case = self.provider._capture_specification(rig, role, spec,
                    recorded_npcs=entry['_geometry']['npcs'])
                approach = next(item for item in catalog['approaches'] if item['approach_id'] == spec['approach_id'])
                actual = _two_task_geometry(arrays, arrays['metadata'], approach)
                expected = entry['_geometry']
                target_keys = (('vehicle_bev',) if '_fixed_lane_valid' in entry
                               else tuple(case['targets']))
                if (not CarlaCaptureProvider._same_geometry(expected, actual)
                        or expected['signal_state'] != actual['signal_state']
                        or expected['ambient_signals'] != actual['ambient_signals']
                        or not np.allclose(entry['_boxes'], arrays['vehicle_boxes_ego_carla'], atol=2e-4, rtol=0)
                        or any(hashlib.sha256(case['targets'][key].tobytes()).hexdigest()
                               != entry['_target_sha256'][key] for key in target_keys)):
                    raise ValueError('Matched lane development actor geometry or fixed targets changed across rigs')
                if '_fixed_lane_valid' in entry:
                    # Validate the replay's native same-frame teacher first,
                    # then use immutable bank paint/support for every DEV rig.
                    frozen_lane = entry['_fixed_lane_bev']
                    replay_lane = case['targets']['lane_bev']
                    frozen_valid = entry['_fixed_lane_valid']
                    replay_valid = case['targets']['lane_valid']
                    if (frozen_lane.shape != replay_lane.shape or frozen_valid.shape != replay_valid.shape
                            or frozen_valid.dtype != np.bool_
                            or np.any(frozen_lane.astype(bool) & ~frozen_valid)):
                        raise ValueError('Frozen development lane paint or support is invalid')
                    changed = np.argwhere(frozen_lane != replay_lane)
                    coordinates = [[int(row), int(column)] for _, _, row, column in changed]
                    replay_paint_sha = hashlib.sha256(replay_lane.tobytes()).hexdigest()
                    if len(changed) > 1:
                        raise ValueError('Replay lane paint changed by more than one BEV cell: '
                            f'count={len(changed)}, first_coordinates={coordinates[:8]}, '
                            f'bank_sha256={entry["_target_sha256"]["lane_bev"]}, '
                            f'replay_sha256={replay_paint_sha}')
                    if len(changed):
                        row, column = coordinates[0]
                        # A single changed cell must border existing paint in
                        # the other mask; a remote new or missing marking fails.
                        other = (replay_lane if frozen_lane[0, 0, row, column]
                                 else frozen_lane)
                        if not other[0, 0, max(0, row-1):row+2,
                                     max(0, column-1):column+2].any():
                            raise ValueError('Replay lane paint changed away from its bank marking: '
                                f'coordinate={coordinates[0]}, '
                                f'bank_sha256={entry["_target_sha256"]["lane_bev"]}, '
                                f'replay_sha256={replay_paint_sha}')
                    metadata = case['metadata']
                    evidence = metadata['lane_evidence']
                    evidence['replay_paint_cells'] = evidence['paint_cells']
                    evidence['replay_known_negative_cells'] = evidence['known_negative_cells']
                    evidence['replay_unknown_cells'] = evidence['unknown_cells']
                    evidence['paint_cells'] = int(frozen_lane.sum())
                    evidence['known_negative_cells'] = int((frozen_valid & ~frozen_lane.astype(bool)).sum())
                    evidence['unknown_cells'] = int((~frozen_valid).sum())
                    evidence['target_source'] = 'frozen_development_bank'
                    metadata.update(lane_target_source='frozen_development_bank',
                        lane_valid_source_frame=entry['_fixed_lane_source_frame'],
                        lane_valid_source_teacher_sha256=entry['_fixed_lane_teacher_sha256'],
                        lane_replay_target_sha256=metadata['lane_target_sha256'],
                        lane_replay_paint_disagreement_cells=len(changed),
                        lane_replay_paint_disagreement_coordinates=coordinates,
                        lane_replay_valid_sha256=metadata['lane_valid_sha256'],
                        lane_replay_valid_cells=int(replay_valid.sum()),
                        lane_replay_valid_disagreement_cells=int(np.count_nonzero(replay_valid ^ frozen_valid)),
                        lane_target_sha256=entry['_target_sha256']['lane_bev'],
                        lane_valid_sha256=entry['_target_sha256']['lane_valid'])
                    case['targets']['lane_bev'] = frozen_lane.copy()
                    case['targets']['lane_valid'] = frozen_valid.copy()
                    validate_capture_case(case, role, self.partitions, self.kind, rig,
                                          supervision='vehicle_lane')
                case['metadata'].update(bank_manifest_sha256=self.bank['_manifest_sha256'],
                    scene_signature=_hash(expected), evaluation_cohort=self.bank['evaluation_cohort'])
                cases.append(case)
            return cases
        except BaseException:
            self._failed = True
            raise
        finally:
            self._active = False

    def capture_extended_validation(self, rig):
        return self.capture(rig, 'design_validation')

    def close(self):
        if self._active:
            raise RuntimeError('Cannot close development capture in progress')
        self.provider.close()
        self._closed = True


# Broad-road two-task acquisition is opt-in. Historical vehicle and reviewed
# anchor profiles retain their original provider, target and checkpoint identity.
DISER_VEHICLE_LANE_PROTOCOL = 'diser_aligned_vehicle_lane_v1'
DISER_DEVELOPMENT_PROTOCOL = 'diser_aligned_vehicle_lane_development_v1'


def _native_lane_case(case, teacher, rig, partitions):
    """Add B+C-native labels from independent same-frame teacher measurements."""
    from av_rig_design.data_collection.diser_annotations import strict_lane_from_teacher
    meta = case['metadata']
    frame = meta['snapshot_frame']
    lane, valid, evidence = strict_lane_from_teacher(teacher, meta['ego_world_pose_carla'], frame)
    case['targets'].update(lane_bev=lane.astype(np.float32)[None], lane_valid=valid[None])
    hashes = {name: hashlib.sha256(np.ascontiguousarray(teacher[name]).tobytes()).hexdigest()
              for name in ('rgb', 'semantic', 'depth_m', 'intrinsics', 'sensor_to_world')}
    meta.update(fresh_scene_protocol=DISER_VEHICLE_LANE_PROTOCOL, task_scope='vehicle_lane',
        vehicle_target_scope='npc_only', lane_status='native_bc_depth_ground_v1',
        lane_source_frame=frame, teacher_frame_ids=[frame] * 3, lane_evidence=evidence,
        lane_teacher_sha256=_hash(hashes), lane_teacher_array_sha256=hashes,
        lane_teacher_world_pose_carla=np.asarray(teacher['sensor_to_world']).tolist(),
        lane_teacher_pose_mode='stationary_teacher_at_initial_ego',
        lane_unknown_policy='unknown cells ignored; no known support yields zero lane score and zero lane loss',
        vehicle_supervision='full_scene_npc_only_same_target_as_reward',
        lane_target_sha256=hashlib.sha256(case['targets']['lane_bev'].tobytes()).hexdigest(),
        lane_valid_sha256=hashlib.sha256(valid.tobytes()).hexdigest())
    meta.pop('auxiliary_tasks', None)
    validate_capture_case(case, meta['role'], partitions, 'live', rig, supervision='vehicle_lane')
    return case


class FreshDiserVehicleLaneProvider(FreshCarlaProvider):
    """Use the verified ordinary-traffic V3 sampler plus a passive lane teacher."""

    def __init__(self, configuration, *, client_factory=None):
        config = deepcopy(configuration)
        protocol = config.pop('protocol', DISER_VEHICLE_LANE_PROTOCOL)
        if protocol != DISER_VEHICLE_LANE_PROTOCOL:
            raise ValueError('Unknown DISeR-aligned acquisition identity')
        config.setdefault('test_map', 'Town04_Opt')
        super().__init__(config, client_factory=client_factory)
        c = self.configuration
        if (c['map_name'], c['development_map'], c['test_map']) != ('Town03_Opt', 'Town05_Opt', 'Town04_Opt'):
            raise ValueError('DISeR-aligned partitions are Town03 TRAIN/Town05 DEV/Town04 reserved TEST')
        if (c['max_spawn_attempts'], c['ego_spawn_clearance'], c['spawn_clearance'], c['warmup_frames']) != (8, .10, .05, 0):
            raise ValueError('Preserve verified eight-attempt ego/.10m, NPC/.05m and one-tick acquisition')
        self.provenance.update(protocol=DISER_VEHICLE_LANE_PROTOCOL,
            label_protocol='npc_only_and_native_bc_lane_depth_ground_v1', supervision='vehicle_lane',
            ego_support='all Town03 generated road waypoints at 1m spacing; projected driving waypoint',
            teacher=dict(width=2048, height=2048, height_m=60., fov=90., depth='optical_z',
                         pose='stationary above initial ego; measured current ego and teacher transforms'),
            unknown_lane='preserve unknown mask and zero score; never resample sparse lane scenes')
        self.provenance['capture_configuration_sha256'] = _hash(self.provenance)

    def _client_options(self):
        return dict(lane_teacher=True)

    def _complete_case(self, case, record, rig):
        if case['metadata'].get('actual_npcs') != 15:
            raise ValueError('DISeR-aligned TRAIN requires exactly 15 admitted NPCs')
        return _native_lane_case(case, record['lane_teacher'], rig, self.partitions)


class _DiserDevelopmentCapture(FreshVehicleLaneProvider):
    """Reuse fixed reviewed DEV poses for matched rigs, with native B+C targets.

    Anchor catalogs fix the evaluation arrangements only; their location-specific
    lane-negative masks never enter this protocol's target construction.
    """
    native_vehicle_lane = True

    def __init__(self, configuration, **kwargs):
        # Validate the complete acquisition settings, then adapt only the static
        # DEV owner's catalog inputs. No TRAIN observations use this class.
        fresh = FreshDiserVehicleLaneProvider(configuration)
        c = fresh.configuration
        compatible = {key: c[key] for key in ('map_name', 'development_map', 'test_map',
                                               'seed', 'host', 'port', 'tm_port', 'timeout')}
        super().__init__(compatible, **kwargs)
        self.configuration = dict(fresh.configuration, protocol=DISER_VEHICLE_LANE_PROTOCOL)
        self.provenance.update(protocol=DISER_VEHICLE_LANE_PROTOCOL,
            label_protocol='npc_only_and_native_bc_lane_depth_ground_v1',
            supervision='vehicle_lane', scene_behavior='fixed four DEV anchors; recorded static NPC replay',
            lane_negative_support='native same-frame B+C teacher; reviewed anchor masks unused',
            train_acquisition=fresh.provenance)
        self.provenance['capture_configuration_sha256'] = _hash(self.provenance)

    def capture(self, rig, role):
        raise RuntimeError('Fixed evaluation capture is not a TRAIN provider')


def _native_development_case(arrays, provider, role, rig, specification, episode):
    """Verify saved/replayed native targets from raw teacher and NPC geometry."""
    from av_rig_design.data_collection.diser_annotations import corrected_vehicle_bev
    frame = int(arrays['snapshot_frame'])
    meta = deepcopy(arrays['metadata'])
    if (meta.get('vehicle_label_scope') != 'npc_only' or meta.get('snapshot_frame') != frame
            or not np.array_equal(arrays['rgb_frame_ids'], [frame] * len(rig))
            or int(arrays['teacher_frame']) != frame
            or meta.get('scene_seed') != specification['scene_seed']
            or meta.get('approach_id') != specification['approach_id']
            or not np.allclose(arrays['rig_configuration'], rig, atol=1e-8, rtol=0)):
        raise ValueError('Native development frame, rig, scene or target scope differs')
    asset = provider.assets[role]
    reviewed = asset['review']['approaches'][specification['approach_id']]
    if (meta.get('map_name') != asset['catalog']['map_name']
            or meta.get('map_fingerprint') != asset['catalog']['map_fingerprint']
            or meta.get('label_frame') != frame or meta.get('lane_source_frame') != frame
            or not np.allclose(arrays['ego_world_pose_carla'], reviewed['pose'], atol=2e-4, rtol=0)
            or any(not np.array_equal(arrays[key], [frame] * len(rig))
                   for key in ('semantic_frame_ids', 'depth_frame_ids'))):
        raise ValueError('Native development map, fixed ego pose or annotation frames differ')
    boxes = np.asarray(arrays['npc_vehicle_boxes_ego_carla']).reshape(-1, 4, 8)
    vehicle = corrected_vehicle_bev(boxes).astype(np.float32)[None]
    if (not np.array_equal(vehicle[0], arrays['bev'])
            or not np.array_equal(boxes, arrays['vehicle_boxes_ego_carla'])
            or meta.get('cleanup', {}).get('completed') is not True
            or meta.get('cleanup', {}).get('cleanup_errors')):
        raise ValueError('Native development NPC-only target or cleanup differs')
    teacher = dict(rgb=arrays['teacher_rgb'], semantic=arrays['teacher_semantic_ids'],
        depth_m=arrays['teacher_depth_m'], intrinsics=arrays['teacher_intrinsics'],
        sensor_to_world=arrays['teacher_sensor_to_world'], frame=frame, rgb_frame=frame,
        semantic_frame=frame, depth_frame=frame, depth_convention=meta['teacher_depth_convention'],
        roadline_tag=meta['roadline_tag'], road_tag=meta['road_semantic_tag'],
        nonpaint_ground_tags=meta['native_ground_tags'])
    approach = next(a for a in provider.assets[role]['catalog']['approaches']
                    if a['approach_id'] == specification['approach_id'])
    meta.update(specification, role=role, split='val', world_episode_id=episode,
        calibration_frame=frame, rgb_frame_ids=[frame] * len(rig),
        ego_world_pose_carla=np.asarray(arrays['ego_world_pose_carla']).tolist(),
        rig_configuration=deepcopy(rig), scene_signature=_hash(_two_task_geometry(arrays, meta, approach)),
        capture_configuration_sha256=provider.provenance['capture_configuration_sha256'],
        vehicle_mask_sha256=hashlib.sha256(vehicle.tobytes()).hexdigest(),
        vehicle_positive_cells=int(np.count_nonzero(vehicle)))
    case = dict(inputs=dict(image=arrays['image'].astype(np.float32)[None] / 255.,
        intrinsics=arrays['intrinsics'].astype(np.float32)[None],
        extrinsics=arrays['extrinsics'].astype(np.float32)[None]), targets=dict(vehicle_bev=vehicle), metadata=meta)
    case = _native_lane_case(case, teacher, rig, provider.partitions)
    if (not np.array_equal(case['targets']['lane_bev'][0], arrays['lane_bev'])
            or not np.array_equal(case['targets']['lane_valid'][0], arrays['lane_valid'])):
        raise ValueError('Native development lane labels differ from current teacher reconstruction')
    return case


def prepare_diser_vehicle_lane_development_bank(output, configuration, owner, *, rig,
                                                scene_seed=1000042, capture_fn=None):
    """Prepare fixed DEV replay using the common native teacher/NPC-only targets."""
    return prepare_vehicle_lane_development_bank(output, configuration, owner, rig=rig,
        scene_seed=scene_seed, capture_fn=capture_fn, _provider_type=_DiserDevelopmentCapture,
        _protocol=DISER_DEVELOPMENT_PROTOCOL)


def load_diser_vehicle_lane_development_bank(manifest_path):
    return load_vehicle_lane_development_bank(manifest_path, _provider_type=_DiserDevelopmentCapture,
                                              _protocol=DISER_DEVELOPMENT_PROTOCOL)


class FreshDiserVehicleLaneDevelopmentProvider(FreshVehicleLaneDevelopmentProvider):
    """Match native DEV geometry and paint with fixed bank scoring support."""
    def __init__(self, manifest_path, owner, *, capture_fn=None):
        super().__init__(manifest_path, owner, capture_fn=capture_fn,
            _provider_type=_DiserDevelopmentCapture, _protocol=DISER_DEVELOPMENT_PROTOCOL)
