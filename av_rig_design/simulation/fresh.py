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
            traffic_cache_dir=self._traffic_cache, ego_spawn_clearance=c['ego_spawn_clearance'])
        from av_rig_design.simulation.labels import canonical_opendrive_sha256
        actual = canonical_opendrive_sha256(self._client.world.get_map().to_opendrive())
        if self._map_fingerprint is not None and self._map_fingerprint != actual:
            self._client.close()
            raise ValueError('Restored TRAIN map OpenDRIVE fingerprint differs')
        self._map_fingerprint = actual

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
            validate_capture_case(case, 'train', self.partitions, self.kind, rig, supervision='vehicle')
            return [case]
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
