"""Live three-task capture with fixed reviewed panels and an explicit world owner.

This module neither launches nor kills CARLA and never writes dataset files.
The existing capture function owns ticks and per-case actor/sensor cleanup.
"""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path
from time import monotonic

import numpy as np


ROLES = {'train': 'train', 'design_validation': 'val'}
PHASES = ('Red', 'Yellow', 'Green')


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _empty_async(world):
    """Refuse occupied or independently ticked worlds before any map/state change."""
    if world.get_settings().synchronous_mode or any(
            actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for actor in world.get_actors()):
        raise RuntimeError('Live provider requires its exclusively owned empty asynchronous world')


def _light_records(world):
    records = {}
    for light in world.get_actors().filter('traffic.traffic_light'):
        identifier = str(light.get_opendrive_id())
        if identifier in records:
            raise RuntimeError('Traffic-light OpenDRIVE identities must be unique')
        records[identifier] = dict(state=str(light.get_state()).split('.')[-1],
                                   frozen=bool(light.is_frozen()))
    return records


class ExclusiveCarlaOwner:
    """Use an explicitly allocated server; map loads are guarded, never implicit ownership.

    Construction performs no RPC. The caller owns the server process throughout.
    Port 2040 and its adjacent collection endpoints are deliberately excluded.
    """

    def __init__(self, host, port, maps, *, owned=False, timeout=30., client_factory=None):
        if not isinstance(port, Integral) or isinstance(port, bool) or not 1 <= port <= 65533:
            raise ValueError('CARLA RPC port must be an integer in 1..65533')
        port = int(port)
        if owned is not True or any(endpoint in (2040, 2041, 2042) for endpoint in range(port, port + 3)):
            raise ValueError('Allocate an exclusive non-collection CARLA endpoint explicitly')
        if set(maps) != set(ROLES):
            raise ValueError('Declare TRAIN/design-validation maps')
        if isinstance(timeout, bool) or not isinstance(timeout, Real) or not np.isfinite(timeout) or timeout <= 0:
            raise ValueError('CARLA timeout must be a finite positive real number')
        self.host, self.port, self.maps, self.timeout = host, int(port), dict(maps), float(timeout)
        self.client_factory = client_factory
        self.client, self.closed, self.active, self.unverified = None, False, False, False

    def client_for(self, role):
        if role not in ROLES or self.closed or self.active or self.unverified:
            raise RuntimeError('Invalid or concurrent live capture ownership request')
        if self.client is None:
            factory = self.client_factory
            if factory is None:
                import carla
                factory = carla.Client
            self.client = factory(self.host, self.port)
            self.client.set_timeout(self.timeout)
        if self.client.get_server_version() != '0.9.15':
            raise RuntimeError('The verified live provider requires CARLA 0.9.15')
        world = self.client.get_world()
        _empty_async(world)
        if world.get_map().name.split('/')[-1] != self.maps[role]:
            world = self.client.load_world(self.maps[role])
        _empty_async(world)
        if world.get_map().name.split('/')[-1] != self.maps[role]:
            raise RuntimeError('CARLA did not load the declared role map')
        return self.client, world.id

    def _confirm_lights(self, world, expected, *, flags_only=False):
        """Observe asynchronous command completion passively; never call world.tick."""
        deadline = monotonic() + self.timeout
        while True:
            observed = _light_records(world)
            matches = (set(observed) == set(expected) and all(
                observed[key]['frozen'] == value['frozen'] for key, value in expected.items()))
            if matches and (flags_only or observed == expected):
                return
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise RuntimeError('Ambient signal state restoration/readback did not converge')
            world.wait_for_tick(min(remaining, 1.))

    @contextmanager
    def ambient_lights(self, client, role):
        """Freeze a declared red nuisance-light baseline, then restore prior states."""
        if role not in ROLES or self.active or self.closed or self.unverified:
            raise RuntimeError('Only one capture may own ambient signal state')
        world = client.get_world()
        _empty_async(world)
        lights = list(world.get_actors().filter('traffic.traffic_light'))
        original = _light_records(world)
        flags = {value['frozen'] for value in original.values()}
        if len(flags) > 1:
            raise RuntimeError('Global CARLA freeze cannot restore mixed original freeze flags')
        self.active = True
        primary = None
        try:
            if lights:
                lights[0].freeze(True)
                import carla
                for light in lights:
                    light.set_state(carla.TrafficLightState.Red)
            baseline = {key: dict(state='Red', frozen=True) for key in original}
            self._confirm_lights(world, baseline)
            yield baseline
            _empty_async(world)
            self._confirm_lights(world, baseline)
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                if lights:
                    import carla
                    for light in lights:
                        light.set_state(getattr(carla.TrafficLightState,
                                                original[str(light.get_opendrive_id())]['state']))
                    frozen_original = {key: dict(value, frozen=True) for key, value in original.items()}
                    self._confirm_lights(world, frozen_original)
                    lights[0].freeze(next(iter(flags)))
                    # Once clocks resume, colors may advance legitimately. Elapsed
                    # phase is not restored; verify colors while frozen, then flags.
                    self._confirm_lights(world, original, flags_only=True)
            except BaseException as cleanup_error:
                self.unverified = True
                self.last_cleanup_error = repr(cleanup_error)
                raise RuntimeError('Ambient-light restoration failed: ' + repr(cleanup_error)) from (primary or cleanup_error)
            finally:
                self.active = False

    def close(self):
        if self.active:
            raise RuntimeError('Cannot close a world owner during an active capture')
        if self.unverified:
            raise RuntimeError('Ambient-light restoration remains unverified: ' +
                               getattr(self, 'last_cleanup_error', 'unknown restoration failure'))
        if self.client is not None:
            _empty_async(self.client.get_world())
        self.closed = True


def _read_assets(dataset_root, plan_path=None):
    """Read approved TRAIN/VAL configuration, catalogs and negative ROIs only."""
    from av_rig_design.simulation.labels import load_dataset_plan
    root = Path(dataset_root)
    plan_path = Path(plan_path) if plan_path else root / 'generation_config.yaml'
    plan = load_dataset_plan(plan_path)
    assets, provenance = {}, dict(plan_sha256=_file_hash(plan_path), dataset_root=str(root.resolve()))
    for role, split in ROLES.items():
        catalog_path = root / 'catalogs' / (split + '.json')
        review_path = root / 'reviews' / split / 'review.json'
        catalog, review = json.loads(catalog_path.read_text()), json.loads(review_path.read_text())
        if (catalog.get('split') != split or catalog.get('map_name') != plan['splits'][split]['map_name']
                or review.get('status') != 'passed_scoped_lane_geometry_review'
                or review.get('split') != split or review.get('map_fingerprint') != catalog['map_fingerprint']
                or review.get('catalog_sha256') != _hash(catalog)):
            raise ValueError('Lane review must approve the unchanged role map/catalog')
        masks = {}
        for approach in catalog['approaches']:
            entry = review['approaches'][approach['approach_id']]
            path = review_path.parent / entry['path']
            if not path.resolve().is_relative_to(review_path.parent.resolve()) or _file_hash(path) != entry['sha256']:
                raise ValueError('Reviewed lane ROI path/checksum differs')
            mask = np.load(path, allow_pickle=False)
            if mask.shape != (200, 200) or mask.dtype != bool or mask.sum() < 2000:
                raise ValueError('Reviewed lane ROI must retain at least 2000 boolean cells')
            masks[approach['approach_id']] = mask
        assets[role] = dict(catalog=catalog, masks=masks)
        provenance[role] = dict(catalog_sha256=_file_hash(catalog_path), review_sha256=_file_hash(review_path))
    return plan, assets, provenance


class _PinnedCarlaOwner(ExclusiveCarlaOwner):
    """Use an already loaded world and refuse any map switch during capture."""

    def client_for(self, role):
        if role not in ROLES or self.closed or self.active or self.unverified:
            raise RuntimeError('Invalid or concurrent fixed-map capture request')
        if self.client is None:
            factory = self.client_factory
            if factory is None:
                import carla
                factory = carla.Client
            self.client = factory(self.host, self.port)
            self.client.set_timeout(self.timeout)
        if self.client.get_server_version() != '0.9.15':
            raise RuntimeError('The fixed-map provider requires CARLA 0.9.15')
        world = self.client.get_world()
        _empty_async(world)
        if world.get_map().name.rsplit('/', 1)[-1] != self.maps[role]:
            raise RuntimeError(f'Expected preloaded {role} map {self.maps[role]}')
        return self.client, world.id


class FixedMapCarlaOwners:
    """Route each panel to its own exclusively owned, preloaded server."""

    def __init__(self, host, port, validation_port, maps, *, owned, timeout=30., client_factory=None):
        # Each RPC endpoint reserves its adjacent streaming/secondary ports too.
        if (not isinstance(validation_port, Integral) or isinstance(validation_port, bool)
                or not isinstance(port, Integral) or isinstance(port, bool)
                or abs(validation_port - port) < 3):
            raise ValueError('Fixed-map servers require separate three-port blocks')
        self.owners = {
            'train': _PinnedCarlaOwner(host, port, maps, owned=owned,
                                     timeout=timeout, client_factory=client_factory),
            'design_validation': _PinnedCarlaOwner(host, validation_port, maps, owned=owned,
                                                 timeout=timeout, client_factory=client_factory),
        }

    def client_for(self, role):
        return self.owners[role].client_for(role)

    def ambient_lights(self, client, role):
        return self.owners[role].ambient_lights(client, role)

    def close(self):
        try:
            self.owners['train'].close()
        finally:
            self.owners['design_validation'].close()


class CarlaCaptureProvider:
    """Capture fixed matched panels through the existing synchronized label path."""

    kind = 'live'

    @classmethod
    def from_dataset(cls, dataset_root, panels, capture_owner, *, plan_path=None, single_cam=False,
                     canonical_annotations=None, sensor_receive_timeout=None, sensor_diagnostics=None):
        plan, assets, provenance = _read_assets(dataset_root, plan_path)
        return cls(plan, assets, panels, capture_owner, provenance=provenance, single_cam=single_cam,
                   canonical_annotations=canonical_annotations, sensor_receive_timeout=sensor_receive_timeout,
                   sensor_diagnostics=sensor_diagnostics)

    def __init__(self, plan, assets, panels, capture_owner, *, provenance, single_cam=False, capture_fn=None,
                 canonical_annotations=None, sensor_receive_timeout=None, sensor_diagnostics=None):
        if set(assets) != set(ROLES) or set(panels) != set(ROLES):
            raise ValueError('Declare only separate TRAIN and design-validation capture panels')
        if any(not callable(getattr(capture_owner, method, None))
               for method in ('client_for', 'ambient_lights', 'close')):
            raise ValueError('A sole lifecycle and ambient-light owner is required')
        if sensor_receive_timeout is not None and (
                isinstance(sensor_receive_timeout, bool) or not isinstance(sensor_receive_timeout, Real)
                or not np.isfinite(sensor_receive_timeout) or sensor_receive_timeout <= 0):
            raise ValueError('Sensor receive timeout must be a finite positive number')
        if sensor_diagnostics is not None and not callable(sensor_diagnostics):
            raise ValueError('Sensor diagnostics must be a callable or None')
        self.plan, self.assets, self.panels = deepcopy(plan), deepcopy(assets), deepcopy(panels)
        self.owner, self.single_cam, self.capture_fn = capture_owner, bool(single_cam), capture_fn
        # Runtime transport settings do not alter the frozen data contract or its
        # canonical provenance. The runner records an opted-in budget separately.
        self.sensor_receive_timeout, self.sensor_diagnostics = sensor_receive_timeout, sensor_diagnostics
        self.canonical_annotations, self.canonical_contract = None, None
        self._closed, self._failed, self._layouts = False, False, {}
        self.partitions = {role: [] for role in ROLES}
        self.partitions['test'] = []  # No TEST assets or capture path is opened here.
        # Fixed scene specifications counterbalance phases without filtering camera views.
        for role, cases in self.panels.items():
            catalog = self.assets[role]['catalog']
            approaches = {item['approach_id']: item for item in catalog['approaches']}
            if (catalog['split'] != ROLES[role] or not cases
                    or catalog['map_name'] != self.plan['splits'][ROLES[role]]['map_name']):
                raise ValueError('Panel and catalog role disagree')
            for identifier in approaches:
                mask = self.assets[role]['masks'].get(identifier)
                if not isinstance(mask, np.ndarray) or mask.shape != (200, 200) or mask.dtype != bool or mask.sum() < 2000:
                    raise ValueError('Every panel catalog approach needs its checked boolean lane ROI')
                mask.setflags(write=False)
            groups, identities = {}, set()
            for case in cases:
                if (set(case) != {'scene_id', 'layout_id', 'approach_id', 'scene_seed', 'signal_state'}
                        or not all(isinstance(case[key], str) and case[key]
                                   for key in ('scene_id', 'layout_id', 'approach_id'))
                        or case['scene_id'] in identities or case['approach_id'] not in approaches
                        or type(case['scene_seed']) is not int or case['scene_seed'] < 0
                        or type(case['signal_state']) is not int):
                    raise ValueError('Invalid fixed panel scene specification')
                identities.add(case['scene_id'])
                approach = approaches[case['approach_id']]
                if (approach['status'] == 'unique' and case['signal_state'] not in (0, 1, 2)
                        or approach['status'] == 'absent' and case['signal_state'] != -1
                        or approach['status'] not in ('unique', 'absent')):
                    raise ValueError('Panel signal phase and governing association disagree')
                key = catalog['map_fingerprint'], approach['junction_id']
                if key not in self.partitions[role]:
                    self.partitions[role].append(key)
                groups.setdefault(case['layout_id'], []).append(case)
            for group in groups.values():
                if len({(case['approach_id'], case['scene_seed']) for case in group}) != 1:
                    raise ValueError('Matched phase variants must share their anchor and scene seed')
                phases = sorted(case['signal_state'] for case in group)
                if phases not in ([0, 1, 2], [-1]):
                    raise ValueError('Each governed layout needs matched R/Y/G; absence is one explicit case')
        if set(self.partitions['train']) & set(self.partitions['design_validation']):
            raise ValueError('TRAIN and design-validation intersections must be disjoint')
        asset_hashes = {role: dict(catalog=_hash(asset['catalog']), masks={
            identifier: hashlib.sha256(mask.tobytes()).hexdigest() for identifier, mask in asset['masks'].items()})
            for role, asset in self.assets.items()}
        self.provenance = dict(provenance, provider='synchronized_carla_three_task', plan_sha256=_hash(self.plan),
                               asset_sha256=_hash(asset_hashes),
                               panel_sha256=_hash(self.panels), single_cam=self.single_cam,
                               ambient_signal_policy='all red/frozen baseline; captured-frame readback; restore colors while frozen then original freeze flags, not elapsed phase',
                               matching='actual static scene and exact targets; no seed-only guarantee')
        # Canonical annotations must be prepared and pinned before any candidate.
        # They are an explicit lane-supervision protocol, never a failure fallback.
        if canonical_annotations is not None:
            from av_rig_design.simulation.annotations import CanonicalLaneTargets
            self.canonical_annotations = CanonicalLaneTargets(canonical_annotations,
                                                               expected_provenance=self.provenance)
            self.canonical_contract = deepcopy(self.canonical_annotations.contract)
            expected_keys = {role + ':' + case['layout_id'] for role, cases in self.panels.items() for case in cases}
            if set(self.canonical_contract['entries']) != expected_keys:
                raise ValueError('Canonical annotations must cover exactly the declared development layouts')
            self.provenance.update(target_protocol='canonical_static_lane_v1',
                                   canonical_manifest_sha256=self.canonical_contract['manifest_sha256'])

    def _rig(self, rig):
        """Keep the native A/B domains; never expand, clamp or substitute requested cameras."""
        from av_rig_design.camera_design.space import validate_rig
        return np.asarray(validate_rig(rig, self.single_cam), np.float64)

    def _observe(self, world, snapshot):
        """Read actual nuisance/controller state on the admitted frame; never tick."""
        return dict(snapshot_frame=int(snapshot.frame), world_episode_id=world.id,
                    signals=_light_records(world))

    @staticmethod
    def _geometry(arrays, metadata, approach):
        """Exclude ephemeral actor IDs while retaining measured physical scene state."""
        return dict(ego_pose=np.asarray(arrays['ego_world_pose_carla']).tolist(),
                    ego_blueprint=metadata['ego_blueprint'], ego_color=metadata['ego_color'],
                    npcs=[dict(blueprint=actor['blueprint'], color=actor['color'],
                               pose=actor['world_pose_carla']) for actor in metadata['npc_actors']],
                    weather=metadata['weather'], world_settings=metadata['world_settings'],
                    static_geometry=metadata['static_vehicle_geometry_sha256'],
                    governing_opendrive_id=approach['signal_opendrive_id'])

    @staticmethod
    def _same_geometry(first, current):
        # Sub-millimetre pose readback tolerance follows the existing raw pose check.
        if (any(first[key] != current[key] for key in
                ('ego_blueprint', 'ego_color', 'weather', 'world_settings', 'static_geometry', 'governing_opendrive_id'))
                or not np.allclose(first['ego_pose'], current['ego_pose'], atol=2e-4, rtol=0)
                or len(first['npcs']) != len(current['npcs'])):
            return False
        return all(a['blueprint'] == b['blueprint'] and a['color'] == b['color']
                   and np.allclose(a['pose'], b['pose'], atol=2e-4, rtol=0)
                   for a, b in zip(first['npcs'], current['npcs']))

    def _canonical_lane(self, arrays, metadata, geometry, layout_key, role, episode, frame):
        """Transfer a verified static annotation only onto its unchanged physical scene.

        Vehicle and signal truth remain current-frame measurements. Lane validity
        denotes fixed annotation support, not current teacher visibility.
        """
        entry = self.canonical_contract['entries'][layout_key]
        boxes = np.asarray(arrays['vehicle_boxes_ego_carla']).reshape(-1, 4, 8)
        expected_boxes = np.asarray(entry['vehicle_boxes_ego_carla']).reshape(-1, 4, 8)
        vehicle_digest = hashlib.sha256(np.asarray(arrays['bev'], np.float32)[None].tobytes()).hexdigest()
        if (entry['role'] != role or entry['partition'] != [metadata['map_fingerprint'], metadata['junction_id']]
                or not self._same_geometry(entry['geometry'], geometry)
                or boxes.shape != expected_boxes.shape or not np.allclose(boxes, expected_boxes, atol=2e-4, rtol=0)
                or vehicle_digest != entry['target_sha256']['vehicle_bev']):
            raise ValueError('Current geometry or vehicle truth differs from canonical layout: ' + layout_key)
        labels = self.canonical_annotations.targets_for(layout_key)
        lane, valid = labels['lane_bev'], labels['lane_valid']
        # Preserve fresh teacher evidence as an audit; it cannot change the pinned labels.
        audit = {key: dict(frame=frame, world_episode_id=episode,
                          sha256=hashlib.sha256(np.asarray(arrays[key]).tobytes()).hexdigest(),
                          changed_cells=int(np.count_nonzero(np.asarray(arrays[key]) != target)))
                 for key, target in (('lane_bev', lane), ('lane_valid', valid))}
        # Coverage at the top level describes the delivered targets; current
        # renderer-derived paint/coverage stays explicitly in the fresh audit.
        for key in ('paint', 'lane_coverage'):
            if key in metadata:
                audit[key] = metadata.pop(key)
        from av_rig_design.simulation.labels import lane_coverage
        metadata.update(target_protocol='canonical_static_lane_v1', lane_source_frame=entry['source_frame'],
            ego_world_pose_carla=np.asarray(arrays['ego_world_pose_carla']).tolist(), fresh_lane_teacher=audit,
            lane_coverage=lane_coverage(lane[0], valid[0]), lane_status='canonical_reference_support',
            lane_validity_semantics='support verified under the fixed annotation configuration',
            lane_annotation=dict(contract_sha256=self.canonical_contract['manifest_sha256'], key=layout_key,
                source_frame=entry['source_frame'], source_world_episode_id=entry['source_world_episode_id'],
                ego_pose_carla=deepcopy(entry['ego_pose_carla']), annotation_id=entry['annotation_id']))
        return dict(arrays, lane_bev=lane, lane_valid=valid)

    def capture(self, rig, role):
        if role not in ROLES or self._closed or self._failed:
            raise RuntimeError('Only open TRAIN/design-validation providers may capture')
        rig = self._rig(rig)
        try:
            return self._capture(rig, role)
        except BaseException:
            self._failed = True
            raise

    def _capture(self, rig, role):
        from av_rig_design.simulation.labels import canonical_opendrive_sha256
        from av_rig_design.simulation.contracts import rig_calibration, _visibility_group
        capture_fn = self.capture_fn
        if capture_fn is None:
            from av_rig_design.data_collection.capture import capture_dataset_sample
            capture_fn = capture_dataset_sample
        client, episode = self.owner.client_for(role)
        world = client.get_world()
        catalog = self.assets[role]['catalog']
        if (world.id != episode or world.get_map().name.split('/')[-1] != catalog['map_name']
                or canonical_opendrive_sha256(world.get_map().to_opendrive()) != catalog['map_fingerprint']):
            raise RuntimeError('World identity or map geometry differs from its frozen role catalog')
        approaches = {item['approach_id']: item for item in catalog['approaches']}
        cases = []
        for spec in self.panels[role]:
            approach = approaches[spec['approach_id']]
            mask = self.assets[role]['masks'][spec['approach_id']]
            layout_key = role + ':' + spec['layout_id']
            capture_options = {}
            if self.sensor_receive_timeout is not None:
                capture_options['sensor_receive_timeout'] = self.sensor_receive_timeout
            if self.sensor_diagnostics is not None:
                def record_sensor(event, role=role, scene=spec['scene_id'], layout=spec['layout_id']):
                    self.sensor_diagnostics(dict(event, role=role, scene_id=scene, layout_id=layout))
                capture_options['sensor_diagnostics'] = record_sensor
            if self.canonical_annotations is not None:
                # Replay the saved actors instead of indexing mutable CARLA lists.
                capture_options['recorded_npcs'] = deepcopy(
                    self.canonical_contract['entries'][layout_key]['geometry']['npcs'])
            with self.owner.ambient_lights(client, role) as ambient:
                arrays = capture_fn(client, deepcopy(self.plan), deepcopy(catalog), deepcopy(approach),
                    rig.tolist(), spec['scene_seed'], spec['signal_state'], lane_negative_valid=mask.copy(),
                    frame_observer=self._observe, **capture_options)
            metadata = deepcopy(arrays['metadata'])
            frame = int(arrays['snapshot_frame'])
            observation = metadata.get('frame_observation')
            expected_lights = deepcopy(ambient)
            governing = approach['signal_opendrive_id']
            if governing is not None:
                governing = str(governing)
                if governing not in expected_lights:
                    raise ValueError('Governing controller is absent from captured signal inventory')
                expected_lights[governing] = dict(state=PHASES[spec['signal_state']], frozen=True)
            if (not isinstance(observation, dict) or observation.get('snapshot_frame') != frame
                    or observation.get('world_episode_id') != episode or observation.get('signals') != expected_lights):
                raise ValueError('Captured-frame signal state/freeze/world proof disagrees')
            count = len(rig)
            K, E = rig_calibration(rig)
            if (np.asarray(arrays['image']).shape != (count, 3, 224, 400)
                    or np.asarray(arrays['image']).dtype != np.uint8
                    or not np.allclose(arrays['intrinsics'], K[0], atol=1e-3, rtol=1e-5)
                    or not np.allclose(arrays['extrinsics'], E[0], atol=1e-3, rtol=0)
                    or not np.array_equal(arrays['rgb_frame_ids'], np.full(count, frame))
                    or any(metadata.get(key) != frame for key in ('label_frame', 'signal_frame', 'lane_source_frame'))
                    or not np.allclose(arrays['rig_configuration'], rig, atol=1e-8, rtol=0)):
                raise ValueError('Live rig RGB, calibration or synchronized supervision differs')
            if (bool(arrays['signal_eligible']) != (governing is not None)
                    or int(arrays['signal_state']) != spec['signal_state']):
                raise ValueError('Captured signal targets differ from the fixed panel')
            # Validate raw labels before dtype conversion; unknown is never background.
            for key in ('bev', 'lane_bev'):
                mask_value = np.asarray(arrays[key])
                if mask_value.shape != (1, 200, 200) or mask_value.dtype != np.uint8 or not np.isin(mask_value, [0, 1]).all():
                    raise ValueError('Live vehicle/lane targets must be binary uint8 on the shared grid')
            valid = np.asarray(arrays['lane_valid'])
            if (valid.shape != (1, 200, 200) or valid.dtype != bool
                    or np.any(np.asarray(arrays['lane_bev'])[~valid])):
                raise ValueError('Live lane validity must preserve unknown cells')
            if (np.asarray(arrays['signal_state']).shape != () or np.asarray(arrays['signal_state']).dtype != np.int64
                    or np.asarray(arrays['signal_eligible']).shape != () or np.asarray(arrays['signal_eligible']).dtype != bool):
                raise ValueError('Live signal targets must be scalar int64/bool')
            # Direct capture-matrix users receive the same signal admission as Gym.
            eligible = bool(arrays['signal_eligible'])
            association = metadata.get('signal_association')
            expected_state = PHASES[spec['signal_state']] if eligible else None
            if (not isinstance(association, dict) or association.get('status') != approach['status']
                    or metadata.get('signal_presence_valid') is not True
                    or metadata.get('signal_presence') is not eligible
                    or metadata.get('actual_signal_state') != expected_state):
                raise ValueError('Captured governing association, presence or state readback differs')
            _visibility_group(metadata, count, eligible)
            geometry = self._geometry(arrays, metadata, approach)
            if self.canonical_annotations is not None:
                arrays = self._canonical_lane(arrays, metadata, geometry, layout_key, role, episode, frame)
            target_hashes = {key: hashlib.sha256(np.asarray(arrays[key]).tobytes()).hexdigest()
                             for key in ('bev', 'lane_bev', 'lane_valid')}
            proof = dict(geometry=geometry, targets=target_hashes)
            if layout_key in self._layouts:
                baseline = self._layouts[layout_key]
                geometry_matches = self._same_geometry(baseline['geometry'], geometry)
                changed_masks = [key for key in target_hashes if baseline['targets'][key] != target_hashes[key]]
                if not geometry_matches or changed_masks:
                    raise ValueError('Actual matched scene geometry or camera-independent masks changed: '
                                     + layout_key + ', geometry_matches=' + str(geometry_matches)
                                     + ', changed_masks=' + repr(changed_masks)
                                     + ', scene_id=' + spec['scene_id'] + ', cameras=' + str(count)
                                     + ', frame=' + str(frame))
            else:
                self._layouts[layout_key] = deepcopy(proof)
            # Reuse the baseline signature only after actual-state and exact-mask checks.
            signature = _hash(dict(layout=self._layouts[layout_key], signal_state=spec['signal_state'],
                                   captured_signals=expected_lights))
            metadata.update(split=ROLES[role], role=role, scene_id=spec['scene_id'],
                layout_id=spec['layout_id'], scene_seed=spec['scene_seed'], scene_signature=signature,
                rig_configuration=rig.tolist(), world_episode_id=episode, calibration_frame=frame,
                rgb_frame_ids=np.asarray(arrays['rgb_frame_ids']).tolist())
            inputs = dict(image=arrays['image'].astype(np.float32)[None] / 255.,
                          intrinsics=arrays['intrinsics'].astype(np.float32)[None],
                          extrinsics=arrays['extrinsics'].astype(np.float32)[None])
            targets = dict(vehicle_bev=np.asarray(arrays['bev'], np.float32)[None],
                           lane_bev=np.asarray(arrays['lane_bev'], np.float32)[None],
                           lane_valid=np.asarray(arrays['lane_valid'], bool)[None],
                           signal_state=np.array([int(arrays['signal_state'])], np.int64),
                           signal_eligible=np.array([bool(arrays['signal_eligible'])], bool))
            cases.append(dict(inputs=inputs, targets=targets, metadata=metadata))
        return cases

    def state_dict(self):
        return dict(format_version=1, provenance=deepcopy(self.provenance),
                    layouts=deepcopy(self._layouts), closed=self._closed, failed=self._failed)

    def load_state_dict(self, state):
        if (self._closed or self._failed or state.get('format_version') != 1 or state.get('provenance') != self.provenance
                or state.get('closed') is not False or state.get('failed') is not False):
            raise ValueError('Resume requires the identical open provider assets/panels')
        layouts = state.get('layouts')
        expected_keys = {role + ':' + case['layout_id'] for role, cases in self.panels.items() for case in cases}
        if not isinstance(layouts, dict) or not set(layouts).issubset(expected_keys):
            raise ValueError('Checkpoint contains an undeclared layout proof')
        # A corrupted proof must fail at reload, before any new world operation.
        geometry_keys = {'ego_pose', 'ego_blueprint', 'ego_color', 'npcs', 'weather', 'world_settings',
                         'static_geometry', 'governing_opendrive_id'}
        for proof in layouts.values():
            if (not isinstance(proof, dict) or set(proof) != {'geometry', 'targets'}
                    or not isinstance(proof['geometry'], dict) or set(proof['geometry']) != geometry_keys
                    or not isinstance(proof['targets'], dict) or set(proof['targets']) != {'bev', 'lane_bev', 'lane_valid'}):
                raise ValueError('Checkpoint layout proof is malformed')
            geometry = proof['geometry']
            if (not isinstance(geometry['npcs'], list) or not isinstance(geometry['weather'], dict)
                    or not isinstance(geometry['world_settings'], dict)):
                raise ValueError('Checkpoint scene geometry is malformed')
            poses = [geometry['ego_pose']]
            for actor in geometry['npcs']:
                if not isinstance(actor, dict) or set(actor) != {'blueprint', 'color', 'pose'}:
                    raise ValueError('Checkpoint NPC proof is malformed')
                poses.append(actor['pose'])
            if any(np.asarray(pose).shape != (4, 4) or not np.isfinite(np.asarray(pose, float)).all()
                   for pose in poses):
                raise ValueError('Checkpoint scene poses must be finite 4 by 4 matrices')
            for digest in list(proof['targets'].values()) + [geometry['static_geometry']]:
                if not isinstance(digest, str) or len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest):
                    raise ValueError('Checkpoint scene/target hashes are malformed')
            _hash(geometry)  # Reject non-JSON values and non-finite scalar weather metadata.
        self._layouts = deepcopy(layouts)

    def close(self):
        if not self._closed:
            self.owner.close()
            self._closed = True
