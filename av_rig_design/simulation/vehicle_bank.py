"""Small moving-traffic snapshot bank for manually launched vehicle-only PPO.

Acquisition uses the native DISeR sampler with ordinary autopilot and 15 requested
NPCs. Candidate renders hold the recorded retained poses still: this is an
explicit matched-scene adaptation, not a claim that replay runs moving traffic.
Nothing here starts a simulator process or modifies a production dataset.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket
import sys
from time import monotonic

import numpy as np

PROTOCOL = 'vehicle_only_bank_v1'
MAPS = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
SEEDS = {'train': tuple(range(2026120700, 2026120706)),
         'design_validation': tuple(range(2026121700, 2026121703))}
SOURCE_FILES = ('simulation/vehicle_bank.py', 'simulation/carla.py', 'simulation/scene.py',
                'data_collection/diser_capture.py', 'data_collection/diser_annotations.py',
                'data_collection/capture.py', 'data_collection/diser_rigs.py',
                'simulation/provider.py', 'simulation/contracts.py',
                'simulation/labels.py', 'camera_design/space.py')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def mask_hash(mask):
    """Canonical uint8 bytes identify content rather than scene names."""
    value = np.asarray(mask)
    if value.shape not in ((200, 200), (1, 200, 200)) or not np.isin(value, [0, 1]).all():
        raise ValueError('Expected a binary 200 by 200 vehicle mask')
    return hashlib.sha256(value.astype(np.uint8).tobytes()).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: file_hash(root / name) for name in SOURCE_FILES}


def _write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def traffic_manager_ports(base):
    """CARLA retains a TM listener after async cleanup, so maps use different ports."""
    if isinstance(base, bool) or not isinstance(base, int) or not 1 <= base <= 65525:
        raise ValueError('Traffic Manager base port must leave room for the held-out TM')
    return {'train': base, 'design_validation': base + 10}


def _require_unused_tm_ports(host, ports):
    for port in ports.values():
        try:
            with socket.create_connection((host, port), timeout=.2):
                pass
        except OSError:
            continue
        raise RuntimeError(f'Traffic Manager port {port} is already occupied')


def _close_preserving_error(resource):
    """Always clean owned resources without replacing an active capture exception."""
    primary = sys.exc_info()[1]
    try:
        resource.close()
    except BaseException as error:
        if primary is None:
            raise
        print('Secondary vehicle-bank cleanup failure: ' + repr(error), file=sys.stderr)


def _read_raw(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def _light_snapshot(world):
    """Record natural signal appearance and phase timing without controlling it."""
    from av_rig_design.simulation.provider import _light_records
    records = _light_records(world)
    for light in world.get_actors().filter('traffic.traffic_light'):
        records[str(light.get_opendrive_id())].update(red_seconds=float(light.get_red_time()),
            yellow_seconds=float(light.get_yellow_time()), green_seconds=float(light.get_green_time()),
            elapsed_seconds=float(light.get_elapsed_time()))
    return records


def _rigid_pose(value):
    pose = np.asarray(value, np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=2e-4, rtol=0)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=2e-4, rtol=0)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=2e-4, rtol=0)):
        raise ValueError('Bank actor pose is not a rigid transform')
    return pose


def validate_bank(bank):
    """Reject duplicate masks/seeds, overlap, and incomplete acquisition receipts."""
    if (bank.get('protocol') != PROTOCOL or bank.get('maps') != MAPS
            or set(bank.get('panels', {})) != set(MAPS)
            or bank.get('requested_npcs') != 15 or bank.get('retained_tick') != 1):
        raise ValueError('Unexpected vehicle-bank acquisition protocol')
    seen_ids, seen_seeds, seen_masks = set(), set(), set()
    for role, seeds in SEEDS.items():
        panel = bank['panels'][role]
        if len(panel) != len(seeds) or [entry['scene_seed'] for entry in panel] != list(seeds):
            raise ValueError('Bank must retain the prescribed six TRAIN and three held-out seeds')
        for entry in panel:
            if (entry['scene_id'] in seen_ids or entry['scene_seed'] in seen_seeds
                    or entry['vehicle_mask_sha256'] in seen_masks):
                raise ValueError('Vehicle bank duplicates an identity, seed, or vehicle target')
            seen_ids.add(entry['scene_id'])
            seen_seeds.add(entry['scene_seed'])
            seen_masks.add(entry['vehicle_mask_sha256'])
            if (entry['role'] != role or entry['map_name'] != MAPS[role]
                    or entry['requested_npcs'] != 15 or not 1 <= len(entry['npcs']) <= 15
                    or entry['positive_vehicle_cells'] < 1
                    or entry['acquisition_cleanup'].get('cleanup_errors')
                    or entry['acquisition_cleanup'].get('completed') is not True):
                raise ValueError('Bank entry has invalid role, actors, labels, or cleanup')
            for actor in [entry['ego'], *entry['npcs']]:
                if not actor['blueprint'].startswith('vehicle.'):
                    raise ValueError('Bank actors must be CARLA vehicle blueprints')
                _rigid_pose(actor['pose'])
    fingerprints = [{entry['map_fingerprint'] for entry in bank['panels'][role]} for role in MAPS]
    if any(len(values) != 1 for values in fingerprints) or fingerprints[0] & fingerprints[1]:
        raise ValueError('TRAIN and held-out map identities must be separate')
    return bank


def load_bank(path, *, require_complete=True):
    """Verify immutable raw observations, source, geometry, and target diversity offline."""
    from av_rig_design.data_collection.diser_annotations import corrected_vehicle_bev
    from av_rig_design.simulation.contracts import rig_calibration
    path = Path(path).resolve()
    manifest_sha256 = file_hash(path)
    if require_complete:
        receipt = json.loads((path.parent / 'complete.json').read_text())
        if receipt != dict(status='passed', train_layouts=6, design_validation_layouts=3,
                           unique_vehicle_masks=9, manifest_sha256=manifest_sha256):
            raise ValueError('Vehicle bank has no matching successful completion receipt')
    bank = validate_bank(json.loads(path.read_text()))
    if bank['source_sha256'] != source_hashes():
        raise ValueError('Vehicle-bank capture source changed; preserve the original acquisition code')
    for panel in bank['panels'].values():
        for entry in panel:
            raw_path = (path.parent / entry['raw_path']).resolve()
            if not raw_path.is_relative_to(path.parent) or file_hash(raw_path) != entry['raw_sha256']:
                raise ValueError('Bank raw capture path or checksum changed')
            raw = _read_raw(raw_path)
            mask = corrected_vehicle_bev(raw['vehicle_boxes_ego_carla'])
            if (not np.array_equal(mask, raw['bev']) or mask_hash(mask) != entry['vehicle_mask_sha256']
                    or int(mask.sum()) != entry['positive_vehicle_cells']):
                raise ValueError('Bank vehicle target does not reconstruct from NPC boxes')
            frame = int(raw['snapshot_frame'])
            if (raw['image'].shape != (6, 3, 224, 400) or raw['image'].dtype != np.uint8
                    or not np.all(raw['rgb_frame_ids'] == frame)
                    or frame != entry['acquisition_frame']):
                raise ValueError('Bank images and vehicle snapshot are not synchronized')
            K, E = rig_calibration(raw['rig_configuration'])
            if (not np.allclose(raw['intrinsics'], K[0], atol=1e-3, rtol=1e-5)
                    or not np.allclose(raw['extrinsics'], E[0], atol=1e-3, rtol=0)):
                raise ValueError('Bank camera calibration differs from its rig')
            if (not np.allclose(raw['ego_world_pose_carla'], entry['ego']['pose'], atol=2e-4, rtol=0)
                    or not np.allclose(raw['npc_world_poses_carla'], [actor['pose'] for actor in entry['npcs']],
                                       atol=2e-4, rtol=0)):
                raise ValueError('Bank actor records differ from the retained snapshot')
            entry['_boxes'] = raw['vehicle_boxes_ego_carla']
    bank['_manifest_sha256'] = manifest_sha256
    return bank


def capture_bank(output, *, host='127.0.0.1', port=2070, tm_port=8070, exclusive=False, timeout=120.):
    """Capture exactly nine ordinary-traffic snapshots; never redraw failed scenes."""
    from av_rig_design.data_collection.diser_capture import DiserCapture
    from av_rig_design.data_collection.diser_rigs import PAPER_RIG
    from av_rig_design.simulation.provider import ExclusiveCarlaOwner, _light_records
    owner = ExclusiveCarlaOwner(host, port, MAPS, owned=exclusive, timeout=timeout)
    tm_ports = traffic_manager_ports(tm_port)
    if any(value in range(port, port + 3) for value in tm_ports.values()):
        raise ValueError('Traffic Manager and CARLA server ports must not overlap')
    _require_unused_tm_ports(host, tm_ports)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    bank = dict(protocol=PROTOCOL, maps=MAPS, requested_npcs=15, retained_tick=1,
                source_sha256=source_hashes(), panels={}, traffic_manager_ports=tm_ports,
                acquisition='ordinary autopilot and physics; one synchronous 0.05-second tick',
                matching='Recorded retained actor poses held during camera rerenders; no dynamic replay claim',
                target_scope='NPC actors only; ego and static environment vehicles excluded')
    try:
        for role, seeds in SEEDS.items():
            owner.client_for(role)
            bank['panels'][role] = []
            collector = DiserCapture(host=host, port=port, tm_port=tm_ports[role], map_name=MAPS[role],
                timeout=timeout, pref=1, start_ix=0, skipframes=1, fix_nnpcs=15,
                camera_rig=PAPER_RIG, traffic_cache_dir=output / 'traffic-cache')
            try:
                for index, seed in enumerate(seeds):
                    collector.tm.set_random_device_seed(seed)
                    with collector.capture_trial(seed, auxiliary=False) as frames:
                        raw = next(frames)
                        lights = _light_snapshot(collector.world)
                        waypoint = collector.road_map.get_waypoint(
                            collector.carla.Location(*np.asarray(raw['ego_world_pose_carla'])[:3, 3].tolist()))
                        junction = waypoint.get_junction().id if waypoint.is_junction else -1
                        try:
                            next(frames)
                        except StopIteration:
                            pass
                        else:
                            raise RuntimeError('Vehicle bank must retain exactly one observation per scene')
                    metadata = raw['metadata']
                    scene_id = f'vehicle-{role}-{index:03d}'
                    raw_path = output / (scene_id + '.npz')
                    keys = ('image', 'intrinsics', 'extrinsics', 'rig_configuration', 'bev',
                            'snapshot_frame', 'rgb_frame_ids', 'ego_world_pose_carla',
                            'npc_world_poses_carla', 'vehicle_boxes_ego_carla')
                    with raw_path.open('xb') as stream:
                        np.savez_compressed(stream, **{key: raw[key] for key in keys})
                    entry = dict(scene_id=scene_id, layout_id=scene_id, role=role, scene_seed=seed,
                        map_name=MAPS[role], map_fingerprint=metadata['opendrive_sha256'], junction_id=int(junction),
                        acquisition_frame=int(raw['frame']), requested_npcs=15,
                        ego=dict(blueprint=metadata['ego_blueprint'], color=metadata['ego_color'],
                                 pose=raw['ego_world_pose_carla'].tolist()),
                        npcs=[dict(blueprint=actor['blueprint'], color=actor['color'],
                                   pose=actor['world_pose_carla']) for actor in metadata['npc_actors']],
                        weather=metadata['weather'], lights=lights,
                        vehicle_mask_sha256=mask_hash(raw['bev']), positive_vehicle_cells=int(raw['bev'].sum()),
                        raw_path=raw_path.name, raw_sha256=file_hash(raw_path),
                        acquisition_cleanup=deepcopy(metadata['cleanup']))
                    bank['panels'][role].append(entry)
                    print(f'{scene_id}: {len(entry["npcs"])}/15 NPCs, {entry["positive_vehicle_cells"]} vehicle cells', flush=True)
            finally:
                _close_preserving_error(collector)
        validate_bank(bank)
        _write_json(output / 'manifest.json', bank)
        load_bank(output / 'manifest.json', require_complete=False)
    finally:
        _close_preserving_error(owner)
    # A complete bank also proves that its exclusively borrowed world was released.
    _write_json(output / 'complete.json', dict(status='passed', train_layouts=6,
                design_validation_layouts=3, unique_vehicle_masks=9,
                manifest_sha256=file_hash(output / 'manifest.json')))


def assert_replayed_scene(entry, boxes, ego_pose, npc_poses, weather, lights):
    """Keep scene geometry and labels fixed independently of camera placement."""
    from av_rig_design.data_collection.diser_annotations import corrected_vehicle_bev
    if (not np.allclose(ego_pose, entry['ego']['pose'], atol=2e-4, rtol=0)
            or np.shape(npc_poses) != (len(entry['npcs']), 4, 4)
            or not np.allclose(npc_poses, [actor['pose'] for actor in entry['npcs']], atol=2e-4, rtol=0)
            or np.shape(boxes) != np.shape(entry['_boxes'])
            or not np.allclose(boxes, entry['_boxes'], atol=2e-4, rtol=0)):
        raise ValueError('Candidate render changed the recorded ego/NPC geometry')
    if weather != entry['weather'] or {key: value['state'] for key, value in lights.items()} != {
            key: value['state'] for key, value in entry['lights'].items()}:
        raise ValueError('Candidate render changed weather or traffic-light appearance')
    if any(value['frozen'] is not True for value in lights.values()):
        raise ValueError('Candidate render did not hold its recorded signal appearance')
    mask = corrected_vehicle_bev(boxes)
    if mask_hash(mask) != entry['vehicle_mask_sha256']:
        raise ValueError('Candidate render changed the NPC-only vehicle target')
    return mask


def render_entry(client, entry, rig, *, timeout=120., owner):
    """Render recorded poses with exact-frame RGB; restore only owned resources."""
    import carla
    from av_rig_design.simulation import carla as sim
    from av_rig_design.simulation.provider import _empty_async, _light_records
    from av_rig_design.data_collection.capture import _register, _recorded_npc_transform, _spawn_recorded_npcs
    world = client.get_world()
    _empty_async(world)
    if (world.get_map().name.rsplit('/', 1)[-1] != entry['map_name'] or
            hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest() != entry['map_fingerprint']):
        raise ValueError('Recorded map identity changed')
    context = sim._normal_context(world, client)
    lights = list(world.get_actors().filter('traffic.traffic_light'))
    original_lights = _light_records(world)
    if set(original_lights) != set(entry['lights']) or len({x['frozen'] for x in original_lights.values()}) > 1:
        raise ValueError('Traffic-light identities or restorable freeze flags differ')
    primary, result, lights_changed = None, None, False
    started = monotonic()
    try:
        # Matching replays deliberately hold the natural acquisition snapshot still.
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode = True, .05, False
        world.apply_settings(settings)
        weather = world.get_weather()
        for key, value in entry['weather'].items():
            setattr(weather, key, value)
        world.set_weather(weather)
        if lights:
            lights_changed = True
            lights[0].freeze(True)
            for light in lights:
                light.set_state(getattr(carla.TrafficLightState, entry['lights'][str(light.get_opendrive_id())]['state']))
        blueprint = world.get_blueprint_library().find(entry['ego']['blueprint'])
        if entry['ego']['color'] is not None:
            blueprint.set_attribute('color', entry['ego']['color'])
        ego = _register(context, world.spawn_actor(blueprint, _recorded_npc_transform(entry['ego']['pose'])), 'vehicle')
        ego.set_simulate_physics(False)
        npcs = _spawn_recorded_npcs(context, entry['npcs'], len(entry['npcs']))
        cameras, _ = sim.get_cameras(rig, None, rig[0][-1], world, 400, 224, ego, None, False,
                                    on_spawn=lambda actor, role: _register(context, actor, role))
        frame = world.tick(timeout)
        wait_started = monotonic()
        rgb, _, measured = sim.render(cameras, None, 0, True, False, frame=frame, timeout=timeout,
                                     return_measurements=True, receive_deadline=wait_started + timeout)
        sensor_wait_seconds = monotonic() - wait_started
        snapshot = world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError('Another client advanced the vehicle-bank world')
        boxes, K, E, metadata = sim._normal_frame_record(ego, npcs, cameras, measured, snapshot)
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4, 8)
        mask = assert_replayed_scene(entry, boxes, metadata['ego_world_pose_carla'],
            [snapshot.find(actor.id).get_transform().get_matrix() for actor in npcs],
            sim._scalar_attributes(world.get_weather()), _light_records(world))
        metadata.update(capture_seconds=monotonic()-started, sensor_wait_seconds=sensor_wait_seconds,
                        world_episode_id=int(world.id))
        result = dict(image=np.asarray(rgb, np.uint8).transpose(0, 3, 1, 2), intrinsics=K.astype(np.float32),
                      extrinsics=E.astype(np.float32), bev=mask, metadata=metadata)
    except BaseException as error:
        primary = error
        raise
    finally:
        # Restore colors while held, then let the existing owner verify async acknowledgements.
        if lights_changed:
            try:
                for light in lights:
                    light.set_state(getattr(carla.TrafficLightState, original_lights[str(light.get_opendrive_id())]['state']))
            except BaseException as error:
                if primary is None:
                    primary = error
                print('Vehicle-bank light restoration failed: ' + repr(error), file=sys.stderr)
        try:
            report = sim._cleanup_normal_context(context, result is not None, primary, timeout)
        except BaseException as error:
            if primary is None:
                raise
            print('Native cleanup also failed: ' + repr(error), file=sys.stderr)
            report = dict(cleanup_errors=[repr(error)])
        errors = list(report.get('cleanup_errors', [])) + list(report.get('sensor_stop_errors', []))
        if lights_changed:
            try:
                owner._confirm_lights(world, {key: dict(value, frozen=True) for key, value in original_lights.items()})
                lights[0].freeze(next(iter(original_lights.values()))['frozen'])
                owner._confirm_lights(world, original_lights, flags_only=True)
            except BaseException as error:
                owner.unverified, owner.last_cleanup_error = True, repr(error)
                errors.append('Light restoration: ' + repr(error))
        if errors or primary is not None and result is not None:
            if result is not None:
                raise RuntimeError('Vehicle-bank cleanup failed: ' + repr(errors)) from primary
            print('Vehicle-bank cleanup diagnostics: ' + repr(errors), file=sys.stderr)
    return result


class VehicleBankProvider:
    """Evaluate every candidate on the same diverse, checksum-pinned scene bank."""
    kind = 'live'
    canonical_contract = None

    def __init__(self, manifest_path, owner, *, capture_fn=None):
        self.bank = load_bank(manifest_path)
        self.owner, self.capture_fn = owner, capture_fn or render_entry
        self.panels = self.bank['panels']
        self.partitions = {role: {(entry['map_fingerprint'], entry['junction_id']) for entry in panel}
                           for role, panel in self.panels.items()}
        self.provenance = dict(protocol=PROTOCOL, manifest_sha256=self.bank['_manifest_sha256'],
            source_sha256=self.bank['source_sha256'], unique_train_vehicle_masks=len(self.panels['train']),
            matching=self.bank['matching'])
        self._closed, self._failed, self._active = False, False, False

    def capture(self, rig, role):
        from av_rig_design.camera_design.space import validate_rig
        from av_rig_design.simulation.contracts import validate_capture_case
        if self._closed or self._failed or self._active or role not in self.panels:
            raise RuntimeError('Vehicle-bank provider is closed, failed, or already capturing')
        rig = validate_rig(rig, False)
        self._active = True
        try:
            client, _ = self.owner.client_for(role)
            cases = []
            for entry in self.panels[role]:
                raw = self.capture_fn(client, entry, rig, timeout=self.owner.timeout, owner=self.owner)
                metadata = dict(raw['metadata'], scene_id=entry['scene_id'], layout_id=entry['layout_id'],
                    scene_seed=entry['scene_seed'], map_fingerprint=entry['map_fingerprint'],
                    junction_id=entry['junction_id'], role=role, split='train' if role == 'train' else 'val',
                    task_scope='vehicle_only', vehicle_target_scope='npc_only', auxiliary_tasks='not_evaluated',
                    bank_manifest_sha256=self.bank['_manifest_sha256'], rig_configuration=deepcopy(rig),
                    vehicle_mask_sha256=entry['vehicle_mask_sha256'],
                    scene_signature=hashlib.sha256((self.bank['_manifest_sha256'] + entry['scene_id']).encode()).hexdigest())
                frame = int(metadata['snapshot_frame'])
                metadata.update(label_frame=frame, calibration_frame=frame)
                if mask_hash(raw['bev']) != entry['vehicle_mask_sha256']:
                    raise ValueError('Capture changed the bank target')
                case = dict(inputs=dict(image=raw['image'][None].astype(np.float32) / 255.,
                    intrinsics=raw['intrinsics'][None], extrinsics=raw['extrinsics'][None]),
                    targets=dict(vehicle_bev=raw['bev'].reshape(1, 1, 200, 200).astype(np.float32)),
                    metadata=metadata)
                validate_capture_case(case, role, self.partitions, self.kind, rig, supervision='vehicle')
                cases.append(case)
            return cases
        except BaseException:
            self._failed = True
            raise
        finally:
            self._active = False

    def state_dict(self):
        return dict(format_version=1, provenance=deepcopy(self.provenance), closed=self._closed, failed=self._failed)

    def load_state_dict(self, state):
        if state != dict(format_version=1, provenance=self.provenance, closed=False, failed=False):
            raise ValueError('Resume requires the identical healthy vehicle bank')
        if self._closed or self._failed or self._active:
            raise RuntimeError('Cannot restore an unhealthy provider')

    def close(self):
        if self._active:
            raise RuntimeError('Cannot close during a capture')
        self.owner.close()
        self._closed = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    capture = commands.add_parser('capture', help='Launch nine captures on an explicitly owned existing CARLA server')
    capture.add_argument('--output', type=Path, required=True)
    capture.add_argument('--host', default='127.0.0.1')
    capture.add_argument('--port', type=int, default=2070)
    capture.add_argument('--tm-port', type=int, default=8070)
    capture.add_argument('--timeout', type=float, default=120.)
    capture.add_argument('--exclusive-server', action='store_true', required=True)
    verify = commands.add_parser('verify', help='Read-only bank integrity and diversity check; no CARLA connection')
    verify.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'capture':
        capture_bank(args.output, host=args.host, port=args.port, tm_port=args.tm_port,
                     timeout=args.timeout, exclusive=args.exclusive_server)
    else:
        bank = load_bank(args.manifest)
        print(json.dumps(dict(status='passed', manifest_sha256=bank['_manifest_sha256'],
            unique_vehicle_masks={role: len(panel) for role, panel in bank['panels'].items()}), indent=2))


if __name__ == '__main__':
    main()
