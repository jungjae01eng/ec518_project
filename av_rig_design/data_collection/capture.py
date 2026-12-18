"""Collect one fixed training-intersection label pilot, without loading a model."""

import argparse
import hashlib
from importlib.metadata import version as package_version
import json
from numbers import Real
from pathlib import Path
import queue
import resource
import sys
from time import monotonic

import numpy as np
from PIL import Image

from av_rig_design.output_paths import default_output
from av_rig_design.simulation.labels import (build_lane_bev, build_vehicle_bev,
                                 canonical_opendrive_sha256, load_plan,
                                 resolve_governing_signal, signal_visibility, validate_sample)


SOURCE = Path(__file__).resolve().parents[1]


def source_inventory():
    """Record actual canonical implementations for new capture/collection evidence."""
    paths = ('data_collection/collector.py', 'data_collection/capture.py',
             'simulation/labels.py', 'simulation/carla.py', 'simulation/scene.py')
    return {relative: hashlib.sha256((SOURCE / relative).read_bytes()).hexdigest()
            for relative in paths}


def _json(path, value):
    """Write arrays/scalars as readable JSON and reject nonfinite evidence."""
    def plain(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, indent=2, default=plain, allow_nan=False) + '\n')


def _register(context, actor, role):
    """Track each successful spawn before later calls can fail."""
    context['actor_ids'].append(actor.id)
    context['actor_roles'][str(actor.id)] = role
    if role.endswith('_sensor'):
        context['sensor_ids'].append(actor.id)
        context['normal_sensors'].append(actor)
    return actor


def _retire_sensor(context, sensor):
    """Stop a completed sensor and retain its destruction confirmation."""
    sensor.stop()
    context.setdefault('stopped_sensor_ids', []).append(sensor.id)
    if not sensor.destroy():
        raise RuntimeError('Sensor destruction was not confirmed')
    context.setdefault('confirmed_destroyed_actor_ids', []).append(sensor.id)


def _waypoint_record(waypoint):
    return dict(road_id=waypoint.road_id, section_id=waypoint.section_id,
                lane_id=waypoint.lane_id, s_m=waypoint.s)


def _light_record(light):
    """Record lane-based signal evidence without using the camera view."""
    return dict(id=light.id, opendrive_id=light.get_opendrive_id(),
                stop_waypoints=[_waypoint_record(w) for w in light.get_stop_waypoints()],
                affected_waypoints=[_waypoint_record(w) for w in light.get_affected_lane_waypoints()])


def _light_states(lights):
    """Read cached light states in the same order for restoration checks."""
    records = []
    for light in lights:
        records.append(dict(id=light.id, state=str(light.get_state()), frozen=bool(light.is_frozen()),
                            durations=[light.get_red_time(), light.get_yellow_time(), light.get_green_time()]))
    return records


def _approach_waypoint(world, scene):
    """Confirm that the declared incoming lane reaches the training junction."""
    approach = scene['approach']
    waypoint = world.get_map().get_waypoint_xodr(approach['road_id'], approach['lane_id'], approach['s_m'])
    if waypoint is None or waypoint.section_id != approach['section_id']:
        raise ValueError('Declared ego approach is absent from this map')
    probe = waypoint
    for _ in range(int(np.ceil(approach.get('max_signal_distance_m', 40) / 2)) + 1):
        if probe.is_junction:
            if probe.get_junction().id != scene['junction_id']:
                raise ValueError('Ego approach reaches a different junction')
            return waypoint
        following = probe.next(2.0)
        # Several turn choices are valid when they all enter the same junction.
        if following and all(w.is_junction and w.get_junction().id == scene['junction_id'] for w in following):
            return waypoint
        if len(following) != 1:
            break
        probe = following[0]
    raise ValueError('Could not uniquely connect the ego approach to its declared junction')


def _capture_teacher(context, plan, ego_waypoint):
    """Capture RGB, raw semantic IDs and depth together before spawning vehicles."""
    import carla
    from av_rig_design.simulation import carla as sim
    world = context['world']
    cfg = plan['paint_teacher']
    origin = ego_waypoint.transform.location
    pose = carla.Transform(carla.Location(x=origin.x, y=origin.y, z=cfg['ground_z'] + cfg['height_m']),
                           carla.Rotation(pitch=-90, yaw=0, roll=0))
    sensors = []
    queues = []
    # The overhead teacher sees static paint before vehicles can occlude it.
    for kind in ('rgb', 'semantic_segmentation', 'depth'):
        blueprint = world.get_blueprint_library().find('sensor.camera.' + kind)
        for key, value in dict(image_size_x=cfg['width'], image_size_y=cfg['height'],
                               fov=cfg['fov'], sensor_tick=0.0).items():
            blueprint.set_attribute(key, str(value))
        sensor = _register(context, world.spawn_actor(blueprint, pose), kind + '_sensor')
        frames = queue.Queue()
        sensor.listen(frames.put)
        sensors.append(sensor)
        queues.append(frames)
    # Warm up five frames, then retain one frame shared by all three sensors.
    for _ in range(6):
        frame = world.tick(plan['timeout'])
        images = [sim.receive_frame(frames, frame, plan['timeout']) for frames in queues]
        if world.get_snapshot().frame != frame:
            raise RuntimeError('Another client advanced the teacher world')
    fovs = [float(sensor.attributes['fov']) for sensor in sensors]
    # Sharing one calibration requires matching dimensions, FoV and measured pose.
    if not np.allclose(fovs, cfg['fov'], rtol=0, atol=1e-5) or any(
           (image.width, image.height) != (cfg['width'], cfg['height']) or
           not np.allclose(image.transform.get_matrix(), images[0].transform.get_matrix(), rtol=0, atol=1e-6)
           for image in images):
        raise RuntimeError('Annotation modalities have different geometry')
    raw = [np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4) for image in images]
    focal = images[0].width / (2 * np.tan(np.radians(fovs[0]) / 2))
    # BGRA red holds semantic IDs; packed RGB depth maps 24 bits to 0..1000 m.
    teacher = dict(rgb=raw[0][:, :, :3][:, :, ::-1].copy(), semantic=raw[1][:, :, 2].copy(),
                   depth_m=(raw[2][:, :, 2].astype(np.float32) + 256 * raw[2][:, :, 1].astype(np.float32)
                            + 65536 * raw[2][:, :, 0].astype(np.float32)) * (1000 / 16777215),
                   intrinsics=np.array([[focal, 0, images[0].width / 2],
                                        [0, focal, images[0].height / 2], [0, 0, 1]]),
                   sensor_to_world=np.asarray(images[0].transform.get_matrix()),
                   roadline_tag=int(carla.CityObjectLabel.RoadLines), frame=int(frame),
                   actual_fovs_degrees=fovs,
                   rgb_frame=images[0].frame, semantic_frame=images[1].frame, depth_frame=images[2].frame,
                   ground_z=cfg['ground_z'], depth_convention=cfg['depth_convention'],
                   max_ground_error_m=cfg['max_ground_error_m'])
    # Retire large annotation sensors before the small forward-camera cases.
    for sensor in sensors:
        _retire_sensor(context, sensor)
    return teacher


def _save_teacher(output, teacher):
    """Save raw teacher arrays and an overlay for later paint review."""
    Image.fromarray(teacher['rgb']).save(output / 'teacher_rgb.png')
    Image.fromarray(teacher['semantic']).save(output / 'teacher_semantic_ids.png')
    overlay = teacher['rgb'].copy()
    overlay[teacher['semantic'] == teacher['roadline_tag']] = [255, 0, 255]
    Image.fromarray(overlay).save(output / 'teacher_roadlines_overlay.png')
    np.savez_compressed(output / 'teacher.npz', **{k: v for k, v in teacher.items() if isinstance(v, np.ndarray)})
    _json(output / 'teacher.json', {k: v for k, v in teacher.items() if not isinstance(v, np.ndarray)})


def _spawn_vehicle(context, specification, pose):
    """Hold a registered vehicle still across the three signal phases."""
    world = context['world']
    blueprint = world.get_blueprint_library().find(specification['blueprint'])
    blueprint.set_attribute('role_name', 'ec518_training_label_pilot')
    actor = _register(context, world.spawn_actor(blueprint, pose), 'vehicle')
    actor.set_simulate_physics(False)
    return actor


def _recorded_npc_transform(matrix):
    """Invert CARLA's actor-to-world matrix; locations are metres, angles degrees."""
    import carla
    pose = np.asarray(matrix, np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0., 0., 0., 1.], atol=2e-4, rtol=0)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=2e-4, rtol=0)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=2e-4, rtol=0)):
        raise ValueError('Recorded NPC pose must be a finite rigid CARLA 4x4 transform')
    # Invert the CARLA convention also used by scene.ClientSideBoundingBoxes.
    horizontal = np.hypot(pose[0, 0], pose[1, 0])
    pitch = np.arctan2(pose[2, 0], horizontal)
    if horizontal > 1e-6:
        yaw = np.arctan2(pose[1, 0], pose[0, 0])
        roll = np.arctan2(-pose[2, 1], pose[2, 2])
    else:
        # At vertical pitch, yaw and roll are coupled; choose equivalent zero roll.
        yaw, roll = np.arctan2(-pose[0, 1], pose[1, 1]), 0.
    transform = carla.Transform(carla.Location(x=float(pose[0, 3]), y=float(pose[1, 3]),
                                               z=float(pose[2, 3])),
        carla.Rotation(pitch=float(np.degrees(pitch)), yaw=float(np.degrees(yaw)),
                       roll=float(np.degrees(roll))))
    if not np.allclose(transform.get_matrix(), pose, atol=2e-4, rtol=0):
        raise ValueError('Recorded NPC pose cannot roundtrip through CARLA at the geometry tolerance')
    return transform


def _spawn_recorded_npcs(context, records, requested_npcs):
    """Recreate the canonical static actors in saved order, without sampling retries."""
    if not isinstance(records, list) or len(records) != requested_npcs:
        raise ValueError('Recorded NPC count differs from the declared scene count')
    poses = []
    # Reject incomplete records before any recorded actor is created.
    for record in records:
        if (not isinstance(record, dict) or set(record) != {'blueprint', 'color', 'pose'}
                or not isinstance(record['blueprint'], str) or not record['blueprint'].startswith('vehicle.')
                or record['color'] is not None and not isinstance(record['color'], str)):
            raise ValueError('Recorded NPC requires its exact blueprint, color and world pose')
        if record['color'] is not None:
            components = record['color'].split(',')
            if (len(components) != 3 or any(not part.isdecimal() or not 0 <= int(part) <= 255
                                          for part in components)):
                raise ValueError('Recorded NPC color must contain three integer RGB values')
        poses.append(_recorded_npc_transform(record['pose']))
    world, npcs = context['world'], []
    for record, pose in zip(records, poses):
        blueprint = world.get_blueprint_library().find(record['blueprint'])
        if blueprint.has_attribute('color') != (record['color'] is not None):
            raise ValueError('Recorded NPC color availability differs from its blueprint')
        if record['color'] is not None:
            blueprint.set_attribute('color', record['color'])
        # The saved pose already includes spawn clearance. Registration precedes
        # physics setup so the existing finally cleanup owns even a partial spawn.
        npc = _register(context, world.spawn_actor(blueprint, pose), 'vehicle')
        npc.set_simulate_physics(False)
        npcs.append(npc)
    return npcs


def validate_matched_cases(cases):
    """Reject changing geometry or labels while allowing different rendered pixels."""
    if len(cases) != 3 or [int(c['targets']['signal_state'][0]) for c in cases] != [0, 1, 2]:
        raise ValueError('Matched training cases must contain exactly Red, Yellow, Green')
    first = cases[0]
    for case in cases[1:]:
        for key in ('vehicle_bev', 'lane_bev', 'lane_valid'):
            if not np.array_equal(first['targets'][key], case['targets'][key]):
                raise ValueError('Signal variants changed target geometry: ' + key)
        for key in ('intrinsics', 'extrinsics'):
            if not np.allclose(first['inputs'][key], case['inputs'][key], rtol=0, atol=1e-5):
                raise ValueError('Signal variants changed camera calibration')
        for key in ('ego_to_world', 'npc_to_world'):
            if not np.allclose(first['metadata'][key], case['metadata'][key], rtol=0, atol=1e-5):
                raise ValueError('Signal variants changed vehicle poses')
        for key in ('map_fingerprint', 'governing_signal_id', 'weather'):
            if first['metadata'][key] != case['metadata'][key]:
                raise ValueError('Signal variants changed scene identity')


def validate_out_of_view(reference, diagnostic):
    """Check the same Red scene/controller remains eligible outside the camera FOV."""
    for key in ('vehicle_bev', 'lane_bev', 'lane_valid', 'signal_state', 'signal_eligible'):
        if not np.array_equal(reference['targets'][key], diagnostic['targets'][key]):
            raise ValueError('Out-of-view diagnostic changed targets: ' + key)
    for key in ('ego_to_world', 'npc_to_world'):
        if not np.allclose(reference['metadata'][key], diagnostic['metadata'][key], rtol=0, atol=1e-5):
            raise ValueError('Out-of-view diagnostic changed scene poses')
    for key in ('map_fingerprint', 'governing_signal_id'):
        if reference['metadata'][key] != diagnostic['metadata'][key]:
            raise ValueError('Out-of-view diagnostic changed signal identity')
    if diagnostic['metadata']['signal_visibility']['in_fov']:
        raise ValueError('The proposed out-of-view camera still contains the governing signal')


def _capture_case(context, plan, ego, target, camera, light, state_name, teacher, diagnostic=False):
    """Capture one current-frame case using the earlier static paint source."""
    import carla
    from av_rig_design.simulation import carla as sim
    world = context['world']
    light.set_state(getattr(carla.TrafficLightState, state_name))
    for _ in range(6):
        frame = world.tick(plan['timeout'])
        rgb, _, measurements = sim.render([camera], None, 0, True, False, frame=frame,
                                          timeout=plan['timeout'], return_measurements=True)
        snapshot = world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError('Another client advanced the label world')
    boxes, intrinsics, extrinsics, metadata = sim._normal_frame_record(ego, [target], [camera], measurements, snapshot)
    actual_state = str(light.get_state()).split('.')[-1]
    if actual_state != state_name or not light.is_frozen() or world.get_snapshot().frame != frame:
        raise RuntimeError('Signal readback or label snapshot does not match the RGB frame')
    ego_to_world = np.asarray(snapshot.find(ego.id).get_transform().get_matrix())
    lane_mask, lane_valid, paint_evidence = build_lane_bev(teacher, ego_to_world, plan['bev'])
    # Prediction inputs are only float32 RGB [B,N,C,H,W] and calibration.
    inputs = dict(image=np.asarray(rgb, np.float32)[None].transpose(0, 1, 4, 2, 3) / 255,
                  intrinsics=intrinsics[None].astype(np.float32), extrinsics=extrinsics[None].astype(np.float32))
    targets = dict(vehicle_bev=build_vehicle_bev(boxes, plan['bev']), lane_bev=lane_mask, lane_valid=lane_valid,
                   signal_state=np.array([('Red', 'Yellow', 'Green').index(state_name)], np.int64),
                   signal_eligible=np.array([True], bool))
    # Ground truth stays separate; lane_source_frame explicitly predates this RGB.
    metadata.update(label_frame=int(frame), signal_frame=int(frame), lane_source_frame=teacher['frame'],
                    lane_status='candidate_unverified', paint=paint_evidence, actual_signal_state=actual_state,
                    governing_signal_id=light.id, junction_id=plan['scene']['junction_id'], split='train',
                    collection='association_diagnostic' if diagnostic else 'training_label_pilot',
                    train_eligible=not diagnostic, map_fingerprint=plan['map']['canonical_opendrive_sha256'],
                    weather=sim._scalar_attributes(world.get_weather()),
                    vehicle_corners_ego_carla=boxes,
                    ego_to_world=ego_to_world, npc_to_world=[snapshot.find(target.id).get_transform().get_matrix()],
                    signal_visibility=signal_visibility(context['light_world_corners'], intrinsics[0], extrinsics[0],
                                                        ego_to_world, plan['camera']['width'], plan['camera']['height']))
    validate_sample(inputs, targets, metadata)
    if world.get_snapshot().frame != frame:
        raise RuntimeError('World advanced while constructing label arrays')
    return dict(inputs=inputs, targets=targets, metadata=metadata)


def _save_case(output, case):
    """Keep prediction inputs, supervised targets and inspection images separate."""
    output.mkdir()
    np.savez_compressed(output / 'inputs.npz', **case['inputs'])
    np.savez_compressed(output / 'targets.npz', **case['targets'])
    rgb = np.rint(case['inputs']['image'][0, 0].transpose(1, 2, 0) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(output / 'rgb.png')
    for key in ('vehicle_bev', 'lane_bev', 'lane_valid'):
        Image.fromarray(case['targets'][key][0, 0].astype(np.uint8) * 255).save(output / (key + '.png'))
    _json(output / 'metadata.json', case['metadata'])


def collect(plan, output, client=None):
    """Capture the bounded pilot; supplied clients allow disconnected cleanup tests."""
    import carla
    from av_rig_design.simulation import carla as sim
    # Protect previous runs and record the exact configuration/source versions.
    output = Path(output).absolute()
    if output.is_symlink():
        raise FileExistsError('Pilot output cannot be a symlink')
    output.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    manifest = dict(status='failed', scope=plan['scope'], config=plan, cases=[],
                    lane_status='candidate_unverified', endpoint=dict(host='127.0.0.1', port=2000),
                    runtime=dict(python=sys.executable, python_version=sys.version.split()[0],
                                 numpy=np.__version__, carla_version=package_version('carla'),
                                 carla_source=carla.__file__, client_supplied=client is not None),
                    source_sha256=source_inventory())
    context = None
    lights = []
    saved_lights = []
    signals_modified = False
    primary_error = None
    try:
        # Check ownership, map and partition before changing the simulator.
        scene = plan['scene']
        if scene['split'] != 'train' or scene['junction_id'] not in plan['partitions']['train']:
            raise ValueError('This collector only accepts a designated training intersection')
        client = client if client is not None else carla.Client('127.0.0.1', 2000)
        client.set_timeout(plan['timeout'])
        version = client.get_server_version()
        if version != plan['map']['server_version']:
            raise ValueError('Server version differs from the declared map inventory')
        world = client.get_world()
        if world.get_map().name.split('/')[-1] != plan['map']['name']:
            raise ValueError('Wrong map; collection never loads a map')
        fingerprint = canonical_opendrive_sha256(world.get_map().to_opendrive())
        if fingerprint != plan['map']['canonical_opendrive_sha256']:
            raise ValueError('Actual map fingerprint differs from the declared partition map')
        actors = list(world.get_actors())
        if any(a.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for a in actors):
            raise ValueError('Label collection requires an exclusive empty dynamic world')
        if world.get_settings().synchronous_mode:
            raise ValueError('Refusing a world already owned by a synchronous client')
        lights = [a for a in actors if a.type_id == 'traffic.traffic_light']
        records = [_light_record(light) for light in lights]
        manifest['signal_records'] = records
        selected = resolve_governing_signal(scene['approach'], records)
        governing = next(light for light in lights if light.id == selected['id'])
        # This CARLA release freezes every light, so preserve every affected light.
        for light in lights:
            original_state = light.get_state()
            original_frozen = light.is_frozen()
            original_durations = (light.get_red_time(), light.get_yellow_time(), light.get_green_time())
            saved_lights.append((light, original_state, original_frozen, original_durations))
        manifest['light_state_before'] = [dict(id=light.id, state=str(state), frozen=bool(frozen), durations=list(times))
                                          for light, state, frozen, times in saved_lights]
        if len({record[2] for record in saved_lights}) != 1:
            raise ValueError('Mixed original freeze flags cannot be restored by this global-freeze API')
        waypoint = _approach_waypoint(world, scene)
        manifest.update(server_version=version, map_fingerprint=fingerprint, governing_signal=selected,
                        approach=_waypoint_record(waypoint), signal_records=records)
        context = sim._normal_context(world, client)
        # get_light_boxes returns WORLD boxes; identity avoids applying the actor pose twice.
        context['light_world_corners'] = [[[point.x, point.y, point.z]
            for point in box.get_world_vertices(carla.Transform())] for box in governing.get_light_boxes()]
        manifest['light_world_corners'] = context['light_world_corners']
        settings = world.get_settings()
        # This collector alone advances the rendered world in 0.05-second steps.
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = .05
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        signals_modified = True
        governing.freeze(True)  # In CARLA0.9.15 this freezes ALL scene traffic lights.
        teacher = _capture_teacher(context, plan, waypoint)
        if not all(light.is_frozen() for light in lights):
            raise RuntimeError('Global traffic-light freezing was not confirmed')
        _save_teacher(output, teacher)
        # Place stationary actors once; the later phase changes keep their poses.
        pose = waypoint.transform
        pose.location.z += scene['ego']['spawn_clearance_m']
        ego = _spawn_vehicle(context, scene['ego'], pose)
        target_offset = carla.Location(x=scene['target_vehicle']['forward_m'], y=scene['target_vehicle']['right_m'])
        target_location = pose.transform(target_offset)
        target_pose = carla.Transform(target_location, pose.rotation)
        target = _spawn_vehicle(context, scene['target_vehicle'], target_pose)
        cfg = plan['camera']
        rigs = [[cfg[k] for k in ('x', 'y', 'z', 'pitch', 'yaw', 'fov')]]
        cameras, _ = sim.get_cameras(rigs, None, cfg['fov'], world, cfg['width'], cfg['height'], ego,
                                     None, False, on_spawn=lambda actor, role: _register(context, actor, role))
        cases = []
        # These fixed-camera Red/Yellow/Green records belong to the training pilot.
        for state in plan['signal_states']:
            case = _capture_case(context, plan, ego, target, cameras[0], governing, state, teacher)
            _save_case(output / state.lower(), case)
            cases.append(case)
            manifest['cases'].append(dict(path=state.lower(), frame=case['metadata']['frame'], train_eligible=True))
        validate_matched_cases(cases)
        if plan['out_of_view']['enabled']:
            diagnostic = plan['out_of_view']
            # This changed view tests association only and never enters training.
            # Spawn another relative mount; Actor.set_transform expects world coordinates.
            _retire_sensor(context, cameras[0]['cam'])
            rigs[0][4] = diagnostic['camera_yaw']
            cameras, _ = sim.get_cameras(rigs, None, cfg['fov'], world, cfg['width'], cfg['height'], ego,
                                         None, False, on_spawn=lambda actor, role: _register(context, actor, role))
            case = _capture_case(context, plan, ego, target, cameras[0], governing,
                                 diagnostic['signal_state'], teacher, diagnostic=True)
            reference = next(c for c in cases if c['metadata']['actual_signal_state'] == diagnostic['signal_state'])
            validate_out_of_view(reference, case)
            _save_case(output / 'out_of_view', case)
            manifest['cases'].append(dict(path='out_of_view', frame=case['metadata']['frame'], train_eligible=False))
        manifest['status'] = 'partial_requires_paint_visual_review'
        return manifest
    except BaseException as error:
        primary_error = error
        manifest['error'] = repr(error)
        raise
    finally:
        # Restore all affected lights before releasing this task's actors/world.
        failures = []
        manifest['finalization_attempted'] = dict(global_unfreeze=False, owned_cleanup=False)
        deadline = monotonic() + plan['timeout']
        def remaining(allow_finalization=False):
            """Bound waits while allowing brief cleanup after verification expires."""
            seconds = deadline - monotonic()
            if seconds <= 0:
                if not allow_finalization:
                    raise TimeoutError('Shared label cleanup deadline expired')
                # An expired verification deadline must not skip resource release.
                seconds = min(1.0, plan['timeout'])
            client.set_timeout(min(seconds, 1.0))
            return seconds
        if signals_modified:
            try:
                # Restore colors and cycle durations while all lights stay frozen.
                for light, state, _, durations in saved_lights:
                    remaining()
                    light.set_state(state)
                    for getter, setter, value in zip(('get_red_time', 'get_yellow_time', 'get_green_time'),
                            ('set_red_time', 'set_yellow_time', 'set_green_time'), durations):
                        if not np.isclose(getattr(light, getter)(), value):
                            getattr(light, setter)(value)
                # One owned synchronous tick confirms state RPCs before unfreezing.
                frame = context['world'].tick(remaining())
                observed = _light_states(lights)
                expected = manifest['light_state_before']
                matches = all(a['state'] == b['state'] and np.allclose(a['durations'], b['durations'])
                              for a, b in zip(observed, expected))
                frozen = all(item['frozen'] for item in observed)
                manifest['light_restore_before_unfreeze'] = dict(frame=frame, observed=observed,
                    states_and_durations_match=matches, all_frozen=frozen)
                if context['world'].get_snapshot().frame != frame or not matches or not frozen:
                    raise RuntimeError('Signal state/duration restoration was not confirmed while frozen')
            except Exception as error:
                failures.append('Signal restore: ' + repr(error))
            try:
                remaining(allow_finalization=True)
                manifest['finalization_attempted']['global_unfreeze'] = True
                lights[0].freeze(saved_lights[0][2])
            except Exception as error:
                failures.append('Global freeze restore: ' + repr(error))
        if context is not None:
            manifest['owned_actor_ids'] = list(context['actor_ids'])
            manifest['owned_sensor_ids'] = list(context['sensor_ids'])
            try:
                budget = remaining(allow_finalization=True)
                manifest['finalization_attempted']['owned_cleanup'] = True
                manifest['cleanup'] = sim._cleanup_normal_context(context, primary_error is None, primary_error, budget)
                failures.extend(manifest['cleanup']['cleanup_errors'])
                if signals_modified:
                    # Read back light flags after the shared cleanup attempt.
                    observed = _light_states(lights)
                    expected = manifest['light_state_before']
                    matches = all(a['frozen'] == b['frozen'] and np.allclose(a['durations'], b['durations'])
                                  for a, b in zip(observed, expected))
                    manifest['light_restore_after_cleanup'] = dict(frame=context['world'].get_snapshot().frame,
                        observed=observed, freeze_and_durations_match=matches)
                    if not matches:
                        failures.append('Original freeze flags/durations were not confirmed after cleanup')
            except Exception as error:
                failures.append('Owned cleanup: ' + repr(error))
        manifest['cleanup_errors'] = failures
        # Restoration does not rewind simulation or phase clocks.
        manifest['elapsed_signal_phase_restored'] = False
        manifest['seconds'] = monotonic() - started
        manifest['peak_RSS_KiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if failures:
            manifest['status'] = 'failed_cleanup'
        try:
            _json(output / 'manifest.json', manifest)
        except Exception as error:
            # A reporting or cleanup failure must not hide the capture exception.
            if primary_error is None:
                raise
            print('Could not save failure manifest: ' + repr(error), file=sys.stderr)
        if failures and primary_error is None:
            raise RuntimeError('; '.join(failures))
        if failures:
            print('Cleanup also failed: ' + '; '.join(failures), file=sys.stderr)


def dataset_light_records(world):
    """Read every controller's actual stop lanes, including their world positions."""
    records = []
    for light in world.get_actors().filter('traffic.traffic_light'):
        stops = []
        for waypoint in light.get_stop_waypoints():
            point = waypoint.transform.location
            stops.append(dict(_waypoint_record(waypoint), x=point.x, y=point.y, z=point.z))
        affected = []
        for waypoint in light.get_affected_lane_waypoints():
            point = waypoint.transform.location
            affected.append(dict(_waypoint_record(waypoint), x=point.x, y=point.y, z=point.z))
        # Affected lanes veto false "no controller" cases; they never assign a label.
        records.append(dict(id=light.id, opendrive_id=light.get_opendrive_id(),
                            stop_waypoints=stops, affected_waypoints=affected))
    return records


def dataset_static_vehicle_records(world, semantic_types):
    """Read world-space vehicle components; IDs stay JSON integers, never float64."""
    import carla
    records = []
    for name in semantic_types:
        for obj in world.get_environment_objects(getattr(carla.CityObjectLabel, name)):
            corners = obj.bounding_box.get_world_vertices(carla.Transform())
            records.append(dict(id=int(obj.id), name=obj.name, semantic_type=name,
                                world_corners_raw=[[point.x, point.y, point.z] for point in corners]))
    return sorted(records, key=lambda record: (record['semantic_type'], record['name'], record['world_corners_raw']))


def static_vehicle_geometry_hash(records):
    """Pin map geometry without depending on runtime IDs or duplicate instance counts."""
    geometry = [{key: record[key] for key in ('name', 'semantic_type', 'world_corners_raw')} for record in records]
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()


def dataset_catalog(client, plan, split):
    """Inventory complete incoming paths without spawning, ticking or changing lights."""
    from av_rig_design.simulation.labels import resolve_dataset_signal
    world = client.get_world()
    road_map = world.get_map()
    expected_map = plan['splits'][split]['map_name']
    if road_map.name.split('/')[-1] != expected_map:
        raise ValueError(f'Expected {expected_map}; load the declared map before cataloging')
    if world.get_settings().synchronous_mode or any(
            actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for actor in world.get_actors()):
        raise ValueError('Dataset catalog requires an unused asynchronous world')
    records = dataset_light_records(world)
    stable_lights = {record['id']: record['opendrive_id'] for record in records}
    candidates, rejected = {}, {}
    low, high = plan['scene']['approach_distance_m']
    # Waypoint.next follows driving direction, including positive OpenDRIVE lanes.
    for start in road_map.generate_waypoints(5.0):
        if start.is_junction:
            continue
        path, waypoint, distance, junction = [], start, 0., None
        for _ in range(int(high / .5) + 2):
            point = waypoint.transform.location
            path.append(dict(_waypoint_record(waypoint), x=point.x, y=point.y, z=point.z,
                             distance_m=distance))
            following = waypoint.next(.5)
            if not following:
                break
            if all(item.is_junction for item in following):
                junction_ids = {item.get_junction().id for item in following}
                if len(junction_ids) == 1:
                    junction = next(iter(junction_ids))
                break
            if len(following) != 1 or following[0].is_junction:
                break
            distance += waypoint.transform.location.distance(following[0].transform.location)
            waypoint = following[0]
            if distance > high:
                break
        if junction is None or not low <= distance <= high:
            continue
        association = resolve_dataset_signal(path, records,
            max_distance_m=plan['scene']['max_signal_distance_m'],
            path_complete=True, inventory_complete=True)
        status = association['status']
        if status not in ('unique', 'absent'):
            rejected[status] = rejected.get(status, 0) + 1
            continue
        key = (junction, start.road_id, start.section_id, start.lane_id)
        # One stable approach per lane; prefer an ego position about 25 m upstream.
        score = abs(distance - 25.)
        if key in candidates and candidates[key][0] <= score:
            continue
        entry = dict(approach_id=':'.join(map(str, key)), junction_id=junction,
                     approach=_waypoint_record(start), path=path, status=status,
                     approach_world_pose_carla=start.transform.get_matrix(),
                     approach_pitch_degrees=float(start.transform.rotation.pitch),
                     approach_roll_degrees=float(start.transform.rotation.roll),
                     path_height_span_m=float(max(point['z'] for point in path) - min(point['z'] for point in path)),
                     distance_to_junction_m=distance,
                     signal_opendrive_id=(stable_lights[association['signal_id']] if status == 'unique' else None))
        candidates[key] = (score, entry)
    approaches = [pair[1] for _, pair in sorted(candidates.items())]
    counts = {status: sum(item['status'] == status for item in approaches) for status in ('unique', 'absent')}
    # Actor IDs change on reload; freeze only OpenDRIVE identities and map geometry.
    light_inventory = sorted((dict(opendrive_id=record['opendrive_id'], stop_waypoints=record['stop_waypoints'],
                                   affected_waypoints=record['affected_waypoints'])
                              for record in records), key=lambda record: str(record['opendrive_id']))
    static_vehicles = dataset_static_vehicle_records(world, plan['static_vehicle_classes'])
    return dict(schema_version=1, split=split, map_name=expected_map,
                map_fingerprint=canonical_opendrive_sha256(road_map.to_opendrive()),
                server_version=client.get_server_version(), approaches=approaches,
                approach_counts=counts, light_inventory=light_inventory,
                vehicle_label_scope=plan['vehicle_label_scope'],
                static_vehicle_classes=plan['static_vehicle_classes'],
                static_vehicle_component_count=len(static_vehicles),
                static_vehicle_geometry_sha256=static_vehicle_geometry_hash(static_vehicles),
                rejected_approach_counts=rejected,
                association='Driving-direction path before first junction; actual stop-waypoint matching')


def _dataset_teacher_sensors(context, plan, waypoint):
    """Leave annotation sensors alive so paint and rig RGB share the admitted tick."""
    import carla
    cfg = plan['paint_teacher']
    pose = waypoint.transform
    teacher_pose = carla.Transform(
        carla.Location(pose.location.x, pose.location.y, pose.location.z + cfg['height_m']),
        carla.Rotation(pitch=-90., yaw=pose.rotation.yaw))
    return _dataset_auxiliary_sensors(context, cfg, teacher_pose, ('rgb', 'semantic_segmentation', 'depth'))


def _dataset_auxiliary_sensors(context, cfg, pose, kinds, parent=None):
    """Register paired annotation sensors before any later initialization can fail."""
    sensors = []
    for kind in kinds:
        blueprint = context['world'].get_blueprint_library().find('sensor.camera.' + kind)
        for key, value in dict(image_size_x=cfg['width'], image_size_y=cfg['height'],
                               fov=cfg['fov'], sensor_tick=0.).items():
            blueprint.set_attribute(key, str(value))
        if parent is None:
            actor = context['world'].spawn_actor(blueprint, pose)
        else:
            actor = context['world'].spawn_actor(blueprint, pose, attach_to=parent)
        sensor = _register(context, actor, kind + '_sensor')
        frames = queue.Queue()
        sensor.listen(frames.put)
        sensors.append((sensor, frames))
    return sensors


def visibility_any(values):
    """Combine view evidence without turning an unknown view into a negative."""
    if any(value is True for value in values):
        return True
    return None if any(value is None for value in values) else False


def _restore_dataset_light_states(world, saved_lights, deadline, observations):
    """Confirm asynchronous light commands on at most three owned frozen ticks."""
    for light, state, _ in saved_lights:
        light.set_state(state)
    for attempt in range(1, 4):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError('Dataset light restoration deadline expired')
        frame = world.tick(remaining)
        states = [dict(actor_id=int(light.id), opendrive_id=light.get_opendrive_id(),
                       expected=str(state), observed=str(light.get_state()), frozen=bool(light.is_frozen()))
                  for light, state, _ in saved_lights]
        mismatches = [item['actor_id'] for item in states
                      if item['observed'] != item['expected'] or not item['frozen']]
        observations.append(dict(attempt=attempt, frame=int(frame), lights=states,
                                 mismatched_actor_ids=mismatches))
        if not mismatches:
            return
    raise RuntimeError('Original light states were not confirmed while frozen: '
                       + repr(observations[-1]))


def _confirm_dataset_light_freeze_flags(world, saved_lights, deadline, observations):
    """Wait for restored freeze flags in fresh asynchronous snapshots, without ticks."""
    while True:
        flags = [dict(actor_id=int(light.id), expected=frozen, observed=bool(light.is_frozen()))
                 for light, _, frozen in saved_lights]
        observations.append(dict(frame=int(world.get_snapshot().frame), lights=flags))
        if all(item['expected'] == item['observed'] for item in flags):
            return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError('Original traffic-light freeze flags differ after cleanup')
        world.wait_for_tick(remaining)


def observe_dataset_frame(world, snapshot, observer):
    """Read optional evidence at the admitted frame without changing capture behavior.

    Observers may inspect scene state only. This guard rejects a callback or
    another client advancing the world while that evidence is being read.
    """
    if observer is None:
        return None
    frame = int(snapshot.frame)
    if world.get_snapshot().frame != frame:
        raise RuntimeError('World advanced before the capture-frame observer')
    evidence = observer(world, snapshot)
    if not isinstance(evidence, dict):
        raise ValueError('Capture-frame observer must return structured evidence')
    if world.get_snapshot().frame != frame:
        raise RuntimeError('World advanced during the capture-frame observer')
    if 'frame' in evidence and evidence['frame'] != frame:
        raise ValueError('Observer evidence belongs to a different frame')
    return dict(evidence, frame=frame)


def _capture_dataset_frame(world, plan, cameras, teachers, auxiliary, iteration, *,
                           sensor_receive_timeout=None, sensor_diagnostics=None):
    """Tick once, receive all matching modalities, and verify the unchanged snapshot."""
    from av_rig_design.simulation import carla as sim
    frame = world.tick(plan['timeout'])
    started = monotonic() if sensor_receive_timeout is not None or sensor_diagnostics is not None else None
    deadline = None if sensor_receive_timeout is None else started + sensor_receive_timeout
    frame_context = dict(iteration=iteration, capture_iterations=plan['warmup_frames'] + 1,
        warmup=iteration < plan['warmup_frames'], shared_deadline=deadline is not None,
        receive_budget_seconds=plan['timeout'] if deadline is None else sensor_receive_timeout)

    def report(record):
        sensor_diagnostics(dict(frame_context, **record))

    diagnostics = report if sensor_diagnostics is not None else None
    receive_options = {}
    render_options = {}
    if deadline is not None or diagnostics is not None:
        receive_options = dict(deadline=deadline, diagnostics=diagnostics)
        render_options = dict(receive_deadline=deadline, sensor_diagnostics=diagnostics)

    def annotations(sensors, group):
        images = []
        for sensor, frames in sensors:
            options = receive_options
            if receive_options:
                options = dict(receive_options, sensor=dict(
                    sensor_label=group + '_' + sensor.type_id.rsplit('.', 1)[-1],
                    sensor_id=int(sensor.id), sensor_type=sensor.type_id))
            images.append(sim.receive_frame(frames, frame, plan['timeout'], **options))
        return images

    snapshot, primary_error = None, None
    try:
        # One opt-in deadline includes RGB decoding and every annotation queue.
        rgb, _, measurements = sim.render(cameras, None, 0, True, False, frame=frame,
            timeout=plan['timeout'], return_measurements=True, **render_options)
        teacher_images = annotations(teachers, 'teacher')
        view_annotations = [annotations(pair, f'rig_{index}') for index, pair in enumerate(auxiliary)]
        snapshot = world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError('Another client advanced the dataset world')
        return frame, rgb, measurements, teacher_images, view_annotations, snapshot
    except BaseException as error:
        primary_error = error
        raise
    finally:
        if diagnostics is not None:
            record = dict(event='sensor_frame', target_frame=int(frame),
                actual_frame=None if snapshot is None else int(snapshot.frame),
                status='received' if primary_error is None else 'failed', wait_seconds=monotonic()-started,
                sensor_count=len(cameras) + len(teachers) + sum(map(len, auxiliary)))
            if primary_error is not None:
                record['error'] = repr(primary_error)
            sim._report_sensor_diagnostic(diagnostics, record, primary_error)


def capture_dataset_sample(client, plan, catalog, approach, rig, scene_seed, signal_state,
                           lane_negative_valid=None, cleanup_record=None, frame_observer=None,
                           recorded_npcs=None, sensor_receive_timeout=None, sensor_diagnostics=None,
                           native_vehicle_lane=False):
    """Capture one static scene/rig with current vehicle, paint and signal labels.

    This is EC518 research data. It does not reproduce DISeR's moving traffic.
    Every created actor belongs to this capture; a finally block restores the world.
    Only canonical replay supplies recorded_npcs; ordinary collection keeps its sampler.
    An explicit sensor timeout bounds the complete receive phase after each tick;
    None retains the original timeout separately for each sensor queue.
    """
    import carla
    from av_rig_design.simulation import carla as sim
    from av_rig_design.simulation.labels import (dataset_signal_visibility, lane_coverage, resolve_dataset_signal,
                                     static_vehicle_boxes_to_ego)
    if (sensor_receive_timeout is not None and (isinstance(sensor_receive_timeout, bool)
            or not isinstance(sensor_receive_timeout, Real) or not np.isfinite(sensor_receive_timeout)
            or sensor_receive_timeout <= 0)):
        raise ValueError('Sensor receive timeout must be a finite positive number or None')
    if sensor_diagnostics is not None and not callable(sensor_diagnostics):
        raise ValueError('Sensor diagnostics must be a callable or None')
    started = monotonic()
    world = client.get_world()
    if world.get_map().name.split('/')[-1] != catalog['map_name']:
        raise ValueError('Dataset map changed after its frozen catalog')
    if world.get_settings().synchronous_mode or any(
            actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for actor in world.get_actors()):
        raise ValueError('Capture requires an exclusive empty asynchronous world')
    records = dataset_light_records(world)
    association = resolve_dataset_signal(approach['path'], records,
        max_distance_m=plan['scene']['max_signal_distance_m'], path_complete=True, inventory_complete=True)
    if association['status'] != approach['status']:
        raise ValueError('Governing-signal association differs from the frozen catalog')
    static_records = dataset_static_vehicle_records(world, plan['static_vehicle_classes'])
    if static_vehicle_geometry_hash(static_records) != catalog['static_vehicle_geometry_sha256']:
        raise ValueError('Static vehicle geometry differs from the frozen map inventory')
    lights = list(world.get_actors().filter('traffic.traffic_light'))
    governing = world.get_actor(association['signal_id']) if association['status'] == 'unique' else None
    if governing is not None and governing.get_opendrive_id() != approach['signal_opendrive_id']:
        raise ValueError('Governing controller identity changed')
    saved_lights = [(light, light.get_state(), bool(light.is_frozen())) for light in lights]
    if len({row[2] for row in saved_lights}) > 1:
        raise ValueError('Global freeze API cannot restore mixed initial freeze flags')
    context = sim._normal_context(world, client)
    rng = np.random.default_rng(scene_seed)
    result, primary_error, lights_modified = None, None, False
    try:
        # Hold actors and controller state fixed; only this function advances ticks.
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = plan['fixed_delta_seconds']
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        if lights:
            lights_modified = True
            lights[0].freeze(True)
        if governing is not None:
            governing.set_state(getattr(carla.TrafficLightState, ('Red', 'Yellow', 'Green')[signal_state]))
        weights = np.array([sim.weather_ps[key] for key in sim.weather_ps])
        weather_key = list(sim.weather_ps)[int(rng.choice(len(weights), p=weights / weights.sum()))]
        world.set_weather(sim.name2weather[weather_key])
        road_map = world.get_map()
        spec = approach['approach']
        waypoint = road_map.get_waypoint_xodr(spec['road_id'], spec['lane_id'], spec['s_m'])
        if waypoint is None or waypoint.section_id != spec['section_id']:
            raise ValueError('Frozen ego approach no longer exists')
        pose = waypoint.transform
        pose.location.z += plan['scene']['spawn_clearance_m']
        ego = _spawn_vehicle(context, dict(blueprint='vehicle.tesla.model3'), pose)
        if recorded_npcs is None:
            blueprints = [bp for bp in world.get_blueprint_library().filter('vehicle.*')
                          if bp.has_attribute('number_of_wheels') and int(bp.get_attribute('number_of_wheels')) == 4]
            nearby = [wp for wp in road_map.generate_waypoints(3.)
                      if 5. < wp.transform.location.distance(waypoint.transform.location) < plan['scene']['npc_radius_m']]
            npc_min, npc_max = plan['scene']['npc_count']
            requested_npcs = int(rng.integers(npc_min, npc_max + 1))
            npcs = []
            for index in rng.permutation(len(nearby)):
                if len(npcs) == requested_npcs:
                    break
                blueprint = blueprints[int(rng.integers(len(blueprints)))]
                if blueprint.has_attribute('color'):
                    blueprint.set_attribute('color', ','.join(map(str, rng.integers(0, 256, 3))))
                npc_pose = nearby[int(index)].transform
                npc_pose.location.z += plan['scene']['spawn_clearance_m']
                try:
                    npc = world.spawn_actor(blueprint, npc_pose)
                except RuntimeError:
                    continue
                _register(context, npc, 'vehicle')
                npc.set_simulate_physics(False)
                npcs.append(npc)
            if len(npcs) != requested_npcs:
                raise RuntimeError(f'Only {len(npcs)}/{requested_npcs} static traffic actors could spawn')
        else:
            # A seed cannot recreate historical CARLA list ordering. Use the
            # pinned actors, while retaining the original scene-count RNG draw.
            npc_min, npc_max = plan['scene']['npc_count']
            requested_npcs = int(rng.integers(npc_min, npc_max + 1))
            npcs = _spawn_recorded_npcs(context, recorded_npcs, requested_npcs)
        cameras, _ = sim.get_cameras(rig, None, rig[0][-1], world, plan['camera']['width'],
            plan['camera']['height'], ego, None, False,
            on_spawn=lambda actor, role: _register(context, actor, role))
        auxiliary = []
        for x, y, z, pitch, yaw, fov in rig:
            mount = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(pitch=pitch, yaw=yaw))
            cfg = dict(width=plan['camera']['width'], height=plan['camera']['height'], fov=fov)
            auxiliary.append(_dataset_auxiliary_sensors(context, cfg, mount, ('semantic_segmentation', 'depth'), ego))
        teachers = _dataset_teacher_sensors(context, plan, waypoint)
        setup_done = monotonic()
        # Drain every modality on every tick to bound sensor queues during warmup.
        for iteration in range(plan['warmup_frames'] + 1):
            frame, rgb, measurements, teacher_images, view_annotations, snapshot = _capture_dataset_frame(
                world, plan, cameras, teachers, auxiliary, iteration,
                sensor_receive_timeout=sensor_receive_timeout, sensor_diagnostics=sensor_diagnostics)
        capture_done = monotonic()
        boxes, intrinsics, extrinsics, metadata = sim._normal_frame_record(ego, npcs, cameras, measurements, snapshot)
        npc_boxes = np.asarray(boxes, np.float64).reshape(-1, 4, 8)
        camera_semantic, camera_depth = [], []
        for measured, pair in zip(measurements, view_annotations):
            if any(image.frame != frame or not np.allclose(image.transform.get_matrix(),
                    measured['rgb'].transform.get_matrix(), atol=1e-6) for image in pair):
                raise ValueError('Rig RGB/semantic/depth frames or measured poses differ')
            raw_semantic = np.frombuffer(pair[0].raw_data, np.uint8).reshape(pair[0].height, pair[0].width, 4)
            raw_depth = np.frombuffer(pair[1].raw_data, np.uint8).reshape(pair[1].height, pair[1].width, 4)
            camera_semantic.append(raw_semantic[:, :, 2].copy())
            camera_depth.append(((raw_depth[:, :, 2].astype(np.float32) + 256 * raw_depth[:, :, 1].astype(np.float32)
                                  + 65536 * raw_depth[:, :, 0].astype(np.float32)) * (1000 / 16777215)).astype(np.float32))
        raw = [np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
               for image in teacher_images]
        cfg = plan['paint_teacher']
        fov = float(teachers[0][0].attributes['fov'])
        focal = cfg['width'] / (2 * np.tan(np.radians(fov) / 2))
        teacher = dict(rgb=raw[0][:, :, :3][:, :, ::-1].copy(), semantic=raw[1][:, :, 2].copy(),
            depth_m=((raw[2][:, :, 2].astype(np.float32) + 256 * raw[2][:, :, 1].astype(np.float32)
                      + 65536 * raw[2][:, :, 0].astype(np.float32)) * (1000 / 16777215)).astype(np.float32),
            intrinsics=np.array([[focal, 0., cfg['width'] / 2], [0., focal, cfg['height'] / 2], [0., 0., 1.]]),
            sensor_to_world=np.asarray(teacher_images[0].transform.get_matrix()),
            roadline_tag=int(carla.CityObjectLabel.RoadLines), frame=int(frame),
            rgb_frame=teacher_images[0].frame, semantic_frame=teacher_images[1].frame,
            depth_frame=teacher_images[2].frame, ground_z=waypoint.transform.location.z,
            depth_convention=cfg['depth_convention'], max_ground_error_m=cfg['max_ground_error_m'])
        if any(image.frame != frame or (image.width, image.height) != (cfg['width'], cfg['height'])
               or not np.allclose(image.transform.get_matrix(), teacher['sensor_to_world'], atol=1e-6)
               for image in teacher_images):
            raise ValueError('Teacher modalities do not share the admitted frame and geometry')
        ego_to_world = np.asarray(snapshot.find(ego.id).get_transform().get_matrix())
        # Environment boxes are already WORLD coordinates. Reorder bottom corners
        # before transforming once into ego, then union with current-frame NPCs.
        static_world_boxes = np.asarray([record['world_corners_raw'] for record in static_records], np.float64).reshape(-1, 8, 3)
        static_ego_boxes = static_vehicle_boxes_to_ego(static_world_boxes, ego_to_world)
        boxes = np.concatenate((npc_boxes, static_ego_boxes), axis=0)
        # New maps have no inherited paint review: unreviewed negatives stay unknown.
        teacher['lane_negative_valid'] = (np.zeros((200, 200), bool) if lane_negative_valid is None
                                           else np.asarray(lane_negative_valid, bool))
        if native_vehicle_lane:
            # New PPO development uses the same NPC-only/native teacher definition
            # as broad-road TRAIN, while preserving these fixed replay arrangements.
            from av_rig_design.data_collection.diser_annotations import strict_lane_from_teacher
            teacher.update(road_tag=int(carla.CityObjectLabel.Roads),
                nonpaint_ground_tags=dict(Sidewalk=int(carla.CityObjectLabel.Sidewalks),
                                          Terrain=int(carla.CityObjectLabel.Terrain)))
            boxes = npc_boxes
            lane, valid, paint = strict_lane_from_teacher(teacher, ego_to_world, frame)
        else:
            lane, valid, paint = build_lane_bev(teacher, ego_to_world, plan['bev'])
        boxes_world = []
        if governing is not None:
            boxes_world = [[[point.x, point.y, point.z] for point in box.get_world_vertices(carla.Transform())]
                           for box in governing.get_light_boxes()]
            state_readback = str(governing.get_state()).split('.')[-1]
            if state_readback != ('Red', 'Yellow', 'Green')[signal_state] or not governing.is_frozen():
                raise ValueError('Captured governing state differs from the requested frozen phase')
        else:
            state_readback = None
        visible = [dataset_signal_visibility(boxes_world, K, E, ego_to_world, semantic, depth,
                    int(carla.CityObjectLabel.TrafficLight), signal_present=governing is not None)
                   for K, E, semantic, depth in zip(intrinsics, extrinsics, camera_semantic, camera_depth)]
        if world.get_snapshot().frame != frame:
            raise RuntimeError('World advanced during dataset label construction')
        metadata.update(label_frame=int(frame), signal_frame=int(frame), lane_source_frame=int(frame),
            signal_association=association, signal_presence=governing is not None, signal_presence_valid=True,
            signal_visibility=visible, signal_any_in_fov=visibility_any([item['in_fov'] for item in visible]),
            signal_visible=visibility_any([item['visible'] for item in visible]),
            actual_signal_state=state_readback, approach_id=approach['approach_id'],
            governing_signal_boxes_world_carla=boxes_world, traffic_light_semantic_tag=int(carla.CityObjectLabel.TrafficLight),
            junction_id=approach['junction_id'], map_fingerprint=catalog['map_fingerprint'],
            map_name=catalog['map_name'], scene_seed=int(scene_seed), weather_key=int(weather_key),
            weather=sim._scalar_attributes(world.get_weather()), requested_npcs=requested_npcs,
            actual_npcs=len(npcs), static_actors=True, paint=paint, lane_status='candidate_unverified',
            ego_blueprint=ego.type_id, ego_color=ego.attributes.get('color'),
            npc_actors=[dict(actor_id=int(npc.id), blueprint=npc.type_id,
                             color=npc.attributes.get('color'),
                             world_pose_carla=snapshot.find(npc.id).get_transform().get_matrix()) for npc in npcs],
            world_settings=sim._scalar_attributes(world.get_settings()),
            vehicle_label_scope=plan['vehicle_label_scope'],
            static_vehicle_components=[{key: record[key] for key in ('id', 'name', 'semantic_type')}
                                       for record in static_records],
            static_vehicle_component_count=len(static_records),
            static_vehicle_geometry_sha256=catalog['static_vehicle_geometry_sha256'],
            lane_coverage=lane_coverage(lane[0], valid[0]),
            teacher_ground_z=teacher['ground_z'], roadline_tag=teacher['roadline_tag'],
            road_semantic_tag=int(carla.CityObjectLabel.Roads),
            teacher_depth_convention=cfg['depth_convention'], max_ground_error_m=cfg['max_ground_error_m'])
        if native_vehicle_lane:
            metadata.update(vehicle_label_scope='npc_only',
                native_ground_tags=teacher['nonpaint_ground_tags'], native_lane_evidence=paint)
        # Live optimization may need extra matched-scene evidence before cleanup.
        # The existing collector supplies no observer and follows its original path.
        observation = observe_dataset_frame(world, snapshot, frame_observer)
        if recorded_npcs is not None:
            metadata['npc_placement'] = 'canonical_recorded_v1'
        if observation is not None:
            metadata['frame_observation'] = observation
        result = dict(image=np.asarray(rgb, np.uint8).transpose(0, 3, 1, 2),
            intrinsics=intrinsics.astype(np.float32), extrinsics=extrinsics.astype(np.float32),
            bev=build_vehicle_bev(boxes, plan['bev'])[0],
            lane_bev=lane if native_vehicle_lane else lane[0],
            lane_valid=valid if native_vehicle_lane else valid[0],
            signal_state=np.array(signal_state if governing is not None else -1, np.int64),
            signal_eligible=np.array(governing is not None, bool),
            camera_world_poses_carla=np.asarray(metadata['camera_world_poses_carla']),
            camera_ego_poses_carla=np.asarray(metadata['camera_ego_poses_carla']),
            ego_world_pose_carla=ego_to_world, vehicle_boxes_ego_carla=np.asarray(boxes).reshape(-1, 4, 8),
            npc_vehicle_boxes_ego_carla=npc_boxes, static_vehicle_boxes_world_carla=static_world_boxes,
            static_vehicle_boxes_ego_carla=static_ego_boxes,
            rgb_frame_ids=np.asarray(metadata['rgb_frame_ids'], np.int64), snapshot_frame=np.array(frame, np.int64),
            rig_configuration=np.asarray(rig, np.float64), teacher_semantic_ids=teacher['semantic'],
            camera_semantic_ids=np.asarray(camera_semantic, np.uint8), camera_depth_m=np.asarray(camera_depth, np.float32),
            semantic_frame_ids=np.full(len(cameras), frame, np.int64), depth_frame_ids=np.full(len(cameras), frame, np.int64),
            teacher_depth_m=teacher['depth_m'], teacher_intrinsics=teacher['intrinsics'],
            teacher_sensor_to_world=teacher['sensor_to_world'], teacher_frame=np.array(frame, np.int64),
            teacher_negative_valid=teacher['lane_negative_valid'],
            teacher_rgb=teacher['rgb'], metadata=metadata)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        cleanup_started = monotonic()
        failures = []
        cleanup_deadline = cleanup_started + plan['timeout']
        state_observations, freeze_observations = [], []
        # State setters are asynchronous; another frozen tick can confirm a late command.
        if lights_modified:
            try:
                _restore_dataset_light_states(world, saved_lights, cleanup_deadline, state_observations)
            except Exception as error:
                failures.append('Signal colors: ' + repr(error))
            try:
                lights[0].freeze(saved_lights[0][2])
            except Exception as error:
                failures.append('Signal freeze flags: ' + repr(error))
        report = sim._cleanup_normal_context(context, primary_error is None, primary_error, plan['timeout'])
        failures.extend(report['cleanup_errors'])
        # After asynchronous settings return, observe fresh snapshots without advancing ticks.
        if lights_modified:
            try:
                _confirm_dataset_light_freeze_flags(world, saved_lights, cleanup_deadline, freeze_observations)
            except Exception as error:
                failures.append('Signal freeze confirmation: ' + repr(error))
        report['signal_state_restoration'] = state_observations
        report['signal_freeze_restoration'] = freeze_observations
        report['cleanup_errors'] = failures
        report['elapsed_signal_phase_restored'] = False
        if cleanup_record is not None:
            cleanup_record.update(report)
        if result is not None:
            result['metadata']['cleanup'] = report
            result['metadata']['timing_seconds'] = dict(scene_and_sensors=setup_done-started,
                synchronized_capture=capture_done-setup_done, labels=cleanup_started-capture_done,
                cleanup=monotonic()-cleanup_started)
        if failures:
            raise RuntimeError('Dataset cleanup failed: ' + '; '.join(failures)) from primary_error
    return result


def main():
    """Validate locally or collect one bounded pilot from the supplied plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output', type=Path, help='New run directory (default: outputs/diagnostics/<timestamp>_label-pilot; America/New_York time)')
    parser.add_argument('--validate-config', action='store_true', help='Validate local plan/map fingerprint; no simulator connection')
    args = parser.parse_args()
    plan = load_plan(args.config)
    if args.validate_config:
        print(json.dumps(dict(status='valid_offline_plan', live_verified=False,
                              junction_id=plan['scene']['junction_id'], split='train')))
    else:
        if args.output is None:
            args.output = default_output('diagnostics', 'label-pilot')
        result = collect(plan, args.output)
        print(json.dumps(dict(status=result['status'], output=str(args.output.resolve()),
                              training_cases=sum(case['train_eligible'] for case in result['cases']),
                              frames=[case['frame'] for case in result['cases']],
                              cleanup_errors=result['cleanup_errors'])))


if __name__ == '__main__':
    main()
