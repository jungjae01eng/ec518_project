"""Collect one fixed training-intersection label pilot, without loading a model."""

import argparse
import hashlib
from importlib.metadata import version as package_version
import json
from pathlib import Path
import queue
import resource
import sys
from time import monotonic

import numpy as np
from PIL import Image

from src.multitask_labels import (build_lane_bev, build_vehicle_bev,
                                 canonical_opendrive_sha256, load_plan,
                                 resolve_governing_signal, signal_visibility, validate_sample)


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
    from src import sim_nuscenes as sim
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
    from src import sim_nuscenes as sim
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
    from src import sim_nuscenes as sim
    # Protect previous runs and record the exact configuration/source versions.
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError('Use a fresh or empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    source = Path(__file__).resolve()
    files = (source, source.parent / 'src/multitask_labels.py', source.parent / 'src/sim_nuscenes.py')
    manifest = dict(status='failed', scope=plan['scope'], config=plan, cases=[],
                    lane_status='candidate_unverified', endpoint=dict(host='127.0.0.1', port=2000),
                    runtime=dict(python=sys.executable, python_version=sys.version.split()[0],
                                 numpy=np.__version__, carla_version=package_version('carla'),
                                 carla_source=carla.__file__, client_supplied=client is not None),
                    source_sha256={str(p.relative_to(source.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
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


def main():
    """Validate locally or collect one bounded pilot from the supplied plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-config', action='store_true', help='Validate local plan/map fingerprint; no simulator connection')
    args = parser.parse_args()
    plan = load_plan(args.config)
    if args.validate_config:
        print(json.dumps(dict(status='valid_offline_plan', live_verified=False,
                              junction_id=plan['scene']['junction_id'], split='train')))
    elif args.output is None:
        parser.error('--output is required for collection')
    else:
        result = collect(plan, args.output)
        print(json.dumps(dict(status=result['status'], output=str(args.output.resolve()),
                              training_cases=sum(case['train_eligible'] for case in result['cases']),
                              frames=[case['frame'] for case in result['cases']],
                              cleanup_errors=result['cleanup_errors'])))


if __name__ == '__main__':
    main()
