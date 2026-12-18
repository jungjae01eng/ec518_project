import json
import os
import sys
import queue
import pygame
import numpy as np
import weakref
from time import sleep, time, monotonic
from glob import glob
import carla
from pygame.locals import K_0, K_9, K_ESCAPE, K_SPACE, K_d, K_a, K_s, K_w

from av_rig_design.simulation.scene import (add_npcs, init_env, ClientSideBoundingBoxes,
                    weather_ps, name2weather, save_data, CAMORDER, bbox_to_2d_lim,
                    determine_filter)
from av_rig_design.simulation.vehicle_annotation import auto_annotate

_LEGACY_LOADED = False


def _load_legacy_dependencies():
    """Load the inherited traffic and visualization dependencies when used."""
    global _LEGACY_LOADED, carla, pygame
    global K_0, K_9, K_ESCAPE, K_SPACE, K_d, K_a, K_s, K_w
    global add_npcs, init_env, ClientSideBoundingBoxes, weather_ps, name2weather
    global save_data, CAMORDER, bbox_to_2d_lim, determine_filter, auto_annotate
    if _LEGACY_LOADED:
        return
    # Preserve the historical client lookup only for the inherited traffic path.
    carla_path = os.environ.get('CARLAPATH')
    if carla_path:
        for path in (os.path.join(carla_path, 'dist/carla-0.9.11-py3.7-linux-x86_64.egg'), carla_path):
            if path not in sys.path:
                sys.path.append(path)
    _LEGACY_LOADED = True


def _report_sensor_diagnostic(callback, record, primary_error):
    """Keep a sensor failure primary if its diagnostic destination also fails."""
    try:
        callback(record)
    except Exception as error:
        if primary_error is None:
            raise
        print('Sensor diagnostics also failed: ' + repr(error), file=sys.stderr)


def receive_frame(sensor_queue, frame, timeout, *, deadline=None, diagnostics=None, sensor=None):
    """Match one exact frame, optionally sharing a deadline across all frame sensors."""
    started = monotonic()
    shared_deadline = deadline is not None
    deadline = started + timeout if deadline is None else deadline
    identity = {} if sensor is None else sensor
    label = identity.get('sensor_label', 'RGB')
    last_frame, stale_frames, actual_frame, primary_error = None, 0, None, None
    status = 'error'
    try:
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f'No {label} callback for simulation frame {frame}')
            try:
                image = sensor_queue.get(timeout=remaining)
            except queue.Empty as error:
                raise TimeoutError(f'No {label} callback for simulation frame {frame}') from error
            last_frame = int(image.frame)
            # An opt-in frame budget also bounds a callback returned after its wait.
            # The default path retains its original per-queue receive semantics.
            if shared_deadline and monotonic() > deadline:
                raise TimeoutError(f'No {label} callback within the budget for simulation frame {frame}')
            if image.frame == frame:
                status, actual_frame = 'received', int(image.frame)
                return image
            if image.frame > frame:
                status = 'future_frame'
                raise RuntimeError(f'Sensor advanced to {image.frame}, expected {frame}; check tick owner')
            stale_frames += 1
    except BaseException as error:
        if isinstance(error, TimeoutError):
            status = 'timeout'
        primary_error = error
        raise
    finally:
        if diagnostics is not None:
            finished = monotonic()
            record = dict(identity, event='sensor_wait', target_frame=int(frame), status=status,
                wait_seconds=finished-started, remaining_budget_seconds=max(0., deadline-finished),
                stale_frames=stale_frames, last_received_frame=last_frame, actual_frame=actual_frame)
            if primary_error is not None:
                record['error'] = repr(primary_error)
            _report_sensor_diagnostic(diagnostics, record, primary_error)


def _scalar_attributes(value):
    """Record comparable public settings in the installed CARLA release."""
    attributes = {}
    for name in dir(value):
        if not name.startswith('_'):
            item = getattr(value, name)
            if item is None or isinstance(item, (bool, int, float, str)):
                attributes[name] = item
    return attributes


def _state_matches(expected, actual):
    """Compare restored scalar state, allowing CARLA's float roundoff."""
    for name, value in expected.items():
        if name not in actual:
            return False
        other = actual[name]
        if isinstance(value, float):
            if other is None or not np.isclose(value, other, rtol=0, atol=1e-6):
                return False
        elif value != other:
            return False
    return True


def _restoration_observation(world, expected):
    """Read restored state and identify differing fields, including nullable ones."""
    observed, checks, differences = {}, {}, {}
    for name, getter in (('weather', world.get_weather), ('settings', world.get_settings)):
        try:
            actual = _scalar_attributes(getter())
            observed[name] = actual
            differences[name] = {
                key: dict(expected=value, actual=actual.get(key, '<missing>'))
                for key, value in expected[name].items()
                if not _state_matches({key: value}, actual)}
            checks[name] = not differences[name]
        except Exception as error:
            observed[name] = dict(read_error=repr(error))
            differences[name] = dict(read_error=repr(error))
            checks[name] = False
    return observed, checks, differences


def _cleanup_known_capture(context, completed, primary_error, timeout):
    """Restore state and verify convergence without advancing a synchronous world.

    CARLA getters can briefly reflect an older snapshot after restoration RPCs.
    An originally asynchronous world supplies fresh snapshots naturally; an
    originally synchronous world is only polled and never explicitly ticked.
    """
    started = monotonic()
    deadline = started + timeout
    report = dict(completed=completed, pending=False, task_actor_count=len(context['actor_ids']),
                  task_actor_ids=list(context['actor_ids']), owned_actor_ids=list(context['actor_ids']),
                  actor_roles=dict(context['actor_roles']), sensor_actor_ids=list(context['sensor_ids']),
                  destroy_responses=list(context.get('destroy_history', [])), remaining_actor_ids=[], cleanup_errors=[],
                  primary_error=repr(primary_error) if primary_error else None,
                  restore_checks={}, verification_mode='no task actors were created')
    world = context.get('world')
    if world is None:
        report['restoration_elapsed_seconds'] = monotonic() - started
        return report

    # Stop the listener once and retain destruction confirmations across retries.
    confirmed = set(context.get('confirmed_destroyed_actor_ids', []))
    sensor = context.get('sensor')
    if sensor is not None and not context.get('sensor_stopped', False):
        if sensor.id in confirmed:
            context['sensor_stopped'] = True
        else:
            try:
                sensor.stop()
                context['sensor_stopped'] = True
            except Exception as error:
                report['sensor_stop_error'] = repr(error)
    actor_ids = list(reversed(context['actor_ids']))
    requested_ids = [actor_id for actor_id in actor_ids if actor_id not in confirmed]
    report['destroy_requests_this_attempt'] = requested_ids
    report['destroy_request_errors'] = []
    if requested_ids:
        try:
            import carla
            responses = context['client'].apply_batch_sync(
                [carla.command.DestroyActor(actor_id) for actor_id in requested_ids], False)
            history = [dict(actor_id=actor_id, error=response.error)
                       for actor_id, response in zip(requested_ids, responses)]
            report['destroy_responses'].extend(history)
            confirmed.update(item['actor_id'] for item in history if not item['error'])
        except Exception as error:
            report['destroy_request_errors'].append(f'Actor destruction request failed: {error}')
    context['destroy_history'] = list(report['destroy_responses'])
    context['confirmed_destroyed_actor_ids'] = sorted(confirmed)
    report['rpc_confirmed_actor_ids'] = sorted({item['actor_id'] for item in report['destroy_responses'] if not item['error']})

    # Issue each restore command once. Temporary getter mismatches are evidence,
    # rather than final errors, until the shared verification deadline expires.
    expected = dict(weather=context['weather_values'], settings=context['settings_values'])
    report['expected_restoration_state'] = expected
    report['restore_command_errors'] = []
    for name, restore in (
            ('weather', lambda: world.set_weather(context['weather'])),
            ('settings', lambda: world.apply_settings(context['settings']))):
        try:
            restore()
        except Exception as error:
            report['restore_command_errors'].append(f'{name} restoration request failed: {error}')
    observed, checks, differences = _restoration_observation(world, expected)
    report['initial_restoration_observation'] = observed
    report['initial_restoration_differences'] = differences
    original_synchronous = context['settings'].synchronous_mode
    fresh_snapshot = False
    report['remaining_actor_ids'] = None if original_synchronous and actor_ids else list(actor_ids)
    report['verification_mode'] = ('destroy_rpc_confirmation; synchronous snapshot not advanced'
                                   if original_synchronous else 'fresh asynchronous snapshot; no explicit cleanup tick')

    # Snapshot waits are passive. No cleanup path calls world.tick or loads a map.
    while True:
        actors_verified = (set(actor_ids).issubset(confirmed) if original_synchronous
                           else fresh_snapshot and not report['remaining_actor_ids'])
        if all(checks.values()) and actors_verified:
            break
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        if original_synchronous:
            sleep(min(0.01, remaining))
        else:
            try:
                world.wait_for_tick(remaining)
                fresh_snapshot = True
                present = {actor.id for actor in world.get_actors()}
                report['remaining_actor_ids'] = sorted(set(actor_ids) & present)
                confirmed.update(set(actor_ids) - present)
            except Exception as error:
                report['snapshot_verification_error'] = repr(error)
                observed, checks, differences = _restoration_observation(world, expected)
                break
        observed, checks, differences = _restoration_observation(world, expected)

    # Only unresolved final differences fail cleanup; keep both reads auditable.
    report['restore_checks'] = checks
    report['final_restoration_observation'] = observed
    report['final_restoration_differences'] = differences
    report['fresh_snapshot_observed'] = fresh_snapshot
    report['restoration_elapsed_seconds'] = monotonic() - started
    for name, restored in checks.items():
        if not restored:
            report['cleanup_errors'].append(
                f'{name} restoration did not converge within {timeout:g}s: '
                + json.dumps(differences[name], sort_keys=True))
    if original_synchronous:
        unresolved = sorted(set(actor_ids) - confirmed)
        if unresolved:
            report['cleanup_errors'].append(f'Actor destruction not confirmed: {unresolved}')
    elif not fresh_snapshot or report['remaining_actor_ids']:
        report['cleanup_errors'].append(
            'Actor removal not verified by a fresh asynchronous snapshot; remaining IDs: '
            + repr(report['remaining_actor_ids']))
    context['confirmed_destroyed_actor_ids'] = sorted(confirmed)
    report['confirmed_destroyed_actor_ids'] = sorted(confirmed)
    return report


def render(cameras, display, current_ix, headless, filter_occluded,
           frame=None, timeout=30.0, return_measurements=False,
           receive_deadline=None, sensor_diagnostics=None):
    _load_legacy_dependencies()
    img_data = []
    depth_data_1 = []
    measurements = []
    #depth_data_2 = []
    for index, cam in enumerate(cameras):
        receive_options = {}
        if receive_deadline is not None or sensor_diagnostics is not None:
            receive_options = dict(deadline=receive_deadline, diagnostics=sensor_diagnostics,
                sensor=dict(sensor_label=f'rig_{index}_rgb', sensor_id=int(cam['cam'].id),
                            sensor_type=cam['cam'].type_id))
        image = (receive_frame(cam['queue'], frame, timeout, **receive_options) if frame is not None
                 else cam['queue'].get(timeout=timeout))
        measurements.append(dict(rgb=image))
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3]
        array = array[:, :, ::-1]
        img_data.append(array.copy())
    if filter_occluded:
        for index, cam in enumerate(cameras):
            receive_options = {}
            if receive_deadline is not None or sensor_diagnostics is not None:
                receive_options = dict(deadline=receive_deadline, diagnostics=sensor_diagnostics,
                    sensor=dict(sensor_label=f'rig_{index}_depth', sensor_id=int(cam['depth_cam'].id),
                                sensor_type=cam['depth_cam'].type_id))
            image = (receive_frame(cam['depth_q'], frame, timeout, **receive_options) if frame is not None
                     else cam['depth_q'].get(timeout=timeout))
            measurements[index]['depth_frame'] = int(image.frame)
            image.convert(carla.ColorConverter.Depth)
            array = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height,image.width,4))[:,:,0] * 1000 / 255
            #array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            #array = np.reshape(array, (image.height, image.width, 4))
            #array = array[:, :, :3]
            #array = array[:, :, ::-1]
            depth_data_1.append(array.copy())

    """
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            depth_data_2.append(array.copy())
    if filter_occluded:
        for cam in cameras:
            image = cam['depth_q'].get()
            image.convert(carla.ColorConverter.Depth)
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            depth_data_1.append(array.copy())
    """
    if not headless:
        surface = pygame.surfarray.make_surface(img_data[current_ix].swapaxes(0, 1))
        display.blit(surface, (0, 0))
    if return_measurements:
        return img_data, depth_data_1, measurements
    return img_data, depth_data_1 #, depth_data_2


def camera_blueprint(world, width, height, VIEW_FOV, motion_blur_strength, depth_camera=False):
    """
    Returns camera blueprint.
    """
    bp_name = 'sensor.camera.depth' if depth_camera else 'sensor.camera.rgb'
    camera_bp = world.get_blueprint_library().find(bp_name)
    camera_bp.set_attribute('image_size_x', str(width))
    camera_bp.set_attribute('image_size_y', str(height))
    camera_bp.set_attribute('fov', str(VIEW_FOV))

    if motion_blur_strength is not None and not depth_camera:
        print('setting blur', motion_blur_strength)
        camera_bp.set_attribute('motion_blur_intensity', str(motion_blur_strength))
        camera_bp.set_attribute('motion_blur_max_distortion', str(motion_blur_strength))

    return camera_bp


def get_default_cameras(calib, world, width, height, car, motion_blur_strength, cam_adjust, filter_occluded, on_spawn=None):
    _load_legacy_dependencies()
    cameras = []
    intrins = []
    for camname in CAMORDER:
        info = calib[camname]
        print(info['fov'])
        camera_transform = carla.Transform(carla.Location(x=info['trans'][0], y=info['trans'][1], z=info['trans'][2]),
                                           carla.Rotation(yaw=info['yaw']+cam_adjust[camname]['yaw'], pitch=0.0, roll=0.0))

        camera = world.spawn_actor(camera_blueprint(world, width, height, info['fov']+cam_adjust[camname]['fov'], motion_blur_strength), camera_transform, attach_to=car)
        if on_spawn is not None:
            on_spawn(camera, 'rgb_sensor')
        if filter_occluded:
            depth_camera = world.spawn_actor(camera_blueprint(world, width, height, info['fov']+cam_adjust[camname]['fov'], motion_blur_strength, depth_camera=True), camera_transform, attach_to=car)
            if on_spawn is not None:
                on_spawn(depth_camera, 'depth_sensor')

        calibration = np.identity(3)
        calibration[0, 2] = width / 2.0
        calibration[1, 2] = height / 2.0
        calibration[0, 0] = calibration[1, 1] = width / (2.0 * np.tan((info['fov']+cam_adjust[camname]['fov']) * np.pi / 360.0))
        camera.calibration = calibration
        intrins.append(calibration)

        if not filter_occluded:
            cameras.append({'cam': camera, 'queue': queue.Queue()})
        else:
            cameras.append({'cam': camera, 'queue': queue.Queue(), 'depth_cam': depth_camera, 'depth_q': queue.Queue()})
    exit()

    for v in cameras:
        v['cam'].listen(v['queue'].put)
        if filter_occluded:
            v['depth_cam'].listen(v['depth_q'].put)

    intrins = np.stack(intrins, 0)

    return cameras, intrins

def get_cameras(cams, calib, fov, world, width, height, car, motion_blur_strength, filter_occluded, on_spawn=None):
    _load_legacy_dependencies()
    cameras = []
    intrins = []
    for i, cam in enumerate(cams):
        cam = [float(c) for c in cam]
        fov = cam[-1]

        """ temporary simplification
            cam[0] = x
            cam[1] = y
            cam[2] = z
            cam[3] = pitch
            cam[4] = yaw
            cam[5] = fov
        """
        """
        camname = CAMORDER[i]
        info = calib[camname]
        cam[0] = info['trans'][0]
        cam[1] = info['trans'][1]
        cam[2] = info['trans'][2]
        cam[3] = 0.0
        cam[4] = info['yaw']
        """

        camera_transform = carla.Transform(carla.Location(x=cam[0], y=cam[1], z=cam[2]),
                                           carla.Rotation(yaw=cam[4], pitch=cam[3], roll=0.0))

        camera = world.spawn_actor(camera_blueprint(world, width, height, fov, motion_blur_strength), camera_transform, attach_to=car)
        if on_spawn is not None:
            on_spawn(camera, 'rgb_sensor')
        if filter_occluded:
            depth_camera = world.spawn_actor(camera_blueprint(world, width, height, fov, motion_blur_strength, depth_camera=True), camera_transform, attach_to=car)
            if on_spawn is not None:
                on_spawn(depth_camera, 'depth_sensor')

        calibration = np.identity(3)
        calibration[0, 2] = width / 2.0
        calibration[1, 2] = height / 2.0
        calibration[0, 0] = calibration[1, 1] = width / (2.0 * np.tan((fov) * np.pi / 360.0))
        camera.calibration = calibration
        intrins.append(calibration)

        if not filter_occluded:
            cameras.append({'cam': camera, 'queue': queue.Queue()})
        else:
            cameras.append({'cam': camera, 'queue': queue.Queue(), 'depth_cam': depth_camera, 'depth_q': queue.Queue()})

    for v in cameras:
        v['cam'].listen(v['queue'].put)
        if filter_occluded:
            v['depth_cam'].listen(v['depth_q'].put)

    intrins = np.stack(intrins, 0)

    return cameras, intrins


def _normal_context(world, client):
    """Track normal-path actors separately from the borrowed world's lifetime."""
    settings, weather = world.get_settings(), world.get_weather()
    return dict(world=world, client=client, settings=settings, weather=weather,
                settings_values=_scalar_attributes(settings), weather_values=_scalar_attributes(weather),
                actor_ids=[], actor_roles={}, sensor_ids=[], sensor=None, normal_sensors=[])


def _cleanup_normal_context(context, completed, primary_error, timeout):
    """Stop every RGB/depth listener, then reuse the verified no-tick cleanup."""
    stopped = set(context.get('stopped_sensor_ids', []))
    stop_errors = []
    for sensor in context.get('normal_sensors', []):
        if sensor.id in stopped:
            continue
        try:
            if getattr(sensor, 'is_listening', True):
                sensor.stop()
            stopped.add(sensor.id)
        except Exception as error:
            stop_errors.append(dict(actor_id=sensor.id, error=repr(error)))
    context['stopped_sensor_ids'] = sorted(stopped)
    context['sensor'] = None
    report = _cleanup_known_capture(context, completed, primary_error, timeout)
    report['sensor_stop_errors'] = stop_errors
    return report


def _normal_frame_record(car, npcs, cameras, measurements, snapshot):
    """Build measured calibration and complete vehicle boxes on one frame.

    Boxes retain CARLA ego x-forward/y-right. Extrinsics map ego RH
    x-forward/y-left into optical x-right/y-down/z-forward coordinates.
    """
    ego_snapshot = snapshot.find(car.id)
    if ego_snapshot is None:
        raise RuntimeError('Ego actor is missing from the captured snapshot')
    ego_to_world = np.asarray(ego_snapshot.get_transform().get_matrix(), dtype=np.float64)
    world_to_ego = np.linalg.inv(ego_to_world)
    optical_from_carla = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                                  [1., 0., 0., 0.], [0., 0., 0., 1.]])
    rh_to_carla = np.diag([1., -1., 1., 1.])
    extrinsics, intrinsics = [], []
    rgb_frame_ids, camera_to_world_poses, camera_to_ego_poses = [], [], []
    for camera, measured in zip(cameras, measurements):
        image = measured['rgb']
        if image.frame != snapshot.frame or measured.get('depth_frame', snapshot.frame) != snapshot.frame:
            raise RuntimeError('RGB/depth and vehicle snapshot frames differ')
        sensor_to_world = np.asarray(image.transform.get_matrix(), dtype=np.float64)
        sensor_to_ego = world_to_ego @ sensor_to_world
        rgb_frame_ids.append(int(image.frame))
        camera_to_world_poses.append(sensor_to_world.tolist())
        camera_to_ego_poses.append(sensor_to_ego.tolist())
        extrinsics.append(optical_from_carla @ np.linalg.inv(sensor_to_ego) @ rh_to_carla)
        fov = float(camera['cam'].attributes['fov'])
        focal = image.width / (2 * np.tan(np.radians(fov) / 2))
        intrinsics.append([[focal, 0., image.width / 2], [0., focal, image.height / 2], [0., 0., 1.]])
    boxes = []
    for npc in npcs:
        actor_snapshot = snapshot.find(npc.id)
        if actor_snapshot is None:
            raise RuntimeError(f'NPC {npc.id} is missing from the captured snapshot')
        # Preserve the inherited 0/1/2/4 corner order used by the Box rasterizer.
        local_corners = ClientSideBoundingBoxes._create_bb_points(npc).T
        box_pose = carla.Transform(npc.bounding_box.location, npc.bounding_box.rotation)
        corners = (np.asarray(actor_snapshot.get_transform().get_matrix(), dtype=np.float64)
                   @ np.asarray(box_pose.get_matrix(), dtype=np.float64) @ local_corners)
        boxes.append((world_to_ego @ corners).tolist())
    metadata = dict(frame=int(snapshot.frame), image_frame=int(snapshot.frame),
                    snapshot_frame=int(snapshot.frame), rgb_frame_ids=rgb_frame_ids,
                    ego_world_pose_carla=ego_to_world.tolist(),
                    camera_world_poses_carla=camera_to_world_poses,
                    camera_ego_poses_carla=camera_to_ego_poses,
                    pose_convention='4x4 camera-to-world/camera-to-ego transforms; CARLA x-forward, y-right, z-up',
                    extrinsics_convention='4x4 CVT ego-right-handed to optical x-right, y-down, z-forward',
                    image_width=measurements[0]['rgb'].width,
                    image_height=measurements[0]['rgb'].height)
    return boxes, np.asarray(intrinsics), np.asarray(extrinsics), metadata

def _spawn_transform_record(transform):
    """Serialize CARLA world position (meters) and rotation (degrees)."""
    return dict(location={key: float(getattr(transform.location, key)) for key in ('x', 'y', 'z')},
                rotation={key: float(getattr(transform.rotation, key)) for key in ('pitch', 'yaw', 'roll')})


def _spawn_normal_ego(world, blueprint, ego_start, positions, max_attempts,
                      clearance, register, records, initial_waypoint_index=None):
    """Spawn with bounded historical selection and retain rejected transforms."""
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError('Ego spawn clearance must be finite and nonnegative')
    last_error = None
    for attempt in range(max_attempts):
        if attempt == 0:
            index, proposed = initial_waypoint_index, ego_start
        elif initial_waypoint_index is None:
            index, proposed = None, np.random.choice(positions)
        else:
            proposed = np.random.choice(positions)
            # Preserve the original fallback draw, even for duplicate-valued poses.
            index = next(i for i, candidate in enumerate(positions) if candidate is proposed)
        waypoint = world.get_map().get_waypoint(proposed.location)
        projected = waypoint.transform
        # Copy the road transform: never accumulate height on a sampled waypoint.
        location = carla.Transform(carla.Location(projected.location.x, projected.location.y,
                                                  projected.location.z + clearance),
                                   carla.Rotation(pitch=projected.rotation.pitch,
                                                  yaw=projected.rotation.yaw, roll=projected.rotation.roll))
        record = dict(attempt=attempt + 1, selected_waypoint_index=index,
            blueprint=blueprint.id, clearance_m=clearance,
            selected_transform=_spawn_transform_record(proposed),
            projected_transform=_spawn_transform_record(projected),
            requested_transform=_spawn_transform_record(location),
            waypoint={key: getattr(waypoint, key, None) for key in
                      ('road_id', 'lane_id', 'section_id', 's', 'is_junction', 'lane_width')},
            blueprint_attributes={attribute.id: str(attribute) for attribute in blueprint})
        records.append(record)
        try:
            actor = world.spawn_actor(blueprint, location)
        except RuntimeError as error:
            collision = 'Spawn failed because of collision at spawn position' in str(error)
            record.update(success=False, error=str(error),
                          failure_classification='spawn_collision' if collision else 'other_spawn_error')
            if not collision:
                raise
            last_error = error
        else:
            actor = register(actor, 'ego')
            # Before a world tick CARLA's actor getter can return stale zeros.
            # Capture metadata supplies the authoritative snapshot pose later.
            record.update(success=True, actor_id=actor.id,
                          actual_pose_status='awaiting synchronized world snapshot')
            return actor, location
    raise RuntimeError(f'Ego spawn failed after bounded attempts: {last_error}')


def _spawn_lane_teacher(world, ego_spawn, register):
    """Add a passive B+C-style overhead teacher to the ordinary capture owner.

    The fixed world pose matches the pretraining teacher. It does not tick,
    control traffic, or depend on candidate camera geometry.
    """
    pose = carla.Transform(carla.Location(x=ego_spawn.location.x, y=ego_spawn.location.y,
        z=ego_spawn.location.z + 60.), carla.Rotation(pitch=-90., yaw=ego_spawn.rotation.yaw))
    sensors = []
    for kind in ('rgb', 'semantic_segmentation', 'depth'):
        blueprint = world.get_blueprint_library().find('sensor.camera.' + kind)
        for name, value in dict(image_size_x=2048, image_size_y=2048, fov=90., sensor_tick=0.).items():
            blueprint.set_attribute(name, str(value))
        actor = register(world.spawn_actor(blueprint, pose), 'lane_' + kind + '_sensor')
        frames = queue.Queue()
        actor.listen(frames.put)
        sensors.append((actor, frames))
    return sensors


def _lane_teacher_record(images, frame):
    """Decode same-frame native semantic/depth evidence for the shared labeler."""
    from av_rig_design.data_collection.diser_capture import _depth, _semantic
    first = images[0]
    if len(images) != 3 or any(image.frame != frame or not np.allclose(
            image.transform.get_matrix(), first.transform.get_matrix(), atol=1e-6, rtol=0)
            for image in images):
        raise ValueError('Lane teacher modality frames or transforms differ')
    rgb = np.frombuffer(first.raw_data, np.uint8).reshape(first.height, first.width, 4)
    ground_names = dict(Sidewalk='Sidewalks', Terrain='Terrain')
    focal = first.width / 2.
    return dict(rgb=rgb[:, :, :3][:, :, ::-1].copy(), semantic=_semantic(images[1]),
        depth_m=_depth(images[2]), intrinsics=np.array([[focal, 0., first.width / 2],
            [0., focal, first.height / 2], [0., 0., 1.]]),
        sensor_to_world=np.asarray(first.transform.get_matrix()), frame=frame, rgb_frame=frame,
        semantic_frame=frame, depth_frame=frame, depth_convention='optical_z',
        roadline_tag=int(carla.CityObjectLabel.RoadLines), road_tag=int(carla.CityObjectLabel.Roads),
        nonpaint_ground_tags={name: int(getattr(carla.CityObjectLabel, enum))
            for name, enum in ground_names.items() if hasattr(carla.CityObjectLabel, enum)},
        nonpaint_ground_enum_names=ground_names,
        missing_nonpaint_ground_enums=[enum for enum in ground_names.values()
            if not hasattr(carla.CityObjectLabel, enum)])


def scrape_single(world, car_bp, ego_start, clock, display, nnpcs,
                  pos_agents, pos_inits, weather_name, pref, width, height,
                  calib, current_ix, start_ix, headless, car_color_range,
                  og_color, nnpc_position_std, nnpc_yaw_std, motion_blur_strength,
                  cam_adjust, filter_occluded, skipframes, cameras, fov, tm_port, num_npcs,
                  client=None, owner_context=None, capture_record=None,
                  timeout=30.0, warmup_frames=0, max_spawn_attempts=20, spawn_clearance=0.05,
                  strict_npc_setup=False, ego_spawn_clearance=None, lane_teacher=False):
    """Run the ordinary traffic capture with bounded setup and owned cleanup."""
    _load_legacy_dependencies()
    if client is None:
        raise ValueError('Normal capture requires its owning CARLA client')
    if not np.isfinite(spawn_clearance) or spawn_clearance < 0:
        raise ValueError('spawn_clearance must be finite nonnegative meters')
    context = _normal_context(world, client)
    images, boxes_1, boxes_2 = [], [], []
    completed = False

    def register(actor, role):
        context['actor_ids'].append(actor.id)
        context['actor_roles'][str(actor.id)] = role
        if role.endswith('_sensor'):
            context['sensor_ids'].append(actor.id)
            context['normal_sensors'].append(actor)
        if owner_context is not None:
            owner_context['actor_ids'].append(actor.id)
            owner_context['actor_roles'][str(actor.id)] = role
            if role.endswith('_sensor'):
                owner_context['sensor_ids'].append(actor.id)
                owner_context['normal_sensors'].append(actor)
        return actor

    try:
        # Prepare the ordinary randomized traffic scene.
        world.set_weather(weather_name)
        if car_bp.has_attribute('color'):
            car_bp.set_attribute('color', ','.join(map(str, np.random.randint(0, 256, size=3))))
        car_bp.set_attribute('role_name', 'ec518_normal_ego')
        # Keep ego clearance separate from NPC acquisition settings in V3.
        attempts = []
        if capture_record is not None:
            capture_record['ego_spawn_attempts'] = attempts
        clearance = spawn_clearance if ego_spawn_clearance is None else ego_spawn_clearance
        car, location = _spawn_normal_ego(world, car_bp, ego_start, pos_inits,
            max_spawn_attempts, clearance, register, attempts,
            initial_waypoint_index=(capture_record or {}).get('scene_selection', {}).get('waypoint_index'))
        car.set_autopilot(enabled=True, tm_port=tm_port)
        npcs = add_npcs(world, num_npcs, pos_agents, location, pos_inits, car_color_range,
                        og_color, nnpc_position_std, nnpc_yaw_std, tm_port,
                        on_spawn=register, spawn_clearance=spawn_clearance,
                        **({'strict_setup': True} if strict_npc_setup else {}))

        if cameras is not None:
            cameras, intrins = get_cameras(cameras, calib, fov, world, width, height, car,
                                           motion_blur_strength, filter_occluded, on_spawn=register)
        else:
            cameras, intrins = get_default_cameras(calib, world, width, height, car,
                        motion_blur_strength, cam_adjust, filter_occluded, on_spawn=register)
        teacher_sensors = _spawn_lane_teacher(world, location, register) if lane_teacher else []
        for step in range(warmup_frames + pref):
            if not headless:
                for event in pygame.event.get():
                    if event.type == pygame.KEYUP and K_0 <= event.key <= K_9:
                        current_ix = (event.key - K_0) % len(cameras)
            frame = world.tick(timeout)
            img_data, depth_data, measurements = render(cameras, display, current_ix, headless,
                    filter_occluded, frame=frame, timeout=timeout, return_measurements=True)
            teacher_images = [receive_frame(frames, frame, timeout) for _, frames in teacher_sensors]
            snapshot = world.get_snapshot()
            if snapshot.frame != frame:
                raise RuntimeError('Another component advanced the normal capture world')
            sample_step = step - warmup_frames
            if sample_step < start_ix or sample_step % skipframes:
                continue
            bboxes, intrins, extrinsics, metadata = _normal_frame_record(
                car, npcs, cameras, measurements, snapshot)
            if capture_record is not None and capture_record.get('ego_spawn_attempts'):
                capture_record['ego_spawn_attempts'][-1].update(
                    actual_pose_status='synchronized snapshot', actual_frame=int(snapshot.frame),
                    actual_transform=_spawn_transform_record(snapshot.find(car.id).get_transform()))
            # Save captured-frame actors and nuisance state for fresh-scene provenance.
            # Snapshot poses and boxes describe the same tick as every RGB image.
            waypoint = world.get_map().get_waypoint(
                snapshot.find(car.id).get_transform().location)
            metadata.update(world_episode_id=world.id,
                map_name=world.get_map().name.rstrip('/').split('/')[-1],
                junction_id=int(waypoint.get_junction().id) if waypoint.is_junction else -1,
                requested_npcs=int(num_npcs), actual_npcs=len(npcs),
                ego_blueprint=car.type_id, weather=_scalar_attributes(world.get_weather()),
                world_settings=_scalar_attributes(world.get_settings()),
                npc_actors=[dict(actor_id=actor.id, blueprint=actor.type_id,
                    world_pose_carla=np.asarray(snapshot.find(actor.id).get_transform().get_matrix()).tolist(),
                    velocity_carla=_scalar_attributes(snapshot.find(actor.id).get_velocity()))
                    for actor in npcs], vehicle_boxes_ego_carla=bboxes)
            visible = bboxes
            if filter_occluded and npcs:
                keep = np.zeros(len(npcs), dtype=bool)
                for camera, depth in zip(cameras, depth_data):
                    _, _, camera_keep = auto_annotate(npcs, camera['cam'], depth)
                    keep |= np.asarray(camera_keep, dtype=bool)
                visible = [box for index, box in enumerate(bboxes) if keep[index]]
            if world.get_snapshot().frame != frame:
                raise RuntimeError('World advanced while normal labels were constructed')
            images.append(np.asarray([np.moveaxis(img, -1, 0).astype(np.float32) / 255. for img in img_data]))
            boxes_1.append(bboxes)
            boxes_2.append(visible)
            if capture_record is not None and len(images) == 1:
                capture_record.update(intrinsics=intrins, extrinsics=extrinsics,
                                      metadata=metadata)
                if lane_teacher:
                    capture_record['lane_teacher'] = _lane_teacher_record(teacher_images, frame)
        if not images:
            raise RuntimeError('Normal capture produced no admitted frames')
        completed = True
        return current_ix, np.stack(images), intrins, boxes_1, boxes_2
    finally:
        primary_error = sys.exc_info()[1]
        report = _cleanup_normal_context(context, completed, primary_error, timeout)
        if owner_context is not None:
            confirmed = set(owner_context.get('confirmed_destroyed_actor_ids', []))
            confirmed.update(context.get('confirmed_destroyed_actor_ids', []))
            owner_context['confirmed_destroyed_actor_ids'] = sorted(confirmed)
            stopped = set(owner_context.get('stopped_sensor_ids', []))
            stopped.update(context.get('stopped_sensor_ids', []))
            owner_context['stopped_sensor_ids'] = sorted(stopped)
        if capture_record is not None:
            capture_record['cleanup'] = report
        if report['cleanup_errors']:
            if primary_error is None:
                raise RuntimeError('Normal capture cleanup failed: ' + '; '.join(report['cleanup_errors']))
            print('Normal capture cleanup failed; preserving original error: ' +
                  '; '.join(report['cleanup_errors']), file=sys.stderr)


class CarlaClient:
    def __init__(self, host='127.0.0.1', port=2000, tm_port=8000, width=400, height=224, timeout=30.0,
            ntrials=1, pref=100, calibf='./nusccalib.json', outf=None, start_ix=0,
            ncarcalib='./nuscncars.json', rnd_seed=0, headless=True, skipframes=10, bs=1, num_npcs=15,
           map_name='Town03',  # set the map (01-05)

           fix_nnpcs=None,  # set to an integer to fix the number of npcs per scene (0 or greater int)
           uniform_nnpcs=False,  # set true to uniformly sample from the number of npcs

           p_assets=1.0,  # fraction of assets to use (float between 0 and 1)

           car_color_range=0.5,  # each color will be Unif(0.5-car_color_range, 0.5+car_color_range) (float between 0 and 0.5)
           og_color=False,  # set true to leave the color to the default

           weather_max=None,  # weather parameters will be Unif(0, weather_max*100) if set (float between 0 and 1)

           nnpc_position_std=0.0,  # (meters) npc initial position uniform noise half-width (float non-negative)

           nnpc_yaw_std=0.0,  # (degrees) npc initial heading uniform noise half-width (float non-negative)

           motion_blur_strength=None,  # determines amount of motion blur (float between 0 and 1)

           cam_yaw_adjust=0.0,  # (degrees) uniform half-width
           cam_fov_adjust=0.0,  # (degrees) uniform half-width

           filter_occluded=True,

           fov=64.5614792846793,
           reuse_world=False,
           warmup_frames=0,
           max_spawn_attempts=20,
           max_rollout_attempts=1,
           spawn_clearance=0.05,
           strict_npc_setup=False,
           traffic_cache_dir=None,
           ego_spawn_clearance=None,
           lane_teacher=False,
           ):

        self.last_cleanup = dict(completed=False, task_actor_count=0, task_actor_ids=[],
                                 owned_actor_ids=[], actor_roles={}, sensor_actor_ids=[],
                                 remaining_actor_ids=[], destroy_responses=[], cleanup_errors=[],
                                 restore_checks={}, verification_mode='no capture attempted')
        _load_legacy_dependencies()
        # Retain borrowed world state and register only this client's actors.
        self.last_capture = None
        self._normal_closed = False
        self._world_context = dict(actor_ids=[], actor_roles={}, sensor_ids=[], sensor=None,
                                   normal_sensors=[])
        self.timeout = float(timeout)
        self.warmup_frames = int(warmup_frames)
        self.max_spawn_attempts = int(max_spawn_attempts)
        self.max_rollout_attempts = int(max_rollout_attempts)
        self.spawn_clearance = float(spawn_clearance)
        self.strict_npc_setup = bool(strict_npc_setup)
        self.ego_spawn_clearance = ego_spawn_clearance
        self.lane_teacher = bool(lane_teacher)
        if ego_spawn_clearance is not None and (not np.isfinite(ego_spawn_clearance) or ego_spawn_clearance < 0):
            raise ValueError('Ego spawn clearance must be finite and nonnegative')
        if (not np.isfinite(self.timeout) or self.timeout <= 0 or self.warmup_frames < 0
                or self.max_spawn_attempts < 1 or self.max_rollout_attempts < 1
                or not np.isfinite(self.spawn_clearance) or self.spawn_clearance < 0):
            raise ValueError('Normal capture requires positive finite bounds and nonnegative warmup/clearance')
        if (self.warmup_frames != warmup_frames or self.max_spawn_attempts != max_spawn_attempts
                or self.max_rollout_attempts != max_rollout_attempts):
            raise ValueError('Normal capture bounds must be integers')
        if bs == 1:
            skipframes=1
            pref=1
        else:
            pref = skipframes * bs

        self.num_npcs = num_npcs
        self.fix_nnpcs= fix_nnpcs
        self.uniform_nnpcs = uniform_nnpcs
        self.weather_max = weather_max
        self.cam_yaw_adjust = cam_yaw_adjust
        self.cam_fov_adjust = cam_fov_adjust
        self.filter_occluded = filter_occluded
        self.pref = pref
        self.width = width
        self.height = height
        self.start_ix = start_ix
        self.car_color_range = car_color_range
        self.og_color = og_color
        self.nnpc_position_std = nnpc_position_std
        self.nnpc_yaw_std = nnpc_yaw_std
        self.motion_blur_strength = motion_blur_strength
        self.skipframes = skipframes
        self.fov = fov
        self.tm_port = tm_port

        #np.random.seed(rnd_seed)
        try:
            self.pos_inits, self.pos_agents, self.world, self.calib, self.car_bp, self.pos_weathers, self.scene_names, self.ncarinfo, self.client = \
                    init_env(host, port, tm_port, width, height, timeout, calibf, ncarcalib,
                             rnd_seed, map_name, p_assets, reuse_world=reuse_world,
                             lifecycle=self._world_context,
                             **({'traffic_cache_dir': traffic_cache_dir} if traffic_cache_dir is not None else {}))
        except BaseException:
            self.close()
            raise
        self._world_context['settings_values'] = _scalar_attributes(self._world_context['settings'])
        self._world_context['weather_values'] = _scalar_attributes(self._world_context['weather'])
        self.display, self.clock = None, None

        weather_prob = [weather_ps[i] for i in range(len(self.pos_weathers))]
        self.weather_prob = np.array(weather_prob) / sum(weather_prob)
        self.current_ix = 0  # current viewable camera
        self.trial_ixes = list(range(ntrials))

    def close(self):
        """Release only owned actors/TM and restore the borrowed world state."""
        if self._normal_closed:
            return self.last_cleanup
        context = self._world_context
        if 'world' not in context:
            self._normal_closed = True
            return self.last_cleanup
        primary_error = sys.exc_info()[1]
        tm_error = None
        if context.get('tm_owned'):
            try:
                context['traffic_manager'].set_synchronous_mode(False)
            except Exception as error:
                tm_error = repr(error)
        context.setdefault('settings_values', _scalar_attributes(context['settings']))
        context.setdefault('weather_values', _scalar_attributes(context['weather']))
        report = _cleanup_normal_context(context, primary_error is None, primary_error, self.timeout)
        report['tm_owned'] = context.get('tm_owned', False)
        report['tm_restored_asynchronous'] = context.get('tm_owned', False) and tm_error is None
        if tm_error is not None:
            report['cleanup_errors'].append('Owned Traffic Manager restore failed: ' + tm_error)
        self.last_cleanup = report
        self._normal_closed = not report['cleanup_errors']
        if report['cleanup_errors']:
            message = 'Normal world cleanup failed: ' + '; '.join(report['cleanup_errors'])
            if primary_error is None:
                raise RuntimeError(message)
            print(message + '; preserving original error', file=sys.stderr)
        return self.last_cleanup

    def rollout(self, cameras=None):
        if self._normal_closed:
            raise RuntimeError('The normal CARLA client is closed')
        self.last_capture = None
        last_error = None
        for attempt in range(self.max_rollout_attempts):
            sessions, capture_records = [], []
            try:
                for trial in self.trial_ixes:
                    init_ix = np.random.randint(len(self.pos_inits))
                    if self.fix_nnpcs is not None:
                        nnpc = self.fix_nnpcs
                    elif self.uniform_nnpcs:
                        nnpc = np.random.choice(self.ncarinfo[:, 0])
                    else:
                        nnpc = np.random.choice(self.ncarinfo[:, 0], p=self.ncarinfo[:, 1] / self.ncarinfo[:, 1].sum())
                    if self.weather_max is not None:
                        chosen_weather = carla.WeatherParameters(
                            cloudiness=np.random.uniform(0, 100 * self.weather_max),
                            precipitation=np.random.uniform(0, 100 * self.weather_max),
                            precipitation_deposits=np.random.uniform(0, 100 * self.weather_max),
                            wind_intensity=np.random.uniform(0, 100 * self.weather_max),
                            wetness=np.random.uniform(0, 100 * self.weather_max),
                            fog_density=np.random.uniform(0, 100 * self.weather_max),
                            sun_altitude_angle=(np.random.uniform(-90, 0) if np.random.uniform() < .1
                                                else np.random.uniform(0, 90 * (1 - self.weather_max))))
                    else:
                        weather_ix = int(np.random.choice(len(self.pos_weathers), p=self.weather_prob))
                        chosen_weather = name2weather[self.pos_weathers[weather_ix]]
                    calib_ix = np.random.randint(len(self.calib))
                    cam_adjust = {name: {'yaw': np.random.uniform(-self.cam_yaw_adjust, self.cam_yaw_adjust),
                                         'fov': np.random.uniform(-self.cam_fov_adjust, self.cam_fov_adjust)}
                                  for name in CAMORDER}
                    record = dict(scene_selection=dict(waypoint_index=int(init_ix),
                        waypoint_count=len(self.pos_inits), blueprint=self.car_bp.id))
                    self.last_capture = record
                    result = scrape_single(self.world, self.car_bp, self.pos_inits[init_ix],
                        self.clock, self.display, nnpc, self.pos_agents, self.pos_inits,
                        chosen_weather, self.pref, self.width, self.height, self.calib[calib_ix],
                        self.current_ix, self.start_ix, True, self.car_color_range, self.og_color,
                        self.nnpc_position_std, self.nnpc_yaw_std, self.motion_blur_strength,
                        cam_adjust, self.filter_occluded, self.skipframes, cameras, self.fov,
                        self.tm_port, self.num_npcs, client=self.client,
                        owner_context=self._world_context, capture_record=record,
                        timeout=self.timeout, warmup_frames=self.warmup_frames,
                        max_spawn_attempts=self.max_spawn_attempts, spawn_clearance=self.spawn_clearance,
                        **({'strict_npc_setup': True} if self.strict_npc_setup else {}),
                        **({'ego_spawn_clearance': self.ego_spawn_clearance}
                           if self.ego_spawn_clearance is not None else {}),
                        **({'lane_teacher': True} if self.lane_teacher else {}))
                    self.current_ix, images, intrins, bboxes_1, bboxes_2 = result
                    sessions.append([images, intrins, bboxes_1, bboxes_2])
                    capture_records.append(record)
                # The environment consumes session[0]; its calibration must match.
                self.last_capture = capture_records[0]
                return sessions
            except Exception as error:
                last_error = error
        raise RuntimeError(f'Normal rollout failed after {self.max_rollout_attempts} bounded attempts') from last_error


def main():
    """Run the original hardcoded rollout diagnostic when explicitly invoked."""
    c = CarlaClient()
    c.rollout()
    sessions = c.rollout(cameras=[[1.0,1.0,0.0,0.0],
                                  [1.0,1.0,0.0,0.0]])
    print(len(sessions))
    print(len(sessions[0][0]))
    print(sessions[0][0][0].shape)

    sessions = c.rollout(cameras=[[1.0,1.0,0.0,0.0],
                                  [1.0,1.0,0.0,0.0]])
    print(len(sessions))
    print(len(sessions[0][0]))
    print(sessions[0][0][0].shape)


if __name__ == "__main__":
    main()

def scrape(host='127.0.0.1', port=2000, width=400, height=225, timeout=30.0, ntrials=250, pref=150,
           calibf='./nusccalib.json', outf=None, start_ix=50, ncarcalib='./nuscncars.json',
           rnd_seed=42, headless=False, skipframes=10,

           map_name='Town03',  # set the map (01-05)

           fix_nnpcs=2,  # set to an integer to fix the number of npcs per scene (0 or greater int)
           uniform_nnpcs=False,  # set true to uniformly sample from the number of npcs

           p_assets=1.0,  # fraction of assets to use (float between 0 and 1)

           car_color_range=0.5,  # each color will be Unif(0.5-car_color_range, 0.5+car_color_range) (float between 0 and 0.5)
           og_color=False,  # set true to leave the color to the default

           weather_max=None,  # weather parameters will be Unif(0, weather_max*100) if set (float between 0 and 1)

           nnpc_position_std=0.0,  # (meters) npc initial position uniform noise half-width (float non-negative)

           nnpc_yaw_std=0.0,  # (degrees) npc initial heading uniform noise half-width (float non-negative)

           motion_blur_strength=None,  # determines amount of motion blur (float between 0 and 1)

           cam_yaw_adjust=0.0,  # (degrees) uniform half-width
           cam_fov_adjust=0.0,  # (degrees) uniform half-width

           filter_occluded=False,
           ):
    _load_legacy_dependencies()
    np.random.seed(rnd_seed)
    pos_inits, pos_agents, world, calib, car_bp, pos_weathers, scene_names, ncarinfo, client = init_env(host, port, width, height, timeout, calibf,
                                                                                                        ncarcalib, rnd_seed, map_name, p_assets)

    if headless:
        display, clock = None, None
    else:
        pygame.init()
        display = pygame.display.set_mode((width, height), pygame.HWSURFACE | pygame.DOUBLEBUF)
        clock = pygame.time.Clock()

    weather_prob = [weather_ps[i] for i in range(len(pos_weathers))]
    weather_prob = np.array(weather_prob) / sum(weather_prob)
    current_ix = 0  # current viewable camera

    trial_ixes = list(range(ntrials))
    # check folders that have already been made
    if outf is not None:
        trial_fs = glob(os.path.join(outf, '*'))
        trial_ixes = [ix for ix in trial_ixes if os.path.join(outf, str(ix)) not in trial_fs]
        print('SOME FILES MIGHT ALREADY EXIST!!!!!!!!!! ntrials:', ntrials, 'num left:', len(trial_ixes))

    for trial in trial_ixes:
        t0 = time()
        init_ix = np.random.randint(len(pos_inits))

        # nnpcs
        if fix_nnpcs is not None:
            nnpc = fix_nnpcs
        else:
            if uniform_nnpcs:
                print('nnpcs uniform')
                nnpc = np.random.choice(ncarinfo[:, 0])
            else:
                print('nnpcs nuscenes distribution')
                nnpc = np.random.choice(ncarinfo[:, 0], p=ncarinfo[:, 1] / ncarinfo[:, 1].sum())

        if weather_max is not None:
            print('weather random', weather_max)
            chosen_weather = carla.WeatherParameters(cloudiness=np.random.uniform(0.0, 100.0*weather_max),
                                                     precipitation=np.random.uniform(0.0, 100.0*weather_max),
                                                     precipitation_deposits=np.random.uniform(0.0, 100.0*weather_max),
                                                     wind_intensity=np.random.uniform(0.0, 100.0*weather_max),
                                                     wetness=np.random.uniform(0.0, 100.0*weather_max),
                                                     fog_density=np.random.uniform(0.0, 100.0*weather_max),
                                                     sun_altitude_angle=np.random.uniform(-90.0, 0.0) if np.random.uniform(0.0, 1.0) < 0.1 else np.random.uniform(0.0, 90.0*(1.0 - weather_max))
                                                     )
        else:
            print('weather categorical')
            weather_ix = int(np.random.choice(list(range(len(pos_weathers))), p=weather_prob))
            chosen_weather = name2weather[pos_weathers[weather_ix]]

        calib_ix = np.random.randint(len(calib))
        cam_adjust = {cam: {'yaw': np.random.uniform(-cam_yaw_adjust, cam_yaw_adjust),
                            'fov': np.random.uniform(-cam_fov_adjust, cam_fov_adjust)} for cam in CAMORDER}
        print('cam_adjust:', cam_adjust)

        current_ix, data = scrape_single(world, car_bp, pos_inits[init_ix], clock, display, nnpc,
                                        pos_agents, pos_inits, chosen_weather, pref, width, height,
                                        calib[calib_ix], current_ix, start_ix, headless, car_color_range,
                                        og_color, nnpc_position_std, nnpc_yaw_std, motion_blur_strength,
                                        cam_adjust, filter_occluded)

        if outf is not None:
            save_data(data, outf, trial, scene_names[calib_ix], skipframes, cam_adjust)
        t1 = time()
        print('finished episode number', trial, 'in time', t1 - t0)
    if not headless:
        pygame.quit()
