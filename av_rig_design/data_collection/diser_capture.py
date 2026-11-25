"""Bounded reconstruction of DISeR's six-view disk scraper.

The released scene sampler is retained. Explicit ownership, measured camera
pairing and bounded frame reads repair execution defects. Auxiliary sensors
observe the same ticks and never control actors, lights or scene admission.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import queue
import socket
import sys

import numpy as np

from av_rig_design.data_collection.collector import process_identity
from av_rig_design.data_collection.diser_rigs import CATALOG_RIG, PAPER_RIG, paper_rig_metadata, paper_uniform_rig
from av_rig_design.data_collection.six_view_format import CAMERA_NAMES

MAX_EGO_SPAWN_ATTEMPTS = 256


def named_rig(calibration, adjustments):
    """Pair each physical camera with its own calibration in the loader order."""
    if set(calibration) != set(CAMERA_NAMES) or set(adjustments) != set(CAMERA_NAMES):
        raise ValueError('Six named camera calibrations and adjustments are required')
    return np.asarray([
        [*calibration[name]['trans'], 0.,
         calibration[name]['yaw'] + adjustments[name]['yaw'],
         calibration[name]['fov'] + adjustments[name]['fov']]
        for name in CAMERA_NAMES], dtype=np.float64)


def retained_steps(pref=150, start_ix=50, skipframes=10, saved_row_stride=1):
    """Select inner capture ticks, then apply the disk writer's row stride."""
    values = (pref, start_ix, skipframes, saved_row_stride)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values):
        raise ValueError('Trial cadence must contain integers')
    if not 0 <= start_ix < pref or skipframes < 1 or saved_row_stride < 1:
        raise ValueError('Trial requires 0 <= start_ix < pref and positive strides')
    candidates = tuple(step for step in range(pref) if step >= start_ix and step % skipframes == 0)
    return candidates[::saved_row_stride]


def _depth(image):
    raw = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
    return ((raw[:, :, 2].astype(np.float32) + 256 * raw[:, :, 1].astype(np.float32)
             + 65536 * raw[:, :, 0].astype(np.float32)) * (1000 / 16777215)).astype(np.float32)


def _semantic(image):
    return np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)[:, :, 2].copy()


def _path_from_snapshot(road_map, transform, distance_m=60., *, with_end_reason=False):
    """Read a unique forward lane path; ambiguous/junction starts stay unknown."""
    waypoint = road_map.get_waypoint(transform.location)
    path, distance = [], 0.
    reason, complete = 'no_waypoint', False
    while waypoint is not None:
        pose = waypoint.transform.location
        point = dict(road_id=waypoint.road_id, section_id=waypoint.section_id,
                     lane_id=waypoint.lane_id, x=pose.x, y=pose.y, z=pose.z, distance_m=distance)
        if with_end_reason:
            point['s_m'] = float(waypoint.s)
        path.append(point)
        if waypoint.is_junction:
            complete = len(path) > 1
            reason = 'junction_reached' if complete else 'junction_start'
            break
        if distance >= distance_m:
            reason, complete = 'range_limit', True
            break
        following = waypoint.next(.5)
        if not following:
            reason, complete = 'road_end', True
            break
        if len(following) != 1:
            reason = 'fork'
            break
        waypoint = following[0]
        distance += .5
    if with_end_reason:
        return path, complete, reason
    return path, complete


class DiserCapture:
    """Own one empty CARLA world and yield the requested records from each trial.

    Use ``with capture.capture_trial(seed) as frames: rows = list(frames)``.
    Cleanup finalizes each row's receipt on leaving that context. External
    per-trial NumPy seeds allow recovery. CARLA owns the Traffic Manager RNG
    and the natural traffic-light clock.
    """

    def __init__(self, host='127.0.0.1', port=2000, tm_port=8000, map_name='Town03',
                 width=400, height=224, timeout=30., pref=150, start_ix=50,
                 skipframes=10, fix_nnpcs=2, calibration_path=None,
                 ncarcalib_path=None, reuse_world=True, spawn_clearance=.05,
                 traffic_cache_dir=None, camera_rig=CATALOG_RIG, owned_episode=None,
                 saved_row_stride=1):
        if camera_rig not in (CATALOG_RIG, PAPER_RIG):
            raise ValueError(f'Unknown six-camera rig policy: {camera_rig}')
        import carla
        from av_rig_design.simulation import carla as sim

        self.sim, self.carla = sim, carla
        self.camera_rig = camera_rig
        self.steps = retained_steps(pref, start_ix, skipframes, saved_row_stride)
        self.saved_row_stride = int(saved_row_stride)
        if not self.steps:
            raise ValueError('Trial cadence must retain at least one observation')
        if (width < 1 or height < 1 or timeout <= 0 or not np.isfinite(timeout)
                or int(fix_nnpcs) != fix_nnpcs or fix_nnpcs < 0
                or not np.isfinite(spawn_clearance) or spawn_clearance < 0):
            raise ValueError('Invalid capture dimensions, timeout, NPC count or clearance')
        self.width, self.height = int(width), int(height)
        self.timeout, self.pref = float(timeout), int(pref)
        self.fix_nnpcs, self.spawn_clearance = int(fix_nnpcs), float(spawn_clearance)
        self.tm_port, self.closed, self._active = int(tm_port), False, False
        self.last_cleanup = None
        self._owned_native = None
        if owned_episode is not None:
            identity = json.loads((Path(owned_episode) / 'native-start.json').read_text())
            if not isinstance(identity, dict) or not all(type(identity.get(k)) is int and identity[k] > 0
                                                         for k in ('pid', 'start_ticks')):
                raise ValueError('Missing owned CARLA process identity')
            self._owned_native = {k: identity[k] for k in ('pid', 'start_ticks')}
        self.client = carla.Client(host, port)
        self.client.set_timeout(self.timeout)
        if not reuse_world:
            raise ValueError('The launch owner must load the map before borrowing its world')
        self.world = self.client.get_world()
        if self.world.get_map().name.rstrip('/').split('/')[-1] != map_name:
            raise ValueError(f'Expected map {map_name}; capture never loads another world')
        if self.world.get_settings().synchronous_mode or any(
                actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.'))
                for actor in self.world.get_actors()):
            raise ValueError('Capture requires an exclusive empty asynchronous world')
        self.context = sim._normal_context(self.world, self.client)
        self.context['tm_owned'] = False
        try:
            # Reuse the installed map and prepare its cache before starting our TM.
            try:
                with socket.create_connection((host, self.tm_port), timeout=.2):
                    pass
            except OSError:
                pass
            else:
                raise RuntimeError(f'Traffic Manager port {self.tm_port} is already occupied')
            if traffic_cache_dir is not None:
                cache = Path(traffic_cache_dir).resolve()
                cache.mkdir(parents=True, exist_ok=True)
                self.client.set_files_base_folder(str(cache))
                for filename in self.client.get_required_files('TM', False):
                    target = cache / self.client.get_server_version() / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        self.world.get_map().cook_in_memory_map(str(target))
            self.tm = self.client.get_trafficmanager(self.tm_port)
            self.context.update(traffic_manager=self.tm, tm_owned=True)
            self.tm.global_percentage_speed_difference(0.)
            self.tm.set_synchronous_mode(True)
            settings = self.world.get_settings()
            settings.synchronous_mode, settings.fixed_delta_seconds = True, .05
            settings.no_rendering_mode = False
            self.world.apply_settings(settings)
            self.road_map = self.world.get_map()
            self.episode_metadata = dict(map_name=map_name, world_episode_id=int(self.world.id),
                carla_version=self.client.get_server_version(),
                opendrive_sha256=hashlib.sha256(self.road_map.to_opendrive().encode()).hexdigest())
            self.positions = [waypoint.transform for waypoint in self.road_map.generate_waypoints(1.)]
            self.blueprints = list(self.world.get_blueprint_library().filter('vehicle.*'))
            if not self.positions or len(self.blueprints) < 2:
                raise RuntimeError('Released road positions or ego blueprint are unavailable')
            self.ego_blueprint = self.blueprints[1]
            assets = Path(__file__).resolve().parents[1]
            self.calibration_path = Path(calibration_path or assets / 'nusccalib.json')
            self.calibrations = json.loads(self.calibration_path.read_text())
            self.scene_names = list(self.calibrations)
            if not self.scene_names:
                raise ValueError('Calibration table is empty')
            # The released fixed-count scraper does not draw from this distribution.
            self.ncarcalib_path = Path(ncarcalib_path or assets / 'nuscncars.json')
            json.loads(self.ncarcalib_path.read_text())
        except BaseException:
            self.close()
            raise

    def _owned_server_exited(self):
        identity = getattr(self, '_owned_native', None)
        if identity is None:
            return False
        try:
            current = process_identity(identity['pid'])
        except OSError:
            return False  # An unreadable process table does not establish death.
        return (current is None or current['start_ticks'] != identity['start_ticks']
                or current['state'] in ('Z', 'X', 'x'))

    def _cleanup_report(self, context, completed, primary_error):
        # After its native process exits there is no CARLA world to restore. Avoid
        # further sensor, actor and settings RPCs, and fail the unpublished trial.
        if self._owned_server_exited():
            return dict(completed=False, pending=False, native_exited=True, owned_native=self._owned_native,
                        owned_actor_ids=list(context['actor_ids']), remaining_actor_ids=None,
                        primary_error=repr(primary_error) if primary_error else None,
                        cleanup_errors=['Owned CARLA process exited before world cleanup'])
        return self.sim._cleanup_normal_context(context, completed, primary_error, self.timeout)

    def _register(self, context, actor, role):
        for owner in (context, self.context):
            owner['actor_ids'].append(actor.id)
            owner['actor_roles'][str(actor.id)] = role
            if role.endswith('_sensor'):
                owner['sensor_ids'].append(actor.id)
                owner['normal_sensors'].append(actor)
        return actor

    def _sensor(self, context, kind, pose, width, height, fov, parent=None):
        blueprint = self.world.get_blueprint_library().find('sensor.camera.' + kind)
        for key, value in dict(image_size_x=width, image_size_y=height, fov=fov, sensor_tick=0.).items():
            blueprint.set_attribute(key, str(value))
        kwargs = {} if parent is None else dict(attach_to=parent)
        actor = self.world.spawn_actor(blueprint, pose, **kwargs)
        self._register(context, actor, kind + '_sensor')
        frames = queue.Queue(maxsize=2)

        def receive(image):
            if frames.full():
                try:
                    frames.get_nowait()
                except queue.Empty:
                    pass
            try:
                frames.put_nowait(image)
            except queue.Full:
                pass

        actor.listen(receive)
        return actor, frames

    def _auxiliary_sensors(self, context, rig, ego, spawn):
        carla = self.carla
        views = []
        for x, y, z, pitch, yaw, fov in rig:
            pose = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(pitch=pitch, yaw=yaw))
            views.append([self._sensor(context, kind, pose, self.width, self.height, fov, ego)
                          for kind in ('semantic_segmentation', 'depth')])
        point = spawn.location
        pose = carla.Transform(carla.Location(x=point.x, y=point.y, z=point.z + 60.),
                               carla.Rotation(pitch=-90., yaw=spawn.rotation.yaw))
        teacher = [self._sensor(context, kind, pose, 2048, 2048, 90.)
                   for kind in ('rgb', 'semantic_segmentation', 'depth')]
        return views, teacher

    def _auxiliary_record(self, frame, measurements, rgb_measurements, snapshot, ego):
        """Decode only measurements already drained from this exact RGB tick."""
        from av_rig_design.data_collection.capture import dataset_light_records
        teacher_images, rig_images = measurements
        for image in teacher_images:
            if image.frame != frame or not np.allclose(image.transform.get_matrix(),
                    teacher_images[0].transform.get_matrix(), atol=1e-6):
                raise ValueError('Teacher frames or poses differ')
        for pair, measured in zip(rig_images, rgb_measurements):
            if any(image.frame != frame or not np.allclose(image.transform.get_matrix(),
                    measured['rgb'].transform.get_matrix(), atol=1e-6) for image in pair):
                raise ValueError('Auxiliary rig frames or RGB poses differ')
        focal = teacher_images[0].width / 2.
        raw = teacher_images[0]
        rgb = np.frombuffer(raw.raw_data, np.uint8).reshape(raw.height, raw.width, 4)[:, :, :3][:, :, ::-1].copy()
        ground_enums = {'Sidewalk': 'Sidewalks', 'Terrain': 'Terrain'}
        ground_tags = {name: int(getattr(self.carla.CityObjectLabel, enum))
                       for name, enum in ground_enums.items() if hasattr(self.carla.CityObjectLabel, enum)}
        teacher_record = dict(rgb=rgb, semantic=_semantic(teacher_images[1]), depth_m=_depth(teacher_images[2]),
            intrinsics=np.array([[focal, 0., raw.width / 2], [0., focal, raw.height / 2], [0., 0., 1.]]),
            sensor_to_world=np.asarray(raw.transform.get_matrix()), frame=frame, rgb_frame=frame,
            semantic_frame=frame, depth_frame=frame, depth_convention='optical_z',
            roadline_tag=int(self.carla.CityObjectLabel.RoadLines), road_tag=int(self.carla.CityObjectLabel.Roads),
            nonpaint_ground_tags=ground_tags,
            nonpaint_ground_enum_names=ground_enums,
            missing_nonpaint_ground_enums=[enum for enum in ground_enums.values()
                                           if not hasattr(self.carla.CityObjectLabel, enum)])
        result = dict(status='available', teacher=teacher_record, light_records=[],
                    ego_path=[], path_complete=False, inventory_complete=False,
                    traffic_light_tag=int(self.carla.CityObjectLabel.TrafficLight),
                    rig_semantic=np.asarray([_semantic(pair[0]) for pair in rig_images]),
                    rig_depth_m=np.asarray([_depth(pair[1]) for pair in rig_images]),
                    rig_annotation_frame_ids=np.full(6, frame, np.int64))
        # Missing signal APIs cannot discard valid, already captured lane evidence.
        try:
            light_records = dataset_light_records(self.world)
            for record in light_records:
                light = self.world.get_actor(record['id'])
                record['state'] = {'Red': 0, 'Yellow': 1, 'Green': 2}.get(str(light.get_state()).split('.')[-1], -1)
                record['state_frame'] = frame
                record['head_boxes_world_carla'] = [
                    [[point.x, point.y, point.z] for point in box.get_world_vertices(self.carla.Transform())]
                    for box in light.get_light_boxes()]
            result.update(light_records=light_records, inventory_complete=True)
        except Exception as error:
            result['light_inventory_error'] = repr(error)
        try:
            transform = snapshot.find(ego.id).get_transform()
            if self.camera_rig == PAPER_RIG:
                path, complete, reason = _path_from_snapshot(self.road_map, transform, with_end_reason=True)
                result['path_end_reason'] = reason
            else:
                path, complete = _path_from_snapshot(self.road_map, transform)
            result.update(ego_path=path, path_complete=complete)
        except Exception as error:
            result['ego_path_error'] = repr(error)
        return result

    @contextmanager
    def capture_trial(self, scene_seed, *, auxiliary=True):
        """Yield one trial's iterator and clean up even if its consumer stops early."""
        if self.closed or self._active:
            raise RuntimeError('Capture is closed or another trial owns this world')
        if isinstance(scene_seed, bool) or int(scene_seed) != scene_seed or not 0 <= scene_seed < 2**32:
            raise ValueError('Scene seed must be a uint32 integer')
        context = self.sim._normal_context(self.world, self.client)
        self._active = True
        receipt, progress = dict(pending=True), dict(completed=False)
        rng_state = np.random.get_state()
        rng_restored = False
        iterator = None
        try:
            # Preserve released disk-scraper draws, including zero-amplitude jitter.
            np.random.seed(int(scene_seed))
            outer_index = int(np.random.randint(len(self.positions)))
            weather_keys = list(self.sim.name2weather)
            weights = np.array([self.sim.weather_ps[key] for key in weather_keys])
            weather_key = weather_keys[int(np.random.choice(len(weather_keys), p=weights / weights.sum()))]
            calib_ix = int(np.random.randint(len(self.scene_names)))
            calibration_name = self.scene_names[calib_ix]
            adjustments = {name: dict(yaw=float(np.random.uniform(0., 0.)), fov=float(np.random.uniform(0., 0.)))
                           for name in CAMERA_NAMES}
            catalog_draw = dict(scene_calib=calibration_name, cam_adjust=adjustments)
            if self.camera_rig == PAPER_RIG:
                rig = paper_uniform_rig(scene_seed)
                camera_source = dict(paper_rig_metadata(scene_seed), discarded_catalog_draw=catalog_draw)
            else:
                rig = named_rig(self.calibrations[calibration_name], adjustments)
                camera_source = catalog_draw
            self.world.set_weather(self.sim.name2weather[weather_key])
            if self.ego_blueprint.has_attribute('color'):
                self.ego_blueprint.set_attribute('color', ','.join(map(str, np.random.randint(0, 256, 3))))
            self.ego_blueprint.set_attribute('role_name', 'ec518_diser_ego')
            last_error = None
            for attempt in range(MAX_EGO_SPAWN_ATTEMPTS):
                try:
                    # scrape_single draws a new waypoint even on its first attempt.
                    spawn_index = int(np.random.choice(len(self.positions)))
                    proposal = self.positions[spawn_index]
                    spawn = self.road_map.get_waypoint(proposal.location).transform
                    spawn.location.z += self.spawn_clearance
                    ego = self._register(context, self.world.spawn_actor(self.ego_blueprint, spawn), 'ego')
                    break
                except RuntimeError as error:
                    if self._owned_server_exited():
                        raise
                    last_error = error
            else:
                raise RuntimeError(f'Ego spawn failed after {MAX_EGO_SPAWN_ATTEMPTS} ordinary draws') from last_error
            ego.set_autopilot(True, tm_port=self.tm_port)
            npcs = self.sim.add_npcs(self.world, self.fix_nnpcs, self.blueprints, spawn, self.positions,
                .5, False, 0., 0., self.tm_port,
                on_spawn=lambda actor, role: self._register(context, actor, role),
                spawn_clearance=self.spawn_clearance)
            cameras, _ = self.sim.get_cameras(rig, None, rig[0, -1], self.world, self.width, self.height,
                ego, None, False, on_spawn=lambda actor, role: self._register(context, actor, role))
            for name, camera in zip(CAMERA_NAMES, cameras):
                camera['name'] = name
            auxiliary_error, views, teacher = None, [], []
            if auxiliary:
                try:
                    views, teacher = self._auxiliary_sensors(context, rig, ego, spawn)
                except Exception as error:
                    auxiliary_error = repr(error)
            np.random.set_state(rng_state)
            rng_restored = True
            trial_metadata = dict(self.episode_metadata, scene_seed=int(scene_seed), outer_waypoint_draw=outer_index,
                ego_start_index=spawn_index, ego_spawn_attempts=attempt + 1,
                **camera_source, weather_key=int(weather_key),
                weather=self.sim._scalar_attributes(self.world.get_weather()), requested_npcs=self.fix_nnpcs,
                actual_npcs=len(npcs), ego_blueprint=ego.type_id, ego_color=ego.attributes.get('color'),
                actor_dynamics='Autopilot requested for ego and NPCs with synchronous Traffic Manager',
                signal_control='natural; no light state/timing/freeze setters',
                trial_loop_steps=self.pref, retained_loop_indices=list(self.steps),
                seed_policy='indexed NumPy trial draws; Traffic Manager and traffic lights run naturally',
                cleanup=receipt)

            if self.saved_row_stride > 1:
                # A single saved row cannot, by itself, establish the full world-tick history.
                start_frame = int(self.world.get_snapshot().frame)
                trial_metadata.update(saved_row_stride=self.saved_row_stride, trial_start_frame=start_frame)
                progress.update(trial_start_frame=start_frame, trial_final_frame=start_frame, trial_ticks=0)

            def observations():
                from av_rig_design.data_collection.diser_annotations import corrected_vehicle_bev, released_vehicle_reference
                auxiliary_available = auxiliary and auxiliary_error is None
                for step in range(self.pref):
                    frame = self.world.tick(self.timeout)
                    if self.saved_row_stride > 1:
                        progress['trial_ticks'] += 1
                        progress['trial_final_frame'] = int(frame)
                        if frame != start_frame + step + 1:
                            raise RuntimeError('Unexpected CARLA tick within the strided trial')
                    rgb, _, measured = self.sim.render(cameras, None, 0, True, False,
                        frame=frame, timeout=self.timeout, return_measurements=True)
                    aux_measurements = None
                    if auxiliary_available:
                        try:
                            aux_measurements = ([self.sim.receive_frame(frames, frame, self.timeout)
                                                 for _, frames in teacher],
                                [[self.sim.receive_frame(frames, frame, self.timeout) for _, frames in pair]
                                 for pair in views])
                        except Exception as error:
                            # Annotation unavailability never redraws or advances this scene.
                            progress['auxiliary_error'] = repr(error)
                            auxiliary_available = False
                    snapshot = self.world.get_snapshot()
                    if snapshot.frame != frame:
                        raise RuntimeError('Another client advanced the capture world')
                    if step not in self.steps:
                        continue
                    boxes, K, E, meta = self.sim._normal_frame_record(ego, npcs, cameras, measured, snapshot)
                    boxes = np.asarray(boxes, np.float64).reshape(-1, 4, 8)
                    reference, meta['vehicle_reference'] = released_vehicle_reference(boxes)
                    meta.update(trial_metadata, trial_step=step, ticks_since_trial_start=step + 1,
                        camera_names=list(CAMERA_NAMES), rgb_sensor_ids=[camera['cam'].id for camera in cameras],
                        npc_actors=[dict(actor_id=npc.id, blueprint=npc.type_id, color=npc.attributes.get('color'),
                            world_pose_carla=snapshot.find(npc.id).get_transform().get_matrix()) for npc in npcs])
                    result = dict(frame=int(frame), snapshot_frame=np.array(frame, np.int64),
                        image=np.asarray(rgb, np.uint8).transpose(0, 3, 1, 2),
                        camera_names=np.asarray(CAMERA_NAMES), intrinsics=K.astype(np.float32),
                        extrinsics=E.astype(np.float32), camera_fov_degrees=rig[:, -1].astype(np.float64),
                        camera_world_poses_carla=np.asarray(meta['camera_world_poses_carla']),
                        camera_ego_poses_carla=np.asarray(meta['camera_ego_poses_carla']),
                        ego_world_pose_carla=np.asarray(meta['ego_world_pose_carla']),
                        npc_world_poses_carla=np.asarray([snapshot.find(npc.id).get_transform().get_matrix()
                                                        for npc in npcs]).reshape(-1, 4, 4),
                        vehicle_boxes_ego_carla=boxes, rgb_frame_ids=np.asarray(meta['rgb_frame_ids'], np.int64),
                        rig_configuration=rig.copy(), metadata=meta,
                        bev=corrected_vehicle_bev(boxes), bev_released=reference)
                    result['auxiliary'] = dict(status='disabled' if not auxiliary else 'unavailable',
                                              error=auxiliary_error or progress.get('auxiliary_error'))
                    if aux_measurements is not None:
                        try:
                            result['auxiliary'] = self._auxiliary_record(frame, aux_measurements, measured, snapshot, ego)
                        except Exception as error:
                            result['auxiliary'] = dict(status='unavailable', error=repr(error))
                    if self.world.get_snapshot().frame != frame:
                        raise RuntimeError('World advanced during snapshot decoding')
                    yield result
                progress['completed'] = True

            iterator = observations()
            yield iterator
        finally:
            primary_error = sys.exc_info()[1]
            if iterator is not None:
                iterator.close()
            if not rng_restored:
                np.random.set_state(rng_state)
            report = self._cleanup_report(context, progress['completed'], primary_error)
            report['cleanup_errors'].extend('Sensor stop: ' + repr(item) for item in report.get('sensor_stop_errors', []))
            if 'trial_start_frame' in progress:
                for key in ('trial_start_frame', 'trial_final_frame', 'trial_ticks'):
                    report[key] = progress[key]
            self._finish_trial_ownership(context, report)
            receipt.clear()
            receipt.update(report, pending=False)
            self.last_cleanup = receipt
            self._active = False
            if report['cleanup_errors']:
                message = 'DISeR trial cleanup failed: ' + '; '.join(report['cleanup_errors'])
                if primary_error is None:
                    raise RuntimeError(message)
                print(message + '; preserving original error', file=sys.stderr)

    def _finish_trial_ownership(self, trial, report):
        released = set(report.get('confirmed_destroyed_actor_ids', ()))
        if self.saved_row_stride > 1 and not report['cleanup_errors'] and released == set(trial['actor_ids']):
            # The trial receipt keeps the destruction acknowledgements. The world owner
            # only needs handles for actors whose cleanup still needs a retry.
            for key in ('actor_ids', 'sensor_ids'):
                self.context[key] = [actor for actor in self.context[key] if actor not in released]
            self.context['normal_sensors'] = [sensor for sensor in self.context['normal_sensors']
                                              if sensor.id not in released]
            for actor in released:
                self.context['actor_roles'].pop(str(actor), None)
            return
        for key in ('confirmed_destroyed_actor_ids', 'stopped_sensor_ids'):
            self.context[key] = sorted(set(self.context.get(key, [])) | set(trial.get(key, [])))

    def close(self):
        """Release only this collector's actors/TM and restore borrowed settings."""
        if self.closed:
            return self.last_cleanup
        primary_error, tm_error = sys.exc_info()[1], None
        if self.context.get('tm_owned') and not self._owned_server_exited():
            try:
                self.tm.set_synchronous_mode(False)
            except Exception as error:
                tm_error = repr(error)
        report = self._cleanup_report(self.context, primary_error is None, primary_error)
        if tm_error:
            report['cleanup_errors'].append('Traffic Manager restore: ' + tm_error)
        self.last_cleanup = report
        self.closed = report.get('native_exited', False) or not report['cleanup_errors']
        if report['cleanup_errors']:
            message = 'DISeR world cleanup failed: ' + '; '.join(report['cleanup_errors'])
            if primary_error is None:
                raise RuntimeError(message)
            print(message + '; preserving original error', file=sys.stderr)
        return report

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()
