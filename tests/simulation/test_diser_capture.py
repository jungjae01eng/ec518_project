"""Bounded six-view capture tests without a CARLA server or GPU."""

from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from av_rig_design.data_collection.diser_capture import DiserCapture, _path_from_snapshot, named_rig, retained_steps
from av_rig_design.data_collection.diser_rigs import CATALOG_RIG, PAPER_RIG, paper_rig_metadata, paper_uniform_rig
from av_rig_design.data_collection.six_view_format import CAMERA_NAMES


def pose(x=0.):
    matrix = np.eye(4)
    matrix[0, 3] = x
    return SimpleNamespace(location=SimpleNamespace(x=x, y=0., z=0.),
                           rotation=SimpleNamespace(yaw=0.), get_matrix=lambda: matrix.copy())


class CaptureBackendTest(unittest.TestCase):
    def setUp(self):
        self.capture = object.__new__(DiserCapture)
        capture = self.capture
        capture.camera_rig = CATALOG_RIG
        capture.closed, capture._active = False, False
        capture.timeout, capture.pref = 1., 150
        capture.steps = retained_steps()
        capture.saved_row_stride = 1
        capture.width, capture.height = 4, 2
        capture.fix_nnpcs, capture.spawn_clearance, capture.tm_port = 2, .05, 8000
        capture.client = object()
        capture.context = self.context()
        capture.episode_metadata = dict(map_name='fixture', world_episode_id=1)
        capture.positions, capture.blueprints = [pose()], ['npc-blueprint']
        capture.road_map = SimpleNamespace(get_waypoint=lambda location: SimpleNamespace(transform=pose()))
        capture.ego_blueprint = SimpleNamespace(has_attribute=lambda name: name == 'color',
                                                set_attribute=mock.Mock())
        capture.scene_names = ['scene-0001']
        capture.calibrations = {'scene-0001': {
            name: dict(trans=[float(index), 0., 1.5], yaw=30. * index, fov=70. + index)
            for index, name in enumerate(CAMERA_NAMES)}}
        capture.tm = SimpleNamespace(set_random_device_seed=mock.Mock())
        ego = SimpleNamespace(id=10, type_id='vehicle.released_ego', attributes={'color': '1,2,3'},
                              set_autopilot=mock.Mock())
        self.ego = ego
        self.frame = 1000

        def tick(timeout):
            self.frame += 1
            return self.frame

        def snapshot():
            return SimpleNamespace(frame=self.frame, find=lambda actor_id:
                                   SimpleNamespace(get_transform=lambda: pose(self.frame)))

        capture.world = SimpleNamespace(tick=mock.Mock(side_effect=tick),
            get_snapshot=snapshot, set_weather=mock.Mock(),
            get_weather=lambda: SimpleNamespace(cloudiness=0.),
            spawn_actor=mock.Mock(return_value=ego))
        cameras = [{'cam': SimpleNamespace(id=20 + index)} for index in range(6)]
        self.cameras = cameras

        def frame_record(car, npcs, sensors, measured, state):
            return [], np.tile(np.eye(3), (6, 1, 1)), np.tile(np.eye(4), (6, 1, 1)), dict(
                rgb_frame_ids=[state.frame] * 6, camera_world_poses_carla=[np.eye(4).tolist()] * 6,
                camera_ego_poses_carla=[np.eye(4).tolist()] * 6, ego_world_pose_carla=np.eye(4).tolist())

        capture.sim = SimpleNamespace(_normal_context=mock.Mock(side_effect=lambda *args: self.context()),
            name2weather={0: 'clear'}, weather_ps={0: 1.}, _scalar_attributes=lambda obj: {'cloudiness': 0.},
            add_npcs=mock.Mock(return_value=[]), get_cameras=mock.Mock(return_value=(cameras, None)),
            render=mock.Mock(side_effect=lambda *args, **kwargs:
                ([np.full((2, 4, 3), index, np.uint8) for index in range(6)], [], [{}] * 6)),
            _normal_frame_record=mock.Mock(side_effect=frame_record),
            _cleanup_normal_context=mock.Mock(side_effect=lambda context, completed, error, timeout:
                dict(completed=completed, cleanup_errors=[], sensor_stop_errors=[])))
        fake_annotations = SimpleNamespace(
            corrected_vehicle_bev=lambda boxes: np.zeros((1, 200, 200), np.uint8),
            released_vehicle_reference=lambda boxes: (np.ones((1, 200, 200), np.uint8), {'status':'literal'}))
        patch = mock.patch.dict('sys.modules', {
            'av_rig_design.data_collection.diser_annotations': fake_annotations})
        patch.start()
        self.addCleanup(patch.stop)

    @staticmethod
    def context():
        return dict(actor_ids=[], actor_roles={}, sensor_ids=[], normal_sensors=[])

    def test_named_pairing_does_not_follow_json_key_order(self):
        calibration = self.capture.calibrations['scene-0001']
        reversed_calibration = dict(reversed(list(calibration.items())))
        adjustments = {name: dict(yaw=1., fov=2.) for name in CAMERA_NAMES}
        rig = named_rig(reversed_calibration, adjustments)
        self.assertEqual(rig[:, 0].tolist(), list(range(6)))
        self.assertEqual(rig[:, -1].tolist(), list(np.arange(72., 78.)))
        self.assertTrue(np.array_equal(rig[:, 3], np.zeros(6)))
        del reversed_calibration[CAMERA_NAMES[0]]
        with self.assertRaisesRegex(ValueError, 'Six named'):
            named_rig(reversed_calibration, adjustments)

    def test_released_trial_cadence_and_same_snapshot_pairing(self):
        rng_state = np.random.get_state()
        with self.capture.capture_trial(42, auxiliary=False) as frames:
            rows = list(frames)
            self.assertTrue(rows[0]['metadata']['cleanup']['pending'])
        self.assertEqual(self.capture.world.tick.call_count, 150)
        self.assertEqual([row['metadata']['trial_step'] for row in rows], list(range(50, 150, 10)))
        self.assertEqual([int(row['snapshot_frame']) for row in rows], list(range(1051, 1150, 10)))
        for row in rows:
            self.assertEqual(row['camera_names'].tolist(), list(CAMERA_NAMES))
            self.assertEqual(row['image'].shape, (6, 3, 2, 4))
            self.assertTrue(np.array_equal(row['image'][:, 0, 0, 0], np.arange(6)))
            self.assertEqual(row['rgb_frame_ids'].tolist(), [int(row['snapshot_frame'])] * 6)
            self.assertEqual(row['vehicle_boxes_ego_carla'].shape, (0, 4, 8))
            self.assertEqual(row['npc_world_poses_carla'].shape, (0, 4, 4))
            self.assertEqual(row['metadata']['requested_npcs'], 2)
            self.assertEqual(row['metadata']['actual_npcs'], 0)
            self.assertEqual(row['metadata']['cleanup']['completed'], True)
            self.assertFalse(row['metadata']['cleanup']['pending'])
            self.assertFalse(row['bev'].any())
            self.assertTrue(row['bev_released'].all())
        self.capture.sim.add_npcs.assert_called_once()
        self.assertEqual(self.capture.sim.add_npcs.call_args.args[1], 2)
        self.ego.set_autopilot.assert_called_once_with(True, tm_port=8000)
        # CARLA 0.9.15 resets all lights from this setter.
        self.capture.tm.set_random_device_seed.assert_not_called()
        restored_state = np.random.get_state()
        self.assertEqual(rng_state[0], restored_state[0])
        self.assertTrue(np.array_equal(rng_state[1], restored_state[1]))
        self.assertEqual(rng_state[2:], restored_state[2:])

    def test_saved_row_stride_preserves_warmup_and_the_full_trial_clock(self):
        cap = self.capture
        cap.saved_row_stride = 10
        self.assertEqual(retained_steps(150, 50, 10, 10), (50,))
        self.assertEqual(retained_steps(150, 51, 10, 3), (60, 90, 120))
        for invalid in (0, -2, 1.5, True, np.bool_(True)):
            with self.subTest(stride=invalid), self.assertRaises(ValueError):
                retained_steps(150, 50, 10, invalid)

        first_images, first_frames = [], []
        for length in (150, 51):
            self.frame = 1000
            cap.pref = length
            cap.steps = retained_steps(length, 50, 10, 10)
            cap.world.tick.reset_mock()
            cap.sim.render.reset_mock()
            with cap.capture_trial(42, auxiliary=False) as frames:
                rows = list(frames)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row['metadata']['trial_start_frame'], 1000)
            self.assertEqual(row['metadata']['trial_step'], 50)
            self.assertEqual(row['metadata']['ticks_since_trial_start'], 51)
            self.assertEqual(row['metadata']['trial_loop_steps'], length)
            self.assertEqual(row['metadata']['saved_row_stride'], 10)
            receipt = row['metadata']['cleanup']
            self.assertTrue(receipt['completed'])
            self.assertEqual((receipt['trial_start_frame'], receipt['trial_final_frame'], receipt['trial_ticks']),
                             (1000, 1000 + length, length))
            self.assertEqual(cap.world.tick.call_count, length)
            self.assertEqual(cap.sim.render.call_count, length)
            first_images.append(row['image'])
            first_frames.append(row['rgb_frame_ids'])
        np.testing.assert_array_equal(first_images[0], first_images[1])
        np.testing.assert_array_equal(first_frames[0], [1051] * 6)
        np.testing.assert_array_equal(first_frames[0], first_frames[1])

    def test_strided_trial_detects_foreign_tick_even_after_its_only_saved_row(self):
        cap = self.capture
        cap.saved_row_stride = 10
        cap.steps = retained_steps(150, 50, 10, 10)

        def tick(timeout):
            self.frame += 2 if self.frame == 1051 else 1
            return self.frame

        cap.world.tick.side_effect = tick
        with self.assertRaisesRegex(RuntimeError, 'Unexpected CARLA tick'):
            with cap.capture_trial(42, auxiliary=False) as frames:
                first = next(frames)
                self.assertEqual(int(first['snapshot_frame']), 1051)
                list(frames)
        self.assertFalse(cap.last_cleanup['completed'])
        self.assertEqual(cap.last_cleanup['trial_ticks'], 52)
        self.assertEqual(cap.last_cleanup['trial_final_frame'], 1053)
        self.assertFalse(first['metadata']['cleanup']['pending'])

    def test_strided_trial_releases_confirmed_handles_and_preserves_failed_owners(self):
        cap = self.capture
        cap.saved_row_stride = 10
        cap.steps = retained_steps(150, 50, 10, 10)
        previous = SimpleNamespace(id=555)
        cap.context.update(actor_ids=[555], actor_roles={'555':'rgb_sensor'}, sensor_ids=[555],
                           normal_sensors=[previous])

        def attach(*args, on_spawn, **kwargs):
            for camera in self.cameras:
                on_spawn(camera['cam'], 'rgb_sensor')
            return self.cameras, None

        cap.sim.get_cameras.side_effect = attach

        def confirmed(trial, completed, error, timeout):
            trial['confirmed_destroyed_actor_ids'] = list(trial['actor_ids'])
            trial['stopped_sensor_ids'] = list(trial['sensor_ids'])
            return dict(completed=completed, cleanup_errors=[],
                        confirmed_destroyed_actor_ids=list(trial['actor_ids']))

        cap.sim._cleanup_normal_context.side_effect = confirmed
        for seed in (42, 43):
            with cap.capture_trial(seed, auxiliary=False) as frames:
                row, = list(frames)
            self.assertEqual(set(row['metadata']['cleanup']['confirmed_destroyed_actor_ids']),
                             {10, 20, 21, 22, 23, 24, 25})
            self.assertEqual(cap.context['actor_ids'], [555])
            self.assertEqual(cap.context['normal_sensors'], [previous])
            self.assertEqual(cap.context['sensor_ids'], [555])
            self.assertEqual(cap.context['actor_roles'], {'555':'rgb_sensor'})
        cap.sim._cleanup_normal_context.side_effect = lambda *args: dict(
            completed=True, confirmed_destroyed_actor_ids=[], cleanup_errors=['missing destruction acknowledgement'])
        with self.assertRaisesRegex(RuntimeError, 'missing destruction'):
            with cap.capture_trial(44, auxiliary=False) as frames:
                list(frames)
        self.assertEqual(set(cap.context['actor_ids']), {10,20,21,22,23,24,25,555})
        self.assertEqual({s.id for s in cap.context['normal_sensors']}, {20,21,22,23,24,25,555})

    def test_early_consumer_exit_and_exception_both_cleanup_once(self):
        with self.capture.capture_trial(42, auxiliary=False) as frames:
            row = next(frames)
        self.assertEqual(self.capture.world.tick.call_count, 51)
        self.assertFalse(row['metadata']['cleanup']['completed'])
        self.assertFalse(self.capture._active)
        self.capture.sim._cleanup_normal_context.assert_called_once()
        self.capture.sim._cleanup_normal_context.reset_mock()
        with self.assertRaisesRegex(RuntimeError, 'writer failed'):
            with self.capture.capture_trial(43, auxiliary=False) as frames:
                next(frames)
                raise RuntimeError('writer failed')
        self.capture.sim._cleanup_normal_context.assert_called_once()
        error = self.capture.sim._cleanup_normal_context.call_args.args[2]
        self.assertEqual(str(error), 'writer failed')

    def test_inner_spawn_uses_its_own_released_random_draw(self):
        self.capture.positions = [pose(float(i)) for i in range(200)]
        self.capture.road_map.get_waypoint = lambda location: SimpleNamespace(transform=pose(location.x))
        rng = np.random.RandomState(42)
        outer = rng.randint(200)
        rng.choice(1, p=[1.])
        rng.randint(1)
        for _ in range(2 * len(CAMERA_NAMES)):
            rng.uniform(0., 0.)
        for _ in range(3):
            rng.randint(256)
        inner = rng.choice(200)
        self.assertNotEqual(outer, inner)
        with self.capture.capture_trial(42, auxiliary=False) as frames:
            row = next(frames)
        self.assertEqual(row['metadata']['outer_waypoint_draw'], outer)
        self.assertEqual(row['metadata']['ego_start_index'], inner)
        self.assertEqual(self.capture.world.spawn_actor.call_args.args[1].location.x, inner)

    def test_random_rig_preserves_scene_draws_and_carries_the_same_six_slots_across_ticks(self):
        cap = self.capture
        cap.positions = [pose(float(i)) for i in range(200)]
        npc_draws = []
        def draw_npcs(*args, **kwargs):
            npc_draws.append(np.random.randint(256, size=20))
            return []
        cap.sim.add_npcs.side_effect = draw_npcs
        with cap.capture_trial(42, auxiliary=False) as frames:
            catalog = next(frames)['metadata']
        original_color = cap.ego_blueprint.set_attribute.call_args_list[0]
        cap.ego_blueprint.set_attribute.reset_mock()
        self.assertNotIn('camera_rig', catalog)
        cap.camera_rig = PAPER_RIG
        expected = paper_uniform_rig(42)
        with cap.capture_trial(42, auxiliary=False) as frames:
            rows = list(frames)
        np.testing.assert_array_equal(npc_draws[0], npc_draws[1])
        self.assertEqual(cap.ego_blueprint.set_attribute.call_args_list[0], original_color)
        np.testing.assert_array_equal(cap.sim.get_cameras.call_args.args[0], expected)
        for row in rows:
            meta = row['metadata']
            for key in ('outer_waypoint_draw', 'weather_key', 'ego_start_index', 'ego_spawn_attempts'):
                self.assertEqual(meta[key], catalog[key])
            self.assertEqual(meta['discarded_catalog_draw'], {k: catalog[k] for k in ('scene_calib','cam_adjust')})
            self.assertNotIn('scene_calib', meta)
            self.assertEqual({k: meta[k] for k in paper_rig_metadata(42)}, paper_rig_metadata(42))
            self.assertEqual(row['camera_names'].tolist(), list(CAMERA_NAMES))
            np.testing.assert_array_equal(row['rig_configuration'], expected)
            np.testing.assert_array_equal(row['camera_fov_degrees'], expected[:, 5])

    def test_real_sensor_transforms_and_paired_annotations_use_signed_mount_parameters(self):
        from av_rig_design.simulation import carla as sim

        rig = paper_uniform_rig(42)
        cap = self.capture
        cap.carla = sim.carla
        cap.world.spawn_actor.side_effect = lambda *args, **kw: mock.Mock()
        with mock.patch.object(sim, 'camera_blueprint', return_value=object()):
            cameras, K = sim.get_cameras(rig, None, rig[0,-1], cap.world, 400, 224, self.ego, None, False)
        self.assertEqual(len(cameras), 6)
        with mock.patch.object(cap, '_sensor', return_value=(object(), object())) as create:
            cap._auxiliary_sensors({}, rig, self.ego, pose())
        for i, (row, actor_call) in enumerate(zip(rig, cap.world.spawn_actor.call_args_list)):
            x, y, z, pitch, yaw, fov = row
            transform = actor_call.args[1]
            xyz, rot = transform.location, transform.rotation
            np.testing.assert_allclose([xyz.x,xyz.y,xyz.z,rot.pitch,rot.yaw,rot.roll], [x,y,z,pitch,yaw,0.], atol=1e-5)
            forward = transform.get_forward_vector()
            p, a = np.deg2rad([pitch, yaw])
            np.testing.assert_allclose([forward.x,forward.y,forward.z],
                                       [np.cos(p)*np.cos(a), np.cos(p)*np.sin(a), np.sin(p)], atol=1e-6)
            self.assertAlmostEqual(K[i,0,0], 200. / np.tan(np.deg2rad(fov/2)))
            self.assertEqual(actor_call.kwargs['attach_to'], self.ego)
            for paired in create.call_args_list[2*i:2*i+2]:
                np.testing.assert_array_equal(paired.args[2].get_matrix(), transform.get_matrix())
                self.assertEqual((paired.args[5], paired.args[6]), (fov, self.ego))

    def test_signal_prefix_records_the_observed_terminus_only_in_the_new_profile(self):
        def waypoint(s, following=(), junction=False):
            return SimpleNamespace(transform=pose(s), s=s, road_id=2, section_id=0, lane_id=-1,
                                   is_junction=junction, next=lambda distance: following)
        road_end = waypoint(9.)
        fork = waypoint(9., [waypoint(8.5), waypoint(12.7)])
        junction = waypoint(9., junction=True)
        for first, limit, reason, complete in [
            (None, 60, 'no_waypoint', False),
            (junction, 60, 'junction_start', False),
            (waypoint(8.5,[junction]), 60, 'junction_reached', True),
            (waypoint(8.5,[road_end]), 60, 'road_end', True),
            (waypoint(8.5,[fork]), 60, 'fork', False),
            (waypoint(8.5,[fork]), .5, 'range_limit', True),
        ]:
            road=SimpleNamespace(get_waypoint=lambda location: first)
            with self.subTest(reason=reason):
                old, old_complete = _path_from_snapshot(road, pose(), limit)
                path, observed_complete, observed_reason = _path_from_snapshot(road, pose(), limit, with_end_reason=True)
                self.assertEqual((observed_reason, observed_complete, old_complete),(reason, complete, complete))
                self.assertEqual([p['s_m'] for p in path],[p['x'] for p in old])
                self.assertEqual([{k:v for k,v in p.items() if k!='s_m'} for p in path],old)

    def test_consecutive_spawn_collisions_do_not_select_a_new_trial_seed(self):
        self.capture.world.spawn_actor.side_effect = [RuntimeError('spawn collision')] * 23 + [self.ego]
        with self.capture.capture_trial(1000042, auxiliary=False) as frames:
            row = next(frames)
        self.assertEqual(row['metadata']['ego_spawn_attempts'], 24)
        self.assertEqual(row['metadata']['scene_seed'], 1000042)
        self.capture.world.set_weather.assert_called_once()
        self.assertFalse(self.capture._active)

    def test_auxiliary_setup_failure_preserves_scene_without_retry(self):
        with mock.patch.object(self.capture, '_auxiliary_sensors', side_effect=RuntimeError('aux unavailable')):
            with self.capture.capture_trial(42, auxiliary=True) as frames:
                rows = list(frames)
        self.assertEqual(len(rows), 10)
        self.assertEqual(self.capture.world.tick.call_count, 150)
        self.assertEqual(self.capture.world.spawn_actor.call_count, 1)
        self.assertTrue(all(row['auxiliary']['status'] == 'unavailable' for row in rows))
        self.assertIn('aux unavailable', rows[0]['auxiliary']['error'])

    def test_auxiliary_timeout_does_not_repeat_timeout_or_extra_ticks(self):
        self.capture.sim.receive_frame = mock.Mock(side_effect=TimeoutError('missing auxiliary frame'))
        sensors = ([], [(object(), object())])
        with mock.patch.object(self.capture, '_auxiliary_sensors', return_value=sensors):
            with self.capture.capture_trial(42, auxiliary=True) as frames:
                rows = list(frames)
        self.capture.sim.receive_frame.assert_called_once()
        self.assertEqual(self.capture.world.tick.call_count, 150)
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(row['auxiliary']['status'] == 'unavailable' for row in rows))

    def test_missing_signal_api_retains_teacher_and_installed_ground_enums(self):
        self.capture.carla = SimpleNamespace(CityObjectLabel=SimpleNamespace(
            RoadLines=24, Roads=1, TrafficLight=7, Sidewalks=2, Terrain=10))
        image = SimpleNamespace(frame=1000, width=4, height=2, transform=pose(),
                                raw_data=np.zeros((2, 4, 4), np.uint8).tobytes())
        images = ([image] * 3, [[image, image] for _ in range(6)])
        fake_capture = SimpleNamespace(dataset_light_records=mock.Mock(
            side_effect=AttributeError('get_stop_waypoints unavailable')))
        with mock.patch.dict('sys.modules', {'av_rig_design.data_collection.capture': fake_capture}):
            result = self.capture._auxiliary_record(1000, images,
                [{'rgb': image} for _ in range(6)], self.capture.world.get_snapshot(), self.ego)
        self.assertEqual(result['status'], 'available')
        self.assertEqual(result['teacher']['nonpaint_ground_tags'], {'Sidewalk': 2, 'Terrain': 10})
        self.assertEqual(result['teacher']['missing_nonpaint_ground_enums'], [])
        self.assertEqual(result['teacher']['roadline_tag'], 24)
        self.assertEqual(result['traffic_light_tag'], 7)
        self.assertEqual(result['teacher']['semantic'].shape, (2, 4))
        self.assertEqual(result['rig_depth_m'].shape, (6, 2, 4))
        self.assertFalse(result['inventory_complete'])
        self.assertIn('get_stop_waypoints', result['light_inventory_error'])

    def test_cleanup_failure_reports_without_hiding_writer_failure(self):
        self.capture.sim._cleanup_normal_context.side_effect = lambda *args: dict(
            completed=False, cleanup_errors=['owned actor still alive'], sensor_stop_errors=[])
        with mock.patch('sys.stderr') as stderr:
            with self.assertRaisesRegex(RuntimeError, 'writer failed'):
                with self.capture.capture_trial(42, auxiliary=False) as frames:
                    next(frames)
                    raise RuntimeError('writer failed')
        self.assertIn('owned actor still alive', ''.join(call.args[0] for call in stderr.write.call_args_list))
        self.assertIn('owned actor still alive', self.capture.last_cleanup['cleanup_errors'])
        self.assertFalse(self.capture._active)

    def test_invalid_cadence_and_seed_do_not_start_scene(self):
        self.assertEqual(retained_steps(), tuple(range(50, 150, 10)))
        for values in ((10, 10, 1), (10, -1, 1), (10, 0, 0), (10.5, 0, 1), (True, 0, 1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                retained_steps(*values)
        for seed in (-1, 2**32, True, 1.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                with self.capture.capture_trial(seed, auxiliary=False):
                    self.fail('Invalid seed entered capture context')
        self.capture.world.spawn_actor.assert_not_called()


if __name__ == '__main__':
    unittest.main()
