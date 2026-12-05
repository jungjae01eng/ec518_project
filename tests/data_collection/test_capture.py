"""Matched capture, frame observation and bounded world restoration."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
import yaml
from tests.fixtures.paths import PROJECT
from tests.fixtures.geometry import MAP_XML, sample
from av_rig_design.simulation.labels import (
    canonical_opendrive_sha256,
)


def _pilot_capture_fixture():
    """Create independent light, actor and world state for one cleanup scenario."""
    approach_waypoint = SimpleNamespace(
        road_id=19, section_id=0, lane_id=-1, s=90., is_junction=True,
        get_junction=lambda: SimpleNamespace(id=143),
    )
    light = Mock(id=7, type_id='traffic.traffic_light')
    teacher_sensor = Mock(id=111, type_id='sensor.camera.semantic_segmentation')
    light_state = dict(value='Green', frozen=False)
    light_durations = dict(red=5., yellow=2., green=9.)

    # Fake light setters update readable state, so ignored restoration is detectable.
    def set_light_state(value):
        light_state['value'] = value

    def set_light_frozen(value):
        light_state['frozen'] = value

    light.get_opendrive_id.return_value = '7'
    light.get_stop_waypoints.return_value = [approach_waypoint]
    light.get_affected_lane_waypoints.return_value = [approach_waypoint]
    light_box = Mock()
    light_box.get_world_vertices.return_value = [
        SimpleNamespace(x=x, y=y, z=z)
        for x in (9., 11.) for y in (-.3, .3) for z in (2.5, 3.5)
    ]
    light.get_light_boxes.return_value = [light_box]
    light.get_state.side_effect = lambda: light_state['value']
    light.set_state.side_effect = set_light_state
    light.is_frozen.side_effect = lambda: light_state['frozen']
    light.freeze.side_effect = set_light_frozen
    for color in light_durations:
        # Default arguments bind this loop's color for each fake getter/setter.
        def get_duration(color=color):
            return light_durations[color]

        def set_duration(value, color=color):
            light_durations[color] = value

        getattr(light, 'get_' + color + '_time').side_effect = get_duration
        getattr(light, 'set_' + color + '_time').side_effect = set_duration

    # The fake world retains settings/weather and removes actors only on destroy.
    world = Mock()
    client = Mock()
    original_settings = SimpleNamespace(
        synchronous_mode=False, fixed_delta_seconds=None, no_rendering_mode=False,
    )
    world_state = dict(
        settings=deepcopy(original_settings),
        weather=SimpleNamespace(cloudiness=42.),
    )
    actors = [light]

    def apply_settings(settings):
        world_state['settings'] = deepcopy(settings)

    def set_weather(weather):
        world_state['weather'] = SimpleNamespace(cloudiness=weather.cloudiness)

    world.get_map.return_value = SimpleNamespace(
        name='Town01', to_opendrive=lambda: MAP_XML,
        get_waypoint_xodr=lambda *args: approach_waypoint,
    )
    world.get_settings.side_effect = lambda: deepcopy(world_state['settings'])
    world.apply_settings.side_effect = apply_settings
    world.get_weather.side_effect = lambda: deepcopy(world_state['weather'])
    world.set_weather.side_effect = set_weather
    world.get_actors.side_effect = lambda: list(actors)
    world.tick.return_value = 41
    world.get_snapshot.return_value = SimpleNamespace(frame=41)
    world.wait_for_tick.return_value = SimpleNamespace(frame=42)
    client.get_server_version.return_value = '0.9.15'
    client.get_world.return_value = world

    return SimpleNamespace(
        light=light, teacher_sensor=teacher_sensor, light_state=light_state,
        light_durations=light_durations, world=world, client=client,
        original_settings=original_settings, world_state=world_state, actors=actors,
        set_light_state=set_light_state,
    )


class MultitaskLabelsTest(unittest.TestCase):
    def test_three_state_bundle_holds_geometry_but_not_rendered_pixels(self):
        from av_rig_design.data_collection.capture import validate_matched_cases, validate_out_of_view
        cases = []
        for signal_class in range(3):
            inputs, targets, metadata = sample()
            inputs['image'][:] = signal_class / 2  # Matching geometry permits different pixels.
            targets['signal_state'][0] = signal_class
            metadata.update(
                ego_to_world=np.eye(4), npc_to_world=[np.eye(4)],
                map_fingerprint='one_map', governing_signal_id=7, weather={},
            )
            cases.append(dict(inputs=inputs, targets=targets, metadata=metadata))
        validate_matched_cases(cases)

        # Each rejected variation changes just one property of the matched scene.
        for field in ('calibration', 'vehicle', 'lane', 'pose', 'controller', 'state', 'weather'):
            changed_cases = deepcopy(cases)
            if field == 'calibration':
                changed_cases[1]['inputs']['intrinsics'][0, 0, 0, 0] += 1
            elif field == 'vehicle':
                changed_cases[1]['targets']['vehicle_bev'][0, 0, 1, 1] = 1
            elif field == 'lane':
                changed_cases[1]['targets']['lane_bev'][0, 0, 1, 1] = 1
            elif field == 'pose':
                changed_cases[1]['metadata']['ego_to_world'][0, 3] = 1
            elif field == 'controller':
                changed_cases[1]['metadata']['governing_signal_id'] = 8
            elif field == 'state':
                changed_cases[1]['targets']['signal_state'][0] = 0
            elif field == 'weather':
                changed_cases[1]['metadata']['weather'] = {'cloudiness': 1.}
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_matched_cases(changed_cases)

        # Looking away changes visibility, not controller identity or eligibility.
        diagnostic = deepcopy(cases[0])
        diagnostic['metadata']['signal_visibility'] = {'in_fov': False}
        validate_out_of_view(cases[0], diagnostic)
        diagnostic['metadata']['signal_visibility']['in_fov'] = True
        with self.assertRaises(ValueError):
            validate_out_of_view(cases[0], diagnostic)
        diagnostic['metadata']['signal_visibility']['in_fov'] = False
        diagnostic['targets']['signal_eligible'][0] = False
        with self.assertRaises(ValueError):
            validate_out_of_view(cases[0], diagnostic)

    def test_existing_pilot_directory_is_refused_before_simulator_access(self):
        from av_rig_design.data_collection import capture
        with tempfile.TemporaryDirectory() as directory:
            client = Mock()
            with self.assertRaises(FileExistsError):
                capture.collect({}, directory, client=client)
            client.get_world.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_pilot_output_symlink_never_creates_or_writes_its_target(self):
        from av_rig_design.data_collection import capture
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for occupied in (False, True):
                with self.subTest(occupied=occupied):
                    target = base / ('occupied' if occupied else 'absent')
                    if occupied:
                        target.mkdir()
                    link = base / ('link-occupied' if occupied else 'link-absent')
                    link.symlink_to(target, target_is_directory=True)
                    with self.assertRaises(FileExistsError):
                        capture.collect({}, link, client=Mock())
                    self.assertEqual(target.exists(), occupied)
                    self.assertTrue(link.is_symlink())

    def test_collection_failure_cleans_sensor_and_restores_original_state(self):
        from av_rig_design.data_collection import capture as collector
        from av_rig_design.simulation import carla as simulator

        project_root = PROJECT
        plan_path = project_root / 'av_rig_design/configs/multitask_labels.yaml'
        plan = yaml.safe_load(plan_path.read_text())
        plan['map']['canonical_opendrive_sha256'] = canonical_opendrive_sha256(MAP_XML)

        # Test successful restore, an ignored state setter, and an exhausted deadline.
        for mode in ('confirmed', 'unconfirmed', 'deadline'):
            with self.subTest(restoration=mode):
                fixture = _pilot_capture_fixture()
                light, teacher_sensor = fixture.light, fixture.teacher_sensor
                light_state, light_durations = fixture.light_state, fixture.light_durations
                world, client, actors = fixture.world, fixture.client, fixture.actors
                original_settings, world_state = fixture.original_settings, fixture.world_state
                set_light_state = fixture.set_light_state

                def destroy(commands, tick):
                    self.assertFalse(tick)
                    self.assertEqual(len(commands), 1)
                    actors.remove(teacher_sensor)
                    return [SimpleNamespace(error='')]

                capture_failure = RuntimeError('controlled failure after GT sensor registration')

                def fail_capture(context, *args):
                    actors.append(teacher_sensor)
                    collector._register(context, teacher_sensor, 'semantic_sensor')
                    light_state['value'] = 'Red'
                    light_durations['red'] = 99.
                    raise capture_failure

                client.apply_batch_sync.side_effect = destroy

                setter_works = mode != 'unconfirmed'
                if setter_works:
                    light.set_state.side_effect = set_light_state
                else:
                    light.set_state.side_effect = lambda value: None
                clock = {'seconds': 0.}

                def expire_restoration_tick(timeout):
                    clock['seconds'] = plan['timeout'] + 1.
                    raise TimeoutError('controlled restoration deadline exhausted')

                if mode == 'deadline':
                    world.tick.side_effect = expire_restoration_tick
                    world.get_snapshot.side_effect = [SimpleNamespace(frame=42)]
                else:
                    world.tick.side_effect = None
                    world.get_snapshot.side_effect = [
                        SimpleNamespace(frame=41), SimpleNamespace(frame=42),
                    ]

                # Only teacher capture is replaced; real collector/finalization code runs.
                with (
                    tempfile.TemporaryDirectory() as directory,
                    patch.object(collector, '_capture_teacher', fail_capture),
                    patch('carla.Client', side_effect=AssertionError('No RPC allowed')),
                    patch.object(collector, 'monotonic', lambda: clock['seconds']),
                    patch.object(
                        simulator, '_cleanup_normal_context',
                        wraps=simulator._cleanup_normal_context,
                    ) as cleanup_spy,
                ):
                    output = Path(directory) / 'pilot'
                    with self.assertRaises(RuntimeError) as caught:
                        collector.collect(plan, output, client=client)
                    self.assertIs(caught.exception, capture_failure)
                    manifest = yaml.safe_load((output / 'manifest.json').read_text())
                    cleanup_spy.assert_called_once()
                    if mode == 'deadline':
                        self.assertGreater(cleanup_spy.call_args.args[-1], 0)
                        self.assertLessEqual(cleanup_spy.call_args.args[-1], 1.)

                # Actors/settings must be restored even when readback cannot be proven.
                teacher_sensor.stop.assert_called_once()
                world.tick.assert_called_once()
                self.assertGreater(world.tick.call_args.args[0], 0)
                self.assertLessEqual(world.tick.call_args.args[0], plan['timeout'])
                self.assertEqual(actors, [light])
                self.assertEqual(light_state, dict(value='Green' if setter_works else 'Red', frozen=False))
                self.assertEqual(light_durations['red'], 5.)
                self.assertEqual(vars(world_state['settings']), vars(original_settings))
                self.assertEqual(world_state['weather'].cloudiness, 42.)
                self.assertEqual(manifest['cleanup']['remaining_actor_ids'], [])

                # Cleanup must report missing confirmation without masking capture failure.
                if mode == 'deadline':
                    readback = manifest.get('light_restore_before_unfreeze', {})
                    self.assertFalse(readback.get('states_and_durations_match', False))
                    self.assertEqual(light.freeze.call_args.args, (False,))
                    self.assertEqual(manifest['finalization_attempted'], dict(global_unfreeze=True, owned_cleanup=True))
                    self.assertIn('deadline exhausted', ' '.join(manifest['cleanup_errors']))
                else:
                    readback = manifest['light_restore_before_unfreeze']
                    self.assertEqual(readback['frame'], 41)
                    self.assertEqual(readback['states_and_durations_match'], setter_works)
                    self.assertTrue(readback['all_frozen'])
                self.assertTrue(manifest['light_restore_after_cleanup']['freeze_and_durations_match'])
                self.assertEqual(manifest['light_restore_after_cleanup']['frame'], 42)
                if mode == 'confirmed':
                    self.assertEqual(manifest['cleanup_errors'], [])
                else:
                    self.assertEqual(manifest['status'], 'failed_cleanup')
                    self.assertTrue(manifest['cleanup_errors'])


class DatasetFrameObserverTests(unittest.TestCase):
    def test_optional_observer_does_not_query_or_change_the_world(self):
        from av_rig_design.data_collection.capture import observe_dataset_frame
        world = Mock()
        self.assertIsNone(observe_dataset_frame(world, Mock(frame=10), None))
        world.get_snapshot.assert_not_called()
        world.tick.assert_not_called()

    def test_observer_evidence_is_stamped_at_the_current_capture_frame(self):
        from av_rig_design.data_collection.capture import observe_dataset_frame
        world, snapshot = Mock(), Mock(frame=10)
        world.get_snapshot.return_value = snapshot
        observer = Mock(return_value=dict(ambient_lights=[dict(opendrive_id='1', state='Red')]))
        result = observe_dataset_frame(world, snapshot, observer)
        self.assertEqual(result['frame'], 10)
        observer.assert_called_once_with(world, snapshot)
        world.tick.assert_not_called()

    def test_observer_rejects_world_advancement_and_wrong_frame_evidence(self):
        from av_rig_design.data_collection.capture import observe_dataset_frame
        world, snapshot = Mock(), Mock(frame=10)
        world.get_snapshot.side_effect = [snapshot, Mock(frame=11)]
        with self.assertRaisesRegex(RuntimeError, 'advanced during'):
            observe_dataset_frame(world, snapshot, lambda *_: {})
        world.get_snapshot.side_effect = None
        world.get_snapshot.return_value = snapshot
        with self.assertRaisesRegex(ValueError, 'different frame'):
            observe_dataset_frame(world, snapshot, lambda *_: dict(frame=9))


class RecordedNpcReplayTests(unittest.TestCase):
    """Native CARLA transforms and disconnected actor creation; no RPC or renderer."""

    def setUp(self):
        import carla
        self.records = [dict(blueprint='vehicle.first', color='1,2,3',
            pose=carla.Transform(carla.Location(x=10., y=-20., z=.3),
                                 carla.Rotation(pitch=.43, yaw=108., roll=2.)).get_matrix()),
            dict(blueprint='vehicle.second', color='253,0,9',
            pose=carla.Transform(carla.Location(x=-17., y=30., z=.4),
                                 carla.Rotation(pitch=-.41, yaw=-92., roll=-3.)).get_matrix())]
        self.blueprints = {record['blueprint']: Mock(id=record['blueprint']) for record in self.records}
        for blueprint in self.blueprints.values():
            blueprint.has_attribute.side_effect = lambda name: name == 'color'
        self.world = Mock()
        self.library = self.world.get_blueprint_library.return_value
        self.library.find.side_effect = self.blueprints.__getitem__
        self.library.filter.side_effect = AssertionError('Replay must not enumerate blueprint choices')
        self.world.get_map.side_effect = AssertionError('Replay must not enumerate waypoints')
        self.actors = [Mock(id=100), Mock(id=101)]
        self.world.spawn_actor.side_effect = self.actors
        self.context = dict(world=self.world, actor_ids=[], actor_roles={})

    def test_native_transform_roundtrip_preserves_pitch_roll_and_translation(self):
        import carla
        from av_rig_design.data_collection.capture import _recorded_npc_transform
        for angles in ((.43, 108., 2.), (-.41, -92., -3.), (90., 30., 10.), (-90., -40., 20.)):
            with self.subTest(angles=angles):
                expected = carla.Transform(carla.Location(x=10., y=-20., z=.3),
                    carla.Rotation(pitch=angles[0], yaw=angles[1], roll=angles[2])).get_matrix()
                np.testing.assert_allclose(_recorded_npc_transform(expected).get_matrix(), expected,
                                           atol=2e-4, rtol=0)

    def test_replay_uses_saved_order_colors_and_poses_without_candidate_lists(self):
        from av_rig_design.data_collection.capture import _spawn_recorded_npcs
        original = deepcopy(self.records)
        # Inverting library insertion order cannot alter identity-based lookup.
        self.blueprints = dict(reversed(list(self.blueprints.items())))
        self.library.find.side_effect = self.blueprints.__getitem__
        self.assertEqual(_spawn_recorded_npcs(self.context, self.records, 2), self.actors)
        self.assertEqual([call.args[0] for call in self.library.find.call_args_list],
                         [record['blueprint'] for record in self.records])
        for record, call, actor in zip(self.records, self.world.spawn_actor.call_args_list, self.actors):
            self.assertIs(call.args[0], self.blueprints[record['blueprint']])
            np.testing.assert_allclose(call.args[1].get_matrix(), record['pose'], atol=2e-4, rtol=0)
            call.args[0].set_attribute.assert_called_once_with('color', record['color'])
            actor.set_simulate_physics.assert_called_once_with(False)
        self.assertEqual(self.records, original)
        self.assertEqual(self.context['actor_ids'], [100, 101])

    def test_missing_records_invalid_poses_and_count_fail_before_any_spawn(self):
        from av_rig_design.data_collection.capture import _spawn_recorded_npcs
        invalid = [None, [], self.records[:1]]
        for key in ('blueprint', 'color', 'pose'):
            changed = deepcopy(self.records)
            del changed[1][key]
            invalid.append(changed)
        for field, value in (('color', '1,2,256'), ('blueprint', 'walker.person')):
            changed = deepcopy(self.records)
            changed[1][field] = value
            invalid.append(changed)
        for pose in (np.eye(3), np.full((4, 4), np.nan), np.diag([2., 1., 1., 1.]),
                     np.diag([-1., 1., 1., 1.])):
            changed = deepcopy(self.records)
            changed[1]['pose'] = pose
            invalid.append(changed)
        for records in invalid:
            with self.subTest(records=records), self.assertRaises(ValueError):
                _spawn_recorded_npcs(self.context, records, 2)
        self.world.spawn_actor.assert_not_called()

    def test_empty_recording_is_explicit_and_does_not_invoke_random_sampling(self):
        from av_rig_design.data_collection.capture import _spawn_recorded_npcs
        self.assertEqual(_spawn_recorded_npcs(self.context, [], 0), [])
        self.world.spawn_actor.assert_not_called()

    def test_color_availability_must_match_and_absent_color_is_not_defaulted(self):
        from av_rig_design.data_collection.capture import _spawn_recorded_npcs
        self.records[0]['color'] = None
        with self.assertRaisesRegex(ValueError, 'color availability'):
            _spawn_recorded_npcs(self.context, self.records, 2)
        self.world.spawn_actor.assert_not_called()
        first = self.blueprints[self.records[0]['blueprint']]
        first.has_attribute.return_value, first.has_attribute.side_effect = False, None
        _spawn_recorded_npcs(self.context, self.records, 2)
        first.set_attribute.assert_not_called()

    def test_missing_blueprint_and_collision_never_retry_or_redraw(self):
        from av_rig_design.data_collection.capture import _spawn_recorded_npcs
        for failure in ('blueprint', 'collision'):
            with self.subTest(failure=failure):
                self.setUp()
                if failure == 'blueprint':
                    self.library.find.side_effect = [self.blueprints['vehicle.first'], RuntimeError('missing blueprint')]
                else:
                    self.world.spawn_actor.side_effect = [self.actors[0], RuntimeError('collision')]
                with self.assertRaisesRegex(RuntimeError, 'missing blueprint|collision'):
                    _spawn_recorded_npcs(self.context, self.records, 2)
                self.assertEqual(self.library.find.call_count, 2)
                self.assertEqual(self.world.spawn_actor.call_count, 1 if failure == 'blueprint' else 2)
                self.assertEqual(self.context['actor_ids'], [100])

    def test_physics_failure_retains_created_actor_for_existing_finally_cleanup(self):
        from av_rig_design.data_collection.capture import _spawn_recorded_npcs
        self.actors[0].set_simulate_physics.side_effect = RuntimeError('physics setup failure')
        with self.assertRaisesRegex(RuntimeError, 'physics setup failure'):
            _spawn_recorded_npcs(self.context, self.records, 2)
        self.assertEqual(self.context['actor_ids'], [100])
        self.assertEqual(self.context['actor_roles'], {'100': 'vehicle'})
        self.assertEqual(self.world.spawn_actor.call_count, 1)


class DatasetLightRestorationTests(unittest.TestCase):
    def test_original_states_are_set_once_and_confirmed_on_second_tick(self):
        from av_rig_design.data_collection.capture import _restore_dataset_light_states
        light = Mock(id=119)
        light.get_opendrive_id.return_value = '1631'
        light.get_state.side_effect = ['Green', 'Red']
        light.is_frozen.return_value = True
        world = Mock()
        world.tick.side_effect = [101, 102]
        observations = []
        with patch('av_rig_design.data_collection.capture.monotonic', return_value=0.):
            _restore_dataset_light_states(world, [(light, 'Red', False)], 1., observations)
        light.set_state.assert_called_once_with('Red')
        self.assertEqual(world.tick.call_count, 2)
        self.assertEqual([item['frame'] for item in observations], [101, 102])
        self.assertEqual(observations[0]['mismatched_actor_ids'], [119])
        self.assertEqual(observations[1]['mismatched_actor_ids'], [])
        self.assertEqual(observations[0]['lights'][0]['opendrive_id'], '1631')

    def test_persistent_light_mismatch_fails_after_three_ticks(self):
        from av_rig_design.data_collection.capture import _restore_dataset_light_states
        light = Mock(id=119)
        light.get_opendrive_id.return_value = '1631'
        light.get_state.return_value = 'Green'
        light.is_frozen.return_value = True
        world = Mock()
        world.tick.side_effect = [101, 102, 103]
        observations = []
        with patch('av_rig_design.data_collection.capture.monotonic', return_value=0.):
            with self.assertRaises(RuntimeError):
                _restore_dataset_light_states(world, [(light, 'Red', False)], 1., observations)
        light.set_state.assert_called_once_with('Red')
        self.assertEqual(world.tick.call_count, 3)
        self.assertEqual(len(observations), 3)
        self.assertTrue(all(item['mismatched_actor_ids'] == [119] for item in observations))

    def test_light_confirmation_stops_at_deadline(self):
        from av_rig_design.data_collection.capture import _restore_dataset_light_states
        light = Mock(id=119)
        world = Mock()
        with patch('av_rig_design.data_collection.capture.monotonic', return_value=2.):
            with self.assertRaises(TimeoutError):
                _restore_dataset_light_states(world, [(light, 'Red', False)], 1., [])
        light.set_state.assert_called_once_with('Red')
        world.tick.assert_not_called()

    def test_freeze_confirmation_waits_passively_for_fresh_snapshot(self):
        from av_rig_design.data_collection.capture import _confirm_dataset_light_freeze_flags
        light = Mock(id=119)
        light.is_frozen.side_effect = [True, False]
        world = Mock()
        world.get_snapshot.side_effect = [SimpleNamespace(frame=101), SimpleNamespace(frame=102)]
        observations = []
        with patch('av_rig_design.data_collection.capture.monotonic', return_value=0.):
            _confirm_dataset_light_freeze_flags(world, [(light, 'Red', False)], 1., observations)
        world.wait_for_tick.assert_called_once_with(1.)
        world.tick.assert_not_called()
        light.freeze.assert_not_called()
        self.assertEqual([item['frame'] for item in observations], [101, 102])

    def test_persistent_freeze_flag_mismatch_fails_at_deadline(self):
        from av_rig_design.data_collection.capture import _confirm_dataset_light_freeze_flags
        light = Mock(id=119)
        light.is_frozen.return_value = True
        world = Mock()
        world.get_snapshot.side_effect = [SimpleNamespace(frame=101), SimpleNamespace(frame=102)]
        observations = []
        with patch('av_rig_design.data_collection.capture.monotonic', side_effect=[0., 2.]):
            with self.assertRaises(TimeoutError):
                _confirm_dataset_light_freeze_flags(world, [(light, 'Red', False)], 1., observations)
        world.wait_for_tick.assert_called_once_with(1.)
        world.tick.assert_not_called()
        self.assertEqual(len(observations), 2)


if __name__ == '__main__':
    unittest.main()
