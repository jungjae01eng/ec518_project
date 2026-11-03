"""Offline label contracts and geometry; no simulator/model construction."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design'))
from src.multitask_labels import (
    build_lane_bev,
    build_vehicle_bev,
    canonical_opendrive_sha256,
    load_plan,
    resolve_governing_signal,
    signal_visibility,
    validate_sample,
)


# Small fixtures keep these checks independent of saved experiment outputs.
BEV = dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.)
MAP_XML = ('<OpenDRIVE><road id="19" length="120"><lanes><laneSection s="0">'
           '<right><lane id="-1" type="driving"/></right></laneSection></lanes></road>'
           '<junction id="143"><connection incomingRoad="19"><laneLink from="-1" to="-1"/>'
           '</connection></junction><junction id="26"/><junction id="87"/></OpenDRIVE>')


def box(forward_corners, right_corners):
    """Four CARLA bottom corners followed by their top counterparts."""
    return np.array([
        forward_corners * 2,
        right_corners * 2,
        [0.] * 4 + [1.5] * 4,
        [1.] * 8,
    ])


def sample():
    """One structurally valid candidate, with prediction inputs separate from GT."""
    intrinsics = np.array([
        [200., 0., 200.],
        [0., 200., 112.],
        [0., 0., 1.],
    ], np.float32)
    inputs = dict(
        image=np.full((1, 1, 3, 224, 400), .5, np.float32),
        intrinsics=intrinsics[None, None],
        extrinsics=np.eye(4, dtype=np.float32)[None, None],
    )
    targets = dict(
        vehicle_bev=np.zeros((1, 1, 200, 200), np.uint8),
        lane_bev=np.zeros((1, 1, 200, 200), np.uint8),
        lane_valid=np.ones((1, 1, 200, 200), bool),
        signal_state=np.array([0], np.int64),
        signal_eligible=np.array([True]),
    )
    metadata = dict(
        frame=10, image_frame=10, snapshot_frame=10, label_frame=10,
        signal_frame=10, lane_source_frame=5, lane_status='candidate_unverified',
    )
    return inputs, targets, metadata


def teacher(size=800):
    """An overhead paint teacher with known projection and depth in metres."""
    # At 100 m with focal length 800 px, one source pixel spans 0.125 m.
    sensor_to_world = np.array([
        [0., 0., 1., 0.],
        [0., 1., 0., 0.],
        [-1., 0., 0., 100.],
        [0., 0., 0., 1.],
    ])
    semantic_ids = np.ones((size, size), np.uint8)
    if size == 800:
        semantic_ids[320:336, 401] = 24
        semantic_ids[352:368, 401] = 24
    intrinsics = np.array([
        [800., 0., size / 2],
        [0., 800., size / 2],
        [0., 0., 1.],
    ])
    return dict(
        semantic=semantic_ids, intrinsics=intrinsics,
        sensor_to_world=sensor_to_world, roadline_tag=24, ground_z=0., frame=5,
        rgb_frame=5, semantic_frame=5, depth_frame=5, paint_accepted=False,
        depth_m=np.full((size, size), 100.), depth_convention='optical_z',
    )


class MultitaskLabelsTest(unittest.TestCase):
    # Validate the declared map identity and train/design-validation/test boundary.
    def test_opendrive_identity_ignores_xml_serialization(self):
        first = '<OpenDRIVE><road id="1" length="10"/></OpenDRIVE>'
        second = '<OpenDRIVE>\n <road length="10" id="1"></road>\n</OpenDRIVE>'
        self.assertEqual(canonical_opendrive_sha256(first), canonical_opendrive_sha256(second))
        changed_map = first.replace('10', '11')
        self.assertNotEqual(canonical_opendrive_sha256(first), canonical_opendrive_sha256(changed_map))

    def test_capture_plan_rejects_reserved_intersections_and_wrong_map(self):
        project_root = Path(__file__).resolve().parents[1]
        plan_path = project_root / 'av_rig_design/configs/multitask_labels.yaml'
        plan = yaml.safe_load(plan_path.read_text())
        with tempfile.TemporaryDirectory() as directory:
            map_path = Path(directory) / 'map.xodr'
            config_path = Path(directory) / 'plan.yaml'
            map_path.write_text(MAP_XML)
            plan['map'].update(
                opendrive_path=str(map_path),
                canonical_opendrive_sha256=canonical_opendrive_sha256(MAP_XML),
            )
            config_path.write_text(yaml.safe_dump(plan))
            load_plan(config_path)

            # Reserved/unassigned junctions, overlapping splits and changed maps fail.
            invalid_plans = [deepcopy(plan) for _ in range(5)]
            for invalid_plan, junction_id in zip(invalid_plans[:3], (26, 87, 999)):
                invalid_plan['scene']['junction_id'] = junction_id
            invalid_plans[3]['partitions']['test'] = [143]
            invalid_plans[4]['map']['canonical_opendrive_sha256'] = '0' * 64
            for invalid_plan in invalid_plans:
                with self.subTest(plan=invalid_plan):
                    config_path.write_text(yaml.safe_dump(invalid_plan))
                    with self.assertRaises(ValueError):
                        load_plan(config_path)

    # Check geometry on the unchanged half-metre BEV grid.
    def test_native_vehicle_footprints_and_axis_direction(self):
        # Recorded bottom footprints from native frames 28655730 / 28655737.
        frame_boxes = [
            [box([7.947049, 2.031858, 2.031858, 7.947049], [.998354, .998354, -.990079, -.990079]),
             box([13.868265, 8.502586, 8.502586, 13.868265], [.900365, .900365, -.900359, -.900359])],
            [box([-2.0971, -5.9029, -5.9029, -2.0971], [.985084, .985084, -.985192, -.985192]),
             box([-4.51183, .462392, .462396, -4.511826], [-5.01973, -5.019652, -2.981287, -2.981365])],
        ]
        for boxes, expected_cells in zip(frame_boxes, (125, 100)):
            mask = build_vehicle_bev(boxes, BEV)
            self.assertEqual(mask.shape, (1, 1, 200, 200))
            self.assertEqual(mask.dtype, np.uint8)
            self.assertEqual(int(mask.sum()), expected_cells)

        # Positive forward/right coordinates must move up/right in the raster.
        ahead_right_box = box([10.25, 9.75, 9.75, 10.25], [3.25, 3.25, 2.75, 2.75])
        ahead_right = build_vehicle_bev([ahead_right_box], BEV)
        self.assertEqual(ahead_right[0, 0, 80, 106], 1)
        self.assertEqual(ahead_right[0, 0, 120, 94], 0)

        boundary_box = box([50.25, 49.75, 49.75, 50.25], [.25, .25, -.25, -.25])
        clipped = build_vehicle_bev([boundary_box], BEV)
        self.assertGreater(int(clipped[0, 0, 0].sum()), 0)

    def test_thin_paint_retains_dashes_and_unknown_coverage(self):
        lane, valid, evidence = build_lane_bev(teacher(), np.eye(4), BEV)
        self.assertEqual(lane.dtype, np.uint8)
        self.assertEqual(valid.dtype, np.bool_)
        self.assertEqual(lane.shape, (1, 1, 200, 200))
        self.assertGreater(int(lane.sum()), 0)
        self.assertEqual(lane[0, 0, 82, 100], 1)
        self.assertEqual(lane[0, 0, 86, 100], 0)  # The known physical dash gap.
        self.assertTrue(evidence['visual_review_required'])
        self.assertNotIn(evidence['status'], ('passed', 'verified', 'complete'))

        # A smaller image cannot establish ground truth outside its coverage.
        _, partial_validity, partial_evidence = build_lane_bev(teacher(200), np.eye(4), BEV)
        self.assertGreater(int(partial_validity.sum()), 0)
        self.assertLess(int(partial_validity.sum()), partial_validity.size)
        self.assertLess(partial_evidence['coverage_fraction'], 1.)

        # Semantic paint without usable depth must remain unknown, not background.
        invalid_depth_teacher = teacher()
        invalid_depth_teacher['depth_m'][:] = np.nan
        unknown_lane, unknown_validity, evidence = build_lane_bev(invalid_depth_teacher, np.eye(4), BEV)
        self.assertFalse(unknown_validity.any())
        self.assertEqual(int(unknown_lane.sum()), 0)
        self.assertGreater(evidence['source_paint_pixels'], 0)
        self.assertEqual(evidence['status'], 'requires_visual_review')

    def test_teacher_pose_depth_and_frame_errors_are_rejected(self):
        invalid_fields = (
            ('semantic_frame', 6),
            ('sensor_to_world', np.zeros((4, 4))),
            ('intrinsics', np.zeros((3, 3))),
            ('depth_convention', 'unknown'),
        )
        for field, value in invalid_fields:
            with self.subTest(field=field):
                invalid_teacher = teacher(200)
                invalid_teacher[field] = value
                with self.assertRaises(ValueError):
                    build_lane_bev(invalid_teacher, np.eye(4), BEV)

    def test_half_meter_motion_and_rotated_ego_use_current_calibration(self):
        original_lane, _, _ = build_lane_bev(teacher(), np.eye(4), BEV)
        translated_ego = np.eye(4)
        translated_ego[0, 3] = .5
        shifted_lane, _, _ = build_lane_bev(teacher(), translated_ego, BEV)
        np.testing.assert_array_equal(shifted_lane, np.roll(original_lane, 1, axis=2))

        rotated_ego = np.eye(4)
        rotated_ego[:2, :2] = [[0., -1.], [1., 0.]]
        rotated_lane, _, _ = build_lane_bev(teacher(), rotated_ego, BEV)
        rows, columns = np.nonzero(rotated_lane[0, 0])
        self.assertLess(abs(float(rows.mean()) - 100.), 1.)
        self.assertLess(float(columns.mean()), 90.)

        # A proper camera rotation is allowed; a reflection is not.
        inputs, targets, metadata = sample()
        inputs['extrinsics'][0, 0] = rotated_ego.astype(np.float32)
        validate_sample(inputs, targets, metadata)
        inputs['extrinsics'][0, 0, 2, 2] = -1.  # Reflection cannot be a rigid camera rotation.
        with self.assertRaises(ValueError):
            validate_sample(inputs, targets, metadata)

    def test_one_occluded_pixel_cannot_certify_negative_lane_background(self):
        occluded_teacher = teacher()
        # One occluder among sixteen samples makes this negative cell unknown.
        occluded_teacher['depth_m'][399, 399] = 50.
        occluded_teacher['semantic'][399, 399] = 10
        lane, valid, _ = build_lane_bev(occluded_teacher, np.eye(4), BEV)
        self.assertEqual(lane[0, 0, 100, 100], 0)
        self.assertFalse(valid[0, 0, 100, 100])
        self.assertTrue(valid[0, 0, 100, 101])
        # Observed paint still establishes a positive cell beside an occluder.
        occluded_teacher['depth_m'][327, 399] = 50.
        occluded_teacher['semantic'][327, 399] = 10
        lane, valid, _ = build_lane_bev(occluded_teacher, np.eye(4), BEV)
        self.assertEqual(lane[0, 0, 82, 100], 1)
        self.assertTrue(valid[0, 0, 82, 100])

    # Keep governing-signal identity independent of camera visibility.
    def test_signal_association_is_lane_based_and_not_visibility_based(self):
        approach = dict(road_id=1, section_id=0, lane_id=-1, s_m=10.)
        stop_waypoint = dict(road_id=1, section_id=0, lane_id=-1, s_m=20.)
        light = dict(
            id=7, opendrive_id='head_7',
            stop_waypoints=[stop_waypoint], affected_waypoints=[stop_waypoint],
        )
        unrelated_waypoint = dict(stop_waypoint, road_id=2)
        unrelated_light = dict(
            light, id=8,
            stop_waypoints=[unrelated_waypoint], affected_waypoints=[unrelated_waypoint],
        )
        self.assertEqual(resolve_governing_signal(approach, [unrelated_light, light])['id'], 7)
        hidden_light = dict(light, visible=False)
        self.assertEqual(resolve_governing_signal(approach, [hidden_light])['id'], 7)

        # Ambiguous controllers and stops already passed must be rejected.
        with self.assertRaises(ValueError):
            resolve_governing_signal(approach, [light, dict(light, id=9)])
        with self.assertRaises(ValueError):
            resolve_governing_signal(dict(approach, s_m=30.), [light])

        # Positive OpenDRIVE lane IDs drive toward decreasing s.
        positive_lane_waypoint = dict(stop_waypoint, lane_id=1)
        positive_lane_light = dict(
            light, stop_waypoints=[positive_lane_waypoint],
            affected_waypoints=[positive_lane_waypoint],
        )
        positive_lane_approach = dict(approach, lane_id=1, s_m=30.)
        self.assertEqual(resolve_governing_signal(positive_lane_approach, [positive_lane_light])['id'], 7)

    def test_signal_box_visibility_uses_projected_extent_and_camera_pose(self):
        head_vertices = np.array([
            [x, y, z]
            for x in (9., 11.) for y in (-.3, .3) for z in (2.5, 3.5)
        ])
        intrinsics = sample()[0]['intrinsics'][0, 0]
        forward_camera = np.array([
            [0., -1., 0., 0.],
            [0., 0., -1., 1.5],
            [1., 0., 0., 0.],
            [0., 0., 0., 1.],
        ])
        rear_camera = forward_camera.copy()
        rear_camera[0, 1] = 1.
        rear_camera[2, 0] = -1.
        visible = signal_visibility(head_vertices, intrinsics, forward_camera, np.eye(4), 400, 224)
        self.assertTrue(visible['in_fov'])
        self.assertFalse(visible['occlusion_checked'])
        rear_view = signal_visibility(head_vertices, intrinsics, rear_camera, np.eye(4), 400, 224)
        self.assertFalse(rear_view['in_fov'])

        # Projected box edges may cross the image even when every corner is outside.
        large_vertices = np.array([
            [x, y, z]
            for x in (9., 11.) for y in (-20., 20.) for z in (-20., 20.)
        ])
        large_view = signal_visibility(large_vertices, intrinsics, forward_camera, np.eye(4), 400, 224)
        hull = np.asarray(large_view['heads'][0]['projected_hull_pixels'])
        corners_outside = (
            (hull[:, 0] < 0) | (hull[:, 0] > 400)
            | (hull[:, 1] < 0) | (hull[:, 1] > 224)
        )
        self.assertTrue(corners_outside.all())
        self.assertTrue(large_view['in_fov'])
        self.assertGreater(large_view['heads'][0]['image_overlap_area_pixels'], 0)

    # Validate array contracts without constructing a perception model.
    def test_prediction_inputs_exclude_ground_truth_and_bad_arrays(self):
        validate_sample(*sample())
        for key in ('vehicle_bev', 'lane_bev', 'signal_state', 'actor_id', 'teacher', 'depth', 'route'):
            with self.subTest(key=key):
                inputs, targets, metadata = sample()
                inputs[key] = np.array([1])
                with self.assertRaises(ValueError):
                    validate_sample(inputs, targets, metadata)

        invalid_inputs = (
            ('image', np.zeros((1, 1, 3, 224, 400), np.float64)),
            ('image', np.full((1, 1, 3, 224, 400), -1., np.float32)),
            ('extrinsics', np.zeros((1, 1, 4, 4), np.float32)),
        )
        for key, value in invalid_inputs:
            with self.subTest(key=key):
                inputs, targets, metadata = sample()
                inputs[key] = value
                with self.assertRaises(ValueError):
                    validate_sample(inputs, targets, metadata)

        invalid_targets = (
            ('vehicle_bev', np.full((1, 1, 200, 200), 2, np.uint8)),
            ('lane_bev', np.zeros((1, 1, 200, 200), np.float32)),
            ('signal_state', np.array([3], np.int64)),
        )
        for key, value in invalid_targets:
            with self.subTest(target=key):
                inputs, targets, metadata = sample()
                targets[key] = value
                with self.assertRaises(ValueError):
                    validate_sample(inputs, targets, metadata)

        # Unknown cells cannot silently become positive lane supervision.
        inputs, targets, metadata = sample()
        targets['lane_valid'][:] = False
        targets['lane_bev'][0, 0, 1, 1] = 1
        with self.assertRaises(ValueError):
            validate_sample(inputs, targets, metadata)

    def test_label_frames_and_camera_independent_signal_eligibility(self):
        inputs, targets, metadata = sample()
        metadata['signal_visible'] = False
        validate_sample(inputs, targets, metadata)
        for field in ('image_frame', 'snapshot_frame', 'label_frame', 'signal_frame'):
            with self.subTest(field=field):
                mismatched_frame = dict(metadata, **{field: 11})
                with self.assertRaises(ValueError):
                    validate_sample(inputs, targets, mismatched_frame)

        invalid_metadata = (
            dict(metadata, lane_source_frame=11),
            dict(metadata, lane_status='verified'),
        )
        for changed_metadata in invalid_metadata:
            with self.assertRaises(ValueError):
                validate_sample(inputs, targets, changed_metadata)

        # A missing class is valid only when the governing signal is ineligible.
        targets['signal_state'][0] = -1
        with self.assertRaises(ValueError):
            validate_sample(inputs, targets, metadata)
        targets['signal_eligible'][0] = False
        validate_sample(inputs, targets, metadata)

    def test_three_state_bundle_holds_geometry_but_not_rendered_pixels(self):
        from collect_labels import validate_matched_cases, validate_out_of_view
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

    # Exercise the real collector's failure cleanup with disconnected fake actors.
    def test_collection_failure_cleans_sensor_and_restores_original_state(self):
        import collect_labels as collector
        from src import sim_nuscenes as simulator

        project_root = Path(__file__).resolve().parents[1]
        plan_path = project_root / 'av_rig_design/configs/multitask_labels.yaml'
        plan = yaml.safe_load(plan_path.read_text())
        plan['map']['canonical_opendrive_sha256'] = canonical_opendrive_sha256(MAP_XML)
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

        # Test successful restore, an ignored state setter, and an exhausted deadline.
        for mode in ('confirmed', 'unconfirmed', 'deadline'):
            with self.subTest(restoration=mode):
                setter_works = mode != 'unconfirmed'
                light_state.update(value='Green', frozen=False)
                if setter_works:
                    light.set_state.side_effect = set_light_state
                else:
                    light.set_state.side_effect = lambda value: None
                teacher_sensor.stop.reset_mock()
                world.tick.reset_mock()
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
                    with self.assertRaises(RuntimeError) as caught:
                        collector.collect(plan, directory, client=client)
                    self.assertIs(caught.exception, capture_failure)
                    manifest = yaml.safe_load((Path(directory) / 'manifest.json').read_text())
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


if __name__ == '__main__':
    unittest.main()
