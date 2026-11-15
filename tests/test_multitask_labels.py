"""Offline label contracts and geometry; no simulator/model construction."""

from copy import deepcopy
import json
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
    dataset_signal_visibility,
    canonical_opendrive_sha256,
    load_plan,
    load_dataset_plan,
    lane_boundary_uncertainty,
    resolve_dataset_signal,
    static_vehicle_boxes_to_ego,
    lane_coverage,
    candidate_lane_negative_roi,
    resolve_governing_signal,
    signal_visibility,
    validate_sample,
    validate_dataset_sample,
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


class MulticameraDatasetGeometryTest(unittest.TestCase):
    """New bulk-data contracts preserve the earlier fixed-camera pilot."""

    @staticmethod
    def path_point(road, x, distance):
        return dict(road_id=road, section_id=0, lane_id=1, s_m=100-x,
                    x=x, y=0., z=0., distance_m=distance)

    def test_topology_signal_association_crosses_roads_without_lane_sign_assumptions(self):
        path = [self.path_point(19, 0., 0.), self.path_point(20, 10., 10.),
                self.path_point(20, 30., 30.)]
        lights = [dict(id=17, stop_waypoints=[self.path_point(20, 10., 0.)]),
                  dict(id=18, stop_waypoints=[self.path_point(20, 30., 0.)])]
        result = resolve_dataset_signal(path, lights, path_complete=True, inventory_complete=True)
        self.assertEqual(result['status'], 'unique')
        self.assertEqual(result['signal_id'], 17)
        self.assertEqual(result['stop_distance_m'], 10.)
        # A second actor at that stop is ambiguous even if its group is shared.
        lights.append(dict(id=19, stop_waypoints=[self.path_point(20, 10., 0.)]))
        self.assertEqual(resolve_dataset_signal(path, lights, path_complete=True,
                         inventory_complete=True)['status'], 'ambiguous')

    def test_incomplete_topology_is_unknown_and_affected_lanes_are_not_stops(self):
        path = [self.path_point(19, 0., 0.)]
        self.assertEqual(resolve_dataset_signal(path, [])['status'], 'unresolved')
        self.assertEqual(resolve_dataset_signal(path, [], path_complete=True,
                         inventory_complete=True)['status'], 'absent')
        light = dict(id=1, affected_waypoints=path, stop_waypoints=[])
        self.assertEqual(resolve_dataset_signal(path, [light], path_complete=True,
                         inventory_complete=True)['status'], 'unresolved')
        with self.assertRaises(ValueError):
            resolve_dataset_signal([self.path_point(19, 1., 2.), self.path_point(19, 2., 1.)],
                                   [], path_complete=True, inventory_complete=True)

    def test_unreviewed_lane_negatives_remain_unknown_but_observed_paint_survives(self):
        annotation = teacher()
        original_lane, _, _ = build_lane_bev(annotation, np.eye(4), BEV)
        annotation['lane_negative_valid'] = np.zeros((200, 200), bool)
        lane, valid, evidence = build_lane_bev(annotation, np.eye(4), BEV)
        np.testing.assert_array_equal(lane, original_lane)
        np.testing.assert_array_equal(valid, lane.astype(bool))
        self.assertEqual(evidence['fully_observed_negative_cells'], 0)
        # Map boundary lines create uncertainty, never a substitute paint target.
        uncertain = lane_boundary_uncertainty([[[5., 2., 0.], [10., 2., 0.]]], np.eye(4))
        self.assertTrue(uncertain[80, 104])
        self.assertFalse(uncertain[100, 100])
        self.assertEqual(uncertain.dtype, bool)
        annotation['lane_negative_valid'] = ~uncertain
        _, reviewed_validity, _ = build_lane_bev(annotation, np.eye(4), BEV)
        self.assertFalse(reviewed_validity[0, 0, 80, 104])

    def test_static_world_boxes_reorder_lower_face_and_do_not_double_transform(self):
        # Native vertices interleave lower/upper faces. The map box is already
        # translated/rotated in world coordinates; the object's pose is not reapplied.
        local = np.array([[x, y, z] for x in (-2., 2.) for y in (-1., 1.) for z in (-.5, .5)])
        angle = np.radians(30.)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                             [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        world = local @ rotation.T + [10., 3., 1.]
        ego = np.eye(4)
        ego[:3, 3] = [1., 2., 0.]
        converted = static_vehicle_boxes_to_ego(world[None], ego)
        np.testing.assert_allclose(converted[0, 2, :4], .5)
        np.testing.assert_allclose(converted[0, :3].mean(axis=1), [9., 1., 1.])
        correct = build_vehicle_bev(converted, BEV)
        raw = np.column_stack([world, np.ones(8)]).T[None]
        self.assertGreater(int(correct.sum()), 3 * int(build_vehicle_bev(raw, BEV).sum()))
        empty = static_vehicle_boxes_to_ego(np.empty((0, 8, 3)), ego)
        self.assertEqual(empty.shape, (0, 4, 8))
        # A tilted box's lower LOCAL face is not its four lowest WORLD points.
        pitch = np.radians(30.)
        tilted_rotation = np.array([[np.cos(pitch), 0., np.sin(pitch)], [0., 1., 0.],
                                    [-np.sin(pitch), 0., np.cos(pitch)]])
        tilted_world = local @ tilted_rotation.T + [10., 3., 1.]
        tilted = static_vehicle_boxes_to_ego(tilted_world[None], np.eye(4))
        recovered_local = (tilted[0, :3].T - [10., 3., 1.]) @ tilted_rotation
        np.testing.assert_allclose(recovered_local[:4, 2], -.5)
        broken = world.copy()
        broken[0, 0] = np.nan
        with self.assertRaises(ValueError):
            static_vehicle_boxes_to_ego(broken[None], ego)

    def test_lane_coverage_requires_substantial_distributed_known_negatives(self):
        lane, valid = np.zeros((1, 200, 200), np.uint8), np.ones((1, 200, 200), bool)
        self.assertTrue(lane_coverage(lane, valid)['passes'])
        valid[:] = False
        valid[0, 100, 100] = True
        self.assertFalse(lane_coverage(lane, valid)['passes'])
        # Sufficient cell counts concentrated in one negative tile still fail.
        valid[0, :50, :50] = True
        valid[0, 100:150, 100:150] = True
        lane[0, 100:150, 100:150] = 1
        coverage = lane_coverage(lane, valid)
        self.assertGreaterEqual(coverage['negative_cells'], 2000)
        self.assertGreaterEqual(coverage['total_valid_cells'], 4000)
        self.assertEqual(coverage['qualifying_tiles'], 1)
        self.assertFalse(coverage['passes'])

    def test_negative_roi_is_only_a_candidate_and_does_not_change_raw_depth(self):
        annotation = teacher(200)
        annotation['road_tag'] = 1
        original_depth = annotation['depth_m'].copy()
        candidate, evidence = candidate_lane_negative_roi(annotation, np.eye(4), BEV)
        self.assertTrue(evidence['visual_review_required'])
        self.assertEqual(evidence['status'], 'candidate_requires_rendered_review')
        self.assertGreater(int(candidate.sum()), 0)
        self.assertLess(int(candidate.sum()), evidence['unrestricted_geometric_valid_cells'])
        np.testing.assert_array_equal(annotation['depth_m'], original_depth)
        annotation['depth_m'][:] = np.nan
        unknown, unknown_evidence = candidate_lane_negative_roi(annotation, np.eye(4), BEV)
        self.assertFalse(unknown.any())
        self.assertFalse(unknown_evidence['coverage']['passes'])

    def test_combined_vehicle_scope_retains_static_component_provenance(self):
        arrays = self.dataset_sample(1)
        raw = np.array([[[x, y, z] for x in (9., 11.) for y in (2., 4.) for z in (0., 2.)]])
        static = static_vehicle_boxes_to_ego(raw, arrays['ego_world_pose_carla'])
        metadata = json.loads(arrays['metadata_json'])
        metadata.update(vehicle_label_scope='npc_and_static_vehicle_components_excluding_ego',
            static_vehicle_components=[dict(id=13801854858346203118, name='reviewed static car', semantic_type='Car')])
        arrays.update(npc_vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
            static_vehicle_boxes_world_carla=raw, static_vehicle_boxes_ego_carla=static,
            vehicle_boxes_ego_carla=static, bev=build_vehicle_bev(static, BEV)[0],
            metadata_json=json.dumps(metadata))
        self.assertEqual(arrays['bev'][0, 80, 106], 1)
        validate_dataset_sample(arrays)
        altered = deepcopy(arrays)
        altered['static_vehicle_boxes_ego_carla'][0, 0, 0] += .2
        with self.assertRaises(ValueError):
            validate_dataset_sample(altered)
        altered = deepcopy(arrays)
        altered['vehicle_boxes_ego_carla'] = np.empty((0, 4, 8))
        altered['bev'][:] = 0
        with self.assertRaises(ValueError):
            validate_dataset_sample(altered)

    @staticmethod
    def dataset_sample(count):
        optical_from_carla = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                                      [1., 0., 0., 0.], [0., 0., 0., 1.]])
        extrinsics = optical_from_carla @ np.diag([1., -1., 1., 1.])
        intrinsic = np.array([[200., 0., 200.], [0., 200., 112.], [0., 0., 1.]], np.float32)
        meta = dict(label_frame=10, signal_frame=10, signal_association=dict(status='unique'),
                    signal_presence=True, signal_presence_valid=True,
                    signal_visibility=[dict(in_fov=False, occlusion_checked=False, visible=None)
                                       for _ in range(count)])
        return dict(image=np.zeros((count, 3, 224, 400), np.uint8),
                    intrinsics=np.repeat(intrinsic[None], count, axis=0),
                    extrinsics=np.repeat(extrinsics.astype(np.float32)[None], count, axis=0),
                    camera_world_poses_carla=np.repeat(np.eye(4)[None], count, axis=0),
                    camera_ego_poses_carla=np.repeat(np.eye(4)[None], count, axis=0),
                    ego_world_pose_carla=np.eye(4), rgb_frame_ids=np.full(count, 10, np.int64),
                    snapshot_frame=np.int64(10), rig_configuration=np.tile([0., 0., 1.5, 0., 0., 90.], (count, 1)),
                    bev=np.zeros((1, 200, 200), np.uint8),
                    vehicle_boxes_ego_carla=np.zeros((0, 4, 8)),
                    lane_bev=np.zeros((1, 200, 200), np.uint8), lane_valid=np.zeros((1, 200, 200), bool),
                    signal_state=np.int64(0), signal_eligible=np.bool_(True), metadata_json=json.dumps(meta),
                    teacher_frame=np.int64(10), teacher_semantic_ids=np.zeros((2, 2), np.uint8),
                    teacher_depth_m=np.ones((2, 2), np.float32), teacher_intrinsics=intrinsic.copy(),
                    teacher_negative_valid=np.zeros((200, 200), bool),
                    teacher_sensor_to_world=np.eye(4))

    def test_one_two_six_camera_samples_keep_invisible_governing_signals_eligible(self):
        for count in (1, 2, 6):
            with self.subTest(cameras=count):
                self.assertEqual(validate_dataset_sample(self.dataset_sample(count)), count)

    def test_bulk_sample_rejects_stale_calibration_frames_and_false_visibility(self):
        original = self.dataset_sample(2)
        changed = deepcopy(original)
        changed['rgb_frame_ids'][1] = 9
        with self.assertRaises(ValueError):
            validate_dataset_sample(changed)
        changed = deepcopy(original)
        changed['extrinsics'][1, 0, 3] = .5
        with self.assertRaises(ValueError):
            validate_dataset_sample(changed)
        changed = deepcopy(original)
        changed['intrinsics'][1, 0, 0] += 10.
        with self.assertRaises(ValueError):
            validate_dataset_sample(changed)
        changed = deepcopy(original)
        changed['teacher_frame'] = np.int64(9)
        with self.assertRaises(ValueError):
            validate_dataset_sample(changed)
        changed = deepcopy(original)
        changed['teacher_depth_m'][0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_dataset_sample(changed)
        changed = deepcopy(original)
        changed['lane_valid'][0, 100, 100] = True
        with self.assertRaises(ValueError):
            validate_dataset_sample(changed)
        changed = deepcopy(original)
        meta = json.loads(changed['metadata_json'])
        meta['signal_visibility'][0]['visible'] = True
        changed['metadata_json'] = json.dumps(meta)
        with self.assertRaises(ValueError):
            validate_dataset_sample(changed)

    def test_confirmed_absent_is_masked_and_ambiguity_is_not_absence(self):
        arrays = self.dataset_sample(1)
        meta = json.loads(arrays['metadata_json'])
        meta.update(signal_association=dict(status='absent'), signal_presence=False, signal_presence_valid=True)
        arrays.update(signal_state=np.int64(-1), signal_eligible=np.bool_(False), metadata_json=json.dumps(meta))
        validate_dataset_sample(arrays)
        meta['signal_association']['status'] = 'ambiguous'
        arrays['metadata_json'] = json.dumps(meta)
        with self.assertRaises(ValueError):
            validate_dataset_sample(arrays)
        meta.update(signal_presence=None, signal_presence_valid=False)
        arrays['metadata_json'] = json.dumps(meta)
        validate_dataset_sample(arrays)

    def test_dataset_plan_keeps_distinct_maps_and_original_camera_bounds(self):
        path = Path(__file__).resolve().parents[1] / 'av_rig_design/configs/multitask_dataset.yaml'
        plan = load_dataset_plan(path)
        with tempfile.TemporaryDirectory() as directory:
            invalid = deepcopy(plan)
            invalid['splits']['val']['map_name'] = invalid['splits']['train']['map_name']
            tmp = Path(directory) / 'plan.yaml'
            tmp.write_text(yaml.safe_dump(invalid))
            with self.assertRaises(ValueError):
                load_dataset_plan(tmp)
            invalid = deepcopy(plan)
            invalid['camera']['bounds']['fov'][0] = 20.
            tmp.write_text(yaml.safe_dump(invalid))
            with self.assertRaises(ValueError):
                load_dataset_plan(tmp)
            invalid = deepcopy(plan)
            invalid['scene']['unique_signal_fraction'] = .5
            tmp.write_text(yaml.safe_dump(invalid))
            with self.assertRaises(ValueError):
                load_dataset_plan(tmp)
            invalid_scope = deepcopy(plan)
            invalid_scope['vehicle_label_scope'] = 'npc_only'
            invalid_types = deepcopy(plan)
            invalid_types['static_vehicle_classes'].remove('Train')
            invalid_quality = deepcopy(plan)
            invalid_quality['lane_quality']['min_negative_cells'] = 1
            for invalid in (invalid_scope, invalid_types, invalid_quality):
                tmp.write_text(yaml.safe_dump(invalid))
                with self.assertRaises(ValueError):
                    load_dataset_plan(tmp)

    def test_signal_visibility_uses_governing_head_semantics_and_depth(self):
        # Camera is two metres above the road; the governing head is ten metres ahead.
        relative_pose = np.eye(4)
        relative_pose[2, 3] = 2.
        optical_from_carla = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                                      [1., 0., 0., 0.], [0., 0., 0., 1.]])
        extrinsics = optical_from_carla @ np.linalg.inv(relative_pose) @ np.diag([1., -1., 1., 1.])
        intrinsic = np.array([[40., 0., 20.], [0., 40., 20.], [0., 0., 1.]])
        head = np.array([[x, y, z] for x in (9.5, 10.5) for y in (-1., 1.) for z in (1., 3.)])
        semantic = np.zeros((40, 40), np.uint8)
        semantic[20, 20] = 7

        def measured(boxes, depth, semantics=semantic, **kwargs):
            return dataset_signal_visibility(boxes, intrinsic, extrinsics, np.eye(4),
                                             semantics, depth, 7, **kwargs)

        result = measured([head], np.full((40, 40), 9.5, np.float32))
        self.assertTrue(result['visible'])
        self.assertTrue(result['visibility_valid'])
        self.assertEqual(result['matched_semantic_depth_pixels'], 1)
        # Another light farther down the same image ray is not the governing head.
        unmatched = measured([head], np.full((40, 40), 30., np.float32))
        self.assertIsNone(unmatched['visible'])
        self.assertFalse(unmatched['visibility_valid'])
        offscreen = measured([head + [0., 100., 0.]], np.full((40, 40), 30., np.float32))
        self.assertFalse(offscreen['visible'])
        self.assertEqual(offscreen['reason'], 'all_governing_heads_outside_image')
        foreground = measured([head], np.full((40, 40), 5., np.float32), np.zeros_like(semantic))
        self.assertFalse(foreground['visible'])
        self.assertEqual(foreground['reason'], 'all_in_frame_head_rays_occluded')
        self.assertIsNone(measured([], np.ones((40, 40), np.float32))['visible'])
        absent = measured([], np.ones((40, 40), np.float32), signal_present=False)
        self.assertIsNone(absent['visible'])
        self.assertEqual(absent['reason'], 'no_governing_signal')


class DatasetFrameObserverTests(unittest.TestCase):
    def test_optional_observer_does_not_query_or_change_the_world(self):
        from collect_labels import observe_dataset_frame
        world = Mock()
        self.assertIsNone(observe_dataset_frame(world, Mock(frame=10), None))
        world.get_snapshot.assert_not_called()
        world.tick.assert_not_called()

    def test_observer_evidence_is_stamped_at_the_current_capture_frame(self):
        from collect_labels import observe_dataset_frame
        world, snapshot = Mock(), Mock(frame=10)
        world.get_snapshot.return_value = snapshot
        observer = Mock(return_value=dict(ambient_lights=[dict(opendrive_id='1', state='Red')]))
        result = observe_dataset_frame(world, snapshot, observer)
        self.assertEqual(result['frame'], 10)
        observer.assert_called_once_with(world, snapshot)
        world.tick.assert_not_called()

    def test_observer_rejects_world_advancement_and_wrong_frame_evidence(self):
        from collect_labels import observe_dataset_frame
        world, snapshot = Mock(), Mock(frame=10)
        world.get_snapshot.side_effect = [snapshot, Mock(frame=11)]
        with self.assertRaisesRegex(RuntimeError, 'advanced during'):
            observe_dataset_frame(world, snapshot, lambda *_: {})
        world.get_snapshot.side_effect = None
        world.get_snapshot.return_value = snapshot
        with self.assertRaisesRegex(ValueError, 'different frame'):
            observe_dataset_frame(world, snapshot, lambda *_: dict(frame=9))


class DatasetLightRestorationTests(unittest.TestCase):
    """RPC commands can arrive after the first synchronous snapshot."""

    def test_original_states_are_set_once_and_confirmed_on_second_tick(self):
        from collect_labels import _restore_dataset_light_states
        light = Mock(id=119)
        light.get_opendrive_id.return_value = '1631'
        light.get_state.side_effect = ['Green', 'Red']
        light.is_frozen.return_value = True
        world = Mock()
        world.tick.side_effect = [101, 102]
        observations = []
        with patch('collect_labels.monotonic', return_value=0.):
            _restore_dataset_light_states(world, [(light, 'Red', False)], 1., observations)
        light.set_state.assert_called_once_with('Red')
        self.assertEqual(world.tick.call_count, 2)
        self.assertEqual([item['frame'] for item in observations], [101, 102])
        self.assertEqual(observations[0]['mismatched_actor_ids'], [119])
        self.assertEqual(observations[1]['mismatched_actor_ids'], [])
        self.assertEqual(observations[0]['lights'][0]['opendrive_id'], '1631')

    def test_persistent_light_mismatch_fails_after_three_ticks(self):
        from collect_labels import _restore_dataset_light_states
        light = Mock(id=119)
        light.get_opendrive_id.return_value = '1631'
        light.get_state.return_value = 'Green'
        light.is_frozen.return_value = True
        world = Mock()
        world.tick.side_effect = [101, 102, 103]
        observations = []
        with patch('collect_labels.monotonic', return_value=0.):
            with self.assertRaises(RuntimeError):
                _restore_dataset_light_states(world, [(light, 'Red', False)], 1., observations)
        light.set_state.assert_called_once_with('Red')
        self.assertEqual(world.tick.call_count, 3)
        self.assertEqual(len(observations), 3)
        self.assertTrue(all(item['mismatched_actor_ids'] == [119] for item in observations))

    def test_light_confirmation_stops_at_deadline(self):
        from collect_labels import _restore_dataset_light_states
        light = Mock(id=119)
        world = Mock()
        with patch('collect_labels.monotonic', return_value=2.):
            with self.assertRaises(TimeoutError):
                _restore_dataset_light_states(world, [(light, 'Red', False)], 1., [])
        light.set_state.assert_called_once_with('Red')
        world.tick.assert_not_called()

    def test_freeze_confirmation_waits_passively_for_fresh_snapshot(self):
        from collect_labels import _confirm_dataset_light_freeze_flags
        light = Mock(id=119)
        light.is_frozen.side_effect = [True, False]
        world = Mock()
        world.get_snapshot.side_effect = [SimpleNamespace(frame=101), SimpleNamespace(frame=102)]
        observations = []
        with patch('collect_labels.monotonic', return_value=0.):
            _confirm_dataset_light_freeze_flags(world, [(light, 'Red', False)], 1., observations)
        world.wait_for_tick.assert_called_once_with(1.)
        world.tick.assert_not_called()
        light.freeze.assert_not_called()
        self.assertEqual([item['frame'] for item in observations], [101, 102])

    def test_persistent_freeze_flag_mismatch_fails_at_deadline(self):
        from collect_labels import _confirm_dataset_light_freeze_flags
        light = Mock(id=119)
        light.is_frozen.return_value = True
        world = Mock()
        world.get_snapshot.side_effect = [SimpleNamespace(frame=101), SimpleNamespace(frame=102)]
        observations = []
        with patch('collect_labels.monotonic', side_effect=[0., 2.]):
            with self.assertRaises(TimeoutError):
                _confirm_dataset_light_freeze_flags(world, [(light, 'Red', False)], 1., observations)
        world.wait_for_tick.assert_called_once_with(1.)
        world.tick.assert_not_called()
        self.assertEqual(len(observations), 2)


if __name__ == '__main__':
    unittest.main()
