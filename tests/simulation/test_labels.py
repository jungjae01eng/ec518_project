"""Offline geometry, paint and governing-signal semantics."""

import unittest
import numpy as np
from tests.fixtures.geometry import BEV, box, sample, teacher
from av_rig_design.simulation.labels import (
    build_lane_bev,
    build_vehicle_bev,
    dataset_signal_visibility,
    canonical_opendrive_sha256,
    lane_boundary_uncertainty,
    resolve_dataset_signal,
    static_vehicle_boxes_to_ego,
    lane_coverage,
    candidate_lane_negative_roi,
    resolve_governing_signal,
    signal_visibility,
)


class MultitaskLabelsTest(unittest.TestCase):
    def test_opendrive_identity_ignores_xml_serialization(self):
        first = '<OpenDRIVE><road id="1" length="10"/></OpenDRIVE>'
        second = '<OpenDRIVE>\n <road length="10" id="1"></road>\n</OpenDRIVE>'
        self.assertEqual(canonical_opendrive_sha256(first), canonical_opendrive_sha256(second))
        changed_map = first.replace('10', '11')
        self.assertNotEqual(canonical_opendrive_sha256(first), canonical_opendrive_sha256(changed_map))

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


class MulticameraDatasetGeometryTest(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
