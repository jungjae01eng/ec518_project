"""Passive auxiliary annotations and independently specified physical directions."""

import copy
import pickle
import unittest

import numpy as np

from av_rig_design.data_collection.diser_annotations import (
    annotate_observation,
    strict_lane_from_teacher,
    corrected_vehicle_bev,
    released_vehicle_bev,
    released_vehicle_reference,
    validate_camera_geometry,
)


def observation():
    K = np.array([[200., 0., 200.], [0., 200., 112.], [0., 0., 1.]])
    # Independently written ego-RH -> forward optical axes.
    E = np.array([[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
    return dict(frame=7, image=np.zeros((6, 3, 224, 400), np.uint8),
                intrinsics=np.repeat(K[None], 6, axis=0), extrinsics=np.repeat(E[None], 6, axis=0),
                ego_world_pose_carla=np.eye(4), camera_ego_poses_carla=np.repeat(np.eye(4)[None], 6, axis=0),
                camera_fov_degrees=np.full(6, 90.), auxiliary={})


def teacher():
    # A nadir CARLA camera at z=10. Pixel (u=.5,v=.5) sees world (2,1,0).
    pose = np.array([[0., 0., 1., 0.], [0., 1., 0., 0.], [-1., 0., 0., 10.], [0., 0., 0., 1.]])
    return dict(semantic=np.array([[6]], np.uint8), depth_m=np.array([[10.]]),
                intrinsics=np.array([[10., 0., -.5], [0., 10., 2.5], [0., 0., 1.]]),
                sensor_to_world=pose, frame=7, rgb_frame=7, semantic_frame=7, depth_frame=7,
                depth_convention='optical_z', roadline_tag=6)


def ground_teacher(tag=10):
    result = teacher()
    size = 120
    result.update(semantic=np.full((size, size), tag, np.uint8), depth_m=np.full((size, size), 10.),
                  intrinsics=np.array([[80., 0., size / 2], [0., 80., size / 2], [0., 0., 1.]]),
                  roadline_tag=24, road_tag=1, nonpaint_ground_tags={'Sidewalk': 2, 'Terrain': 10})
    return result


def light(identifier=10, x=10., state=0):
    corners = np.array([[x + dx, dy, z] for dx in (-.5, .5) for dy in (-.5, .5) for z in (2., 3.)])
    return dict(id=identifier, state=state, state_frame=7, head_boxes_world_carla=corners[None],
                stop_waypoints=[dict(road_id=1, section_id=0, lane_id=-1, x=10., y=0., z=0.)],
                affected_waypoints=[])


def with_signal(record=None):
    value = observation()
    value['auxiliary'] = dict(ego_path=[dict(road_id=1, section_id=0, lane_id=-1,
                                           x=10., y=0., z=0., distance_m=10.)],
                              path_complete=True, inventory_complete=True,
                              light_records=[light() if record is None else record])
    return value


def footprint(center, yaw_degrees=0):
    # Match CARLA's original bottom-first corner convention, not raster output.
    local = np.array([[2, 1, -1], [-2, 1, -1], [-2, -1, -1], [2, -1, -1],
                      [2, 1, 1], [-2, 1, 1], [-2, -1, 1], [2, -1, 1]], float)
    theta = np.radians(yaw_degrees)
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0],
                         [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    points = local @ rotation.T + center
    return np.vstack([points.T, np.ones(8)])


class DiserAnnotationsTest(unittest.TestCase):
    def test_strict_native_lane_reuses_historical_labels_at_arbitrary_world_poses(self):
        source = ground_teacher()
        source['semantic'][60, 60] = 24
        source['rgb'] = np.zeros((*source['semantic'].shape, 3), np.uint8)
        lane, valid, evidence = strict_lane_from_teacher(source, np.eye(4), 7)
        old = observation()
        old['auxiliary']['teacher'] = source
        expected, _ = annotate_observation(old)
        np.testing.assert_array_equal(lane, expected['lane_bev'])
        np.testing.assert_array_equal(valid, expected['lane_valid'])
        self.assertGreater(evidence['known_negative_cells'], 0)
        self.assertGreater(evidence['unknown_cells'], 0)
        # Different global road locations and headings preserve local geometry.
        for x, y, yaw in ((143., -82., 25.), (-240., 310., -90.), (12., 111., 170.)):
            angle = np.radians(yaw)
            ego = np.array([[np.cos(angle), -np.sin(angle), 0., x],
                            [np.sin(angle), np.cos(angle), 0., y],
                            [0., 0., 1., 5.], [0., 0., 0., 1.]])
            transformed = copy.deepcopy(source)
            transformed['sensor_to_world'] = ego @ source['sensor_to_world']
            actual_lane, actual_valid, _ = strict_lane_from_teacher(transformed, ego, 7)
            np.testing.assert_array_equal(actual_lane, lane)
            np.testing.assert_array_equal(actual_valid, valid)

    def test_strict_native_lane_rejects_capture_errors_and_preserves_unknown(self):
        source = ground_teacher(tag=1)  # Road is unknown, including no paint.
        source['rgb'] = np.zeros((*source['semantic'].shape, 3), np.uint8)
        lane, valid, _ = strict_lane_from_teacher(source, np.eye(4), 7)
        self.assertFalse(lane.any())
        self.assertFalse(valid.any())
        cases = [('depth_frame', 8), ('depth_convention', 'ray_distance'),
                 ('sensor_to_world', np.zeros((4, 4))), ('rgb', np.zeros((1, 1, 3))),
                 ('nonpaint_ground_tags', {'Sidewalk': 1, 'Terrain': 10})]
        for field, value in cases:
            malformed = copy.deepcopy(source)
            malformed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                strict_lane_from_teacher(malformed, np.eye(4), 7)
        missing = copy.deepcopy(source)
        del missing['road_tag']
        with self.assertRaises(ValueError):
            strict_lane_from_teacher(missing, np.eye(4), 7)

    def test_strict_native_lane_independent_of_zero_one_and_six_camera_rigs(self):
        source = ground_teacher()
        source['semantic'][60, 60] = 24
        source['rgb'] = np.zeros((*source['semantic'].shape, 3), np.uint8)
        before = pickle.dumps(source)
        rng = pickle.dumps(np.random.get_state())
        targets = []
        for cameras in (0, 1, 6):
            record = observation()
            record['image'] = record['image'][:cameras]
            record['intrinsics'] = record['intrinsics'][:cameras]
            record['extrinsics'] = record['extrinsics'][:cameras]
            # Only independent teacher + snapshot pose/frame enter annotation.
            targets.append(strict_lane_from_teacher(source, record['ego_world_pose_carla'], record['frame'])[:2])
        for lane, valid in targets[1:]:
            np.testing.assert_array_equal(lane, targets[0][0])
            np.testing.assert_array_equal(valid, targets[0][1])
        self.assertEqual(before, pickle.dumps(source))
        self.assertEqual(rng, pickle.dumps(np.random.get_state()))

    def test_geometry_checks_named_pairing_without_reconstructing_legacy_calibration(self):
        item = observation()
        args = (item['intrinsics'], item['extrinsics'], item['camera_ego_poses_carla'],
                400, 224, item['camera_fov_degrees'])
        validate_camera_geometry(*args)
        for index, replacement in ((0, np.zeros((6, 3, 3))), (1, np.repeat(np.eye(4)[None], 6, axis=0))):
            invalid = list(args)
            invalid[index] = replacement
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_camera_geometry(*invalid)
        shifted = copy.deepcopy(item)
        shifted['camera_ego_poses_carla'][2, 0, 3] = 1.
        with self.assertRaises(ValueError):
            validate_camera_geometry(item['intrinsics'], item['extrinsics'], shifted['camera_ego_poses_carla'],
                                     400, 224, item['camera_fov_degrees'])

    def test_passive_missing_labels_preserve_inputs_and_random_state(self):
        item = observation()
        item['bev'] = corrected_vehicle_bev([footprint([10., 4., 1.])])
        before = copy.deepcopy(item)
        random_before = np.random.get_state()
        arrays, metadata = annotate_observation(item)
        random_after = np.random.get_state()
        for key in before:
            if isinstance(before[key], np.ndarray):
                np.testing.assert_array_equal(item[key], before[key])
        self.assertEqual(item['auxiliary'], {})
        for first, second in zip(random_before, random_after):
            np.testing.assert_equal(first, second)
        self.assertFalse(arrays['lane_valid'].any())
        self.assertEqual(int(arrays['signal_state']), -1)
        self.assertFalse(arrays['signal_eligible'])
        self.assertEqual(metadata['signal']['status'], 'unresolved')

    def test_depth_observed_paint_and_sloped_surface_never_invent_negatives(self):
        item = observation()
        item['auxiliary']['teacher'] = teacher()
        arrays, metadata = annotate_observation(item)
        self.assertEqual(arrays['lane_bev'][0, 96, 102], 1)  # 2 m ahead, 1 m right.
        np.testing.assert_array_equal(arrays['lane_valid'], arrays['lane_bev'].astype(bool))
        self.assertEqual(metadata['lane']['known_negative_cells'], 0)
        # Actual paint at z=2 uses depth 8, not an assumed world z=0 plane.
        item['auxiliary']['teacher']['depth_m'][:] = 8.
        sloped, _ = annotate_observation(item)
        self.assertEqual(sloped['lane_bev'][0, 97, 102], 1)  # x=1.6,y=.8,z=2.
        self.assertEqual(sloped['lane_bev'][0, 96, 102], 0)
        item['auxiliary']['teacher']['semantic'][:] = 7  # Road != observed paint.
        no_paint, _ = annotate_observation(item)
        self.assertFalse(no_paint['lane_valid'].any())

    def test_invalid_or_stale_teacher_masks_only_the_lane_task(self):
        for field, replacement in (('depth_frame', 8), ('depth_convention', 'ray_distance'),
                                   ('sensor_to_world', np.zeros((4, 4)))):
            item = with_signal()
            item['auxiliary']['teacher'] = teacher()
            item['auxiliary']['teacher'][field] = replacement
            arrays, metadata = annotate_observation(item)
            with self.subTest(field=field):
                self.assertFalse(arrays['lane_valid'].any())
                self.assertTrue(arrays['signal_eligible'])
                self.assertEqual(metadata['lane']['status'], 'unavailable')
        item = observation()
        item['auxiliary']['teacher'] = teacher()
        item['auxiliary']['teacher']['depth_m'][:] = np.nan
        arrays, _ = annotate_observation(item)
        self.assertFalse(arrays['lane_valid'].any())

    def test_whole_cell_nonroad_ground_negatives_have_depth_and_pixel_witnesses(self):
        for tag, name in ((2, 'Sidewalk'), (10, 'Terrain')):
            item = observation()
            item['auxiliary']['teacher'] = ground_teacher(tag)
            arrays, metadata = annotate_observation(item)
            with self.subTest(name=name):
                self.assertFalse(arrays['lane_bev'].any())
                self.assertTrue(arrays['lane_valid'][0, 100, 100])
                self.assertGreater(metadata['lane']['known_negative_cells'], 200)
                support = metadata['lane']['ground_negatives']['classes'][name]
                self.assertEqual(support['semantic_id'], tag)
                self.assertGreater(support['witness']['supported_source_pixels'], 8)
                self.assertLess(support['witness']['max_ray_error_m'], 1e-8)
                self.assertGreater(support['whole_cell_supported'], support['retained_negative_cells'])
                self.assertFalse(arrays['lane_valid'][0, 0, 0])

    def test_paint_edges_and_occluded_ground_are_buffered_and_road_stays_unknown(self):
        item = observation()
        source = ground_teacher()
        item['auxiliary']['teacher'] = source
        source['semantic'][60, 60] = 24
        arrays, metadata = annotate_observation(item)
        self.assertEqual(arrays['lane_bev'][0, 100, 100], 1)
        self.assertFalse(arrays['lane_valid'][0, 100, 101])
        self.assertTrue(arrays['lane_valid'][0, 100, 103])
        source['semantic'][60, 60] = 14  # An occluding vehicle.
        source['depth_m'][60, 60] = 5.
        arrays, _ = annotate_observation(item)
        self.assertFalse(arrays['lane_valid'][0, 100, 100])
        self.assertFalse(arrays['lane_valid'][0, 100, 101])
        source['semantic'][:] = 1  # Road is never a certified nonpaint class.
        arrays, _ = annotate_observation(item)
        self.assertFalse(arrays['lane_valid'].any())

    def test_high_or_steep_surfaces_and_missing_ground_ids_are_unknown(self):
        item = observation()
        source = ground_teacher()
        item['auxiliary']['teacher'] = source
        source['depth_m'][:] = 8.  # Horizontal surface at z=2 above ego is not ground.
        arrays, _ = annotate_observation(item)
        self.assertFalse(arrays['lane_valid'].any())
        rows = np.arange(120)[:, None] + .5
        source['depth_m'][:] = 10 / (1 - .5 * (rows - 60) / 80)  # z=.5*x, slope > 10 degrees.
        arrays, _ = annotate_observation(item)
        self.assertFalse(arrays['lane_valid'].any())
        source['depth_m'][:] = 10.
        source.pop('nonpaint_ground_tags')
        arrays, metadata = annotate_observation(item)
        self.assertFalse(arrays['lane_valid'].any())
        self.assertEqual(metadata['lane']['ground_negatives']['missing_classes'], ['Sidewalk', 'Terrain'])

    def test_invalid_ground_class_cannot_erase_a_valid_paint_observation(self):
        item = observation()
        source = ground_teacher()
        source['semantic'][60, 60] = 24
        source['nonpaint_ground_tags']['Sidewalk'] = source['road_tag']
        item['auxiliary']['teacher'] = source
        arrays, metadata = annotate_observation(item)
        self.assertEqual(arrays['lane_bev'][0, 100, 100], 1)
        self.assertEqual(int(arrays['lane_valid'].sum()), 1)
        self.assertEqual(metadata['lane']['ground_negatives']['reason'], 'invalid_ground_evidence')

    def test_observed_road_at_another_height_vetoes_the_collapsed_negative_column(self):
        item = observation()
        source = ground_teacher()
        item['auxiliary']['teacher'] = source
        # The remote ray is outside this cell's upper-ground image footprint.
        # At depth20 it sees a lower Road at ego(x1.875,y2.125,z-10), which
        # maps into the same BEV cell as correctly observed upper ground.
        source['semantic'][52, 68] = source['road_tag']
        source['depth_m'][52, 68] = np.nan
        before, _ = annotate_observation(item)
        self.assertTrue(before['lane_valid'][0, 96, 104])
        source['depth_m'][52, 68] = 20.
        after, metadata = annotate_observation(item)
        self.assertFalse(after['lane_valid'][0, 96, 104])
        self.assertFalse(after['lane_valid'][0, 96, 105])
        self.assertEqual(metadata['lane']['ground_negatives']['protocol']['version'], 2)
        self.assertGreater(metadata['lane']['ground_negatives']['classes']['Terrain']['road_column_vetoed_cells'], 0)
        self.assertTrue(after['lane_valid'][0, 100, 100])
        np.testing.assert_array_equal(before['lane_bev'], after['lane_bev'])

    def test_absence_ambiguity_and_unsupported_state_remain_distinct(self):
        item = with_signal()
        for records, expected in (([], 'absent'), ([light(10), light(11)], 'ambiguous')):
            item['auxiliary']['light_records'] = records
            arrays, metadata = annotate_observation(item)
            with self.subTest(status=expected):
                self.assertEqual(metadata['signal']['status'], expected)
                self.assertFalse(arrays['signal_eligible'])
                self.assertEqual(int(arrays['signal_state']), -1)
                self.assertEqual(metadata['signal']['presence'], False if expected == 'absent' else None)
        for state, state_frame in ((3, 7), (0, 6)):
            item = with_signal(light(state=state))
            item['auxiliary']['light_records'][0]['state_frame'] = state_frame
            arrays, metadata = annotate_observation(item)
            self.assertFalse(arrays['signal_eligible'])
            self.assertEqual(metadata['signal']['status'], 'unique')
            self.assertTrue(metadata['signal']['presence'])

    def test_out_of_view_signal_is_eligible_and_in_frame_without_depth_is_unknown(self):
        for x, expected_visible, expected_valid in ((-10., False, True), (10., None, False)):
            item = with_signal(light(x=x, state=2))
            arrays, metadata = annotate_observation(item)
            with self.subTest(x=x):
                self.assertTrue(arrays['signal_eligible'])
                self.assertEqual(int(arrays['signal_state']), 2)
                self.assertEqual(len(metadata['signal']['visibility']), 6)
                for check in metadata['signal']['visibility']:
                    self.assertIs(check['visible'], expected_visible)
                    self.assertEqual(check['visibility_valid'], expected_valid)

    def test_known_stop_before_a_fork_is_opt_in_and_keeps_normal_visibility(self):
        item = with_signal()
        aux = item['auxiliary']
        aux.update(path_complete=False, path_end_reason='fork', ego_path=[
            dict(road_id=1, section_id=0, lane_id=1, x=i / 2, y=0., z=0.,
                 distance_m=i / 2, s_m=65. - i / 2) for i in range(101)])
        stop = aux['light_records'][0]['stop_waypoints'][0]
        stop.update(lane_id=1, x=10.25, s_m=54.75)
        self.assertFalse(annotate_observation(item)[0]['signal_eligible'])
        labels, meta = annotate_observation(item, pre_fork=True)
        self.assertTrue(labels['signal_eligible'])
        self.assertEqual(int(labels['signal_state']), 0)
        self.assertEqual(meta['signal']['reason'], 'unique_stop_before_fork')
        self.assertFalse(meta['signal']['path_complete'])
        self.assertEqual(meta['signal']['stop_distance_m'], 10.25)
        self.assertEqual(meta['signal']['prefix_end_distance_m'], 50.)
        complete = copy.deepcopy(item)
        complete['auxiliary']['path_complete'] = True
        self.assertEqual(meta['signal']['visibility'], annotate_observation(complete)[1]['signal']['visibility'])
        aux['light_records'][0]['state_frame'] = 6
        self.assertFalse(annotate_observation(item, pre_fork=True)[0]['signal_eligible'])

    def test_pre_fork_rule_requires_a_supported_forward_stop_and_never_infers_absence(self):
        item = with_signal()
        aux = item['auxiliary']
        aux.update(path_complete=False, path_end_reason='fork', ego_path=[
            dict(road_id=1, section_id=0, lane_id=-1, x=i / 2, y=0., z=0.,
                 distance_m=i / 2, s_m=i / 2) for i in range(101)])
        stop = aux['light_records'][0]['stop_waypoints'][0]
        stop['s_m'] = stop['x']
        for case in ('no marker', 'junction start', 'missing inventory', 'missing station',
                     'beyond horizon', 'behind ego', 'too close to fork', 'past fork',
                     'wrong lane', 'two controllers', 'no stop'):
            trial = copy.deepcopy(item)
            a = trial['auxiliary']
            candidate = a['light_records'][0]['stop_waypoints'][0]
            if case == 'no marker':
                del a['path_end_reason']
            elif case == 'junction start':
                a['path_end_reason'] = 'junction_start'
            elif case == 'missing inventory':
                a['inventory_complete'] = False
            elif case == 'missing station':
                del a['ego_path'][10]['s_m']
            elif case == 'beyond horizon':
                candidate.update(s_m=40.25, x=40.25)
            elif case == 'behind ego':
                candidate.update(s_m=-.25, x=-.25)
            elif case == 'too close to fork':
                a['ego_path'] = a['ego_path'][:24]  # Ends 1.5 m beyond the stop.
            elif case == 'past fork':
                a['ego_path'] = a['ego_path'][:20]
            elif case == 'wrong lane':
                candidate.update(lane_id=-2)
            elif case == 'two controllers':
                other = copy.deepcopy(a['light_records'][0])
                other.update(id=11)
                other['stop_waypoints'][0].update(x=11., s_m=11.)
                a['light_records'].append(other)
            elif case == 'no stop':
                a['light_records'].clear()
            with self.subTest(case=case):
                labels, result = annotate_observation(trial, pre_fork=True)
                self.assertFalse(labels['signal_eligible'])
                self.assertEqual(int(labels['signal_state']), -1)
                self.assertEqual(result['signal']['status'], 'unresolved')

    def test_a_stop_behind_the_moving_ego_is_not_its_current_controller(self):
        item = with_signal()
        item['ego_world_pose_carla'][0, 3] = 10.5
        item['auxiliary']['ego_path'] = [dict(road_id=1, section_id=0, lane_id=-1,
                                            x=10.5, y=0., z=0., distance_m=0.)]
        arrays, metadata = annotate_observation(item)
        self.assertFalse(arrays['signal_eligible'])
        self.assertEqual(metadata['signal']['status'], 'unresolved')
        self.assertEqual(metadata['signal']['reason'], 'matching_stop_already_behind_snapshot_ego')

    def test_visibility_uses_governing_head_semantic_depth_and_matching_frame(self):
        item = with_signal()
        semantic = np.zeros((6, 224, 400), np.uint8)
        depth = np.full(semantic.shape, np.nan, np.float32)
        semantic[:, 62, 200] = 18
        depth[:, 62, 200] = 10.
        item['auxiliary'].update(rig_semantic=semantic, rig_depth_m=depth,
                                 rig_annotation_frame_ids=np.full(6, 7), traffic_light_tag=18)
        arrays, metadata = annotate_observation(item)
        self.assertTrue(arrays['signal_eligible'])
        self.assertTrue(all(check['visible'] is True for check in metadata['signal']['visibility']))
        item['auxiliary']['rig_annotation_frame_ids'][:] = 6
        arrays, stale = annotate_observation(item)
        self.assertTrue(arrays['signal_eligible'])
        self.assertTrue(all(check['visible'] is None for check in stale['signal']['visibility']))

    def test_enabled_annotation_is_read_only_and_missing_enum_does_not_claim_visibility(self):
        item = with_signal()
        item['auxiliary']['teacher'] = teacher()
        item['auxiliary'].update(rig_semantic=np.full((6, 224, 400), 18, np.uint8),
                                 rig_depth_m=np.full((6, 224, 400), 10., np.float32),
                                 rig_annotation_frame_ids=np.full(6, 7))
        original = pickle.dumps(item, protocol=4)
        arrays, metadata = annotate_observation(item)
        self.assertEqual(pickle.dumps(item, protocol=4), original)
        self.assertTrue(arrays['signal_eligible'])
        self.assertTrue(arrays['lane_valid'].any())
        self.assertTrue(all(check['visible'] is None for check in metadata['signal']['visibility']))
        item['auxiliary']['teacher'].pop('roadline_tag')
        arrays, metadata = annotate_observation(item)
        self.assertFalse(arrays['lane_valid'].any())
        self.assertEqual(metadata['lane']['reason'], 'invalid_teacher_evidence')

    def test_two_independent_vehicle_and_projection_witnesses_preserve_both_contracts(self):
        fixtures = (([10., 4., 1.], 0., (80, 108), (120, 92), (280., 132.)),
                    ([-12., -6., 1.], 90., (124, 88), (76, 112), (300., 128.6666666667)))
        for center, yaw, native_center, legacy_center, expected_pixel in fixtures:
            boxes = [footprint(center, yaw)]
            native, legacy = corrected_vehicle_bev(boxes), released_vehicle_bev(boxes)
            with self.subTest(center=center):
                self.assertEqual(native.dtype, np.uint8)
                self.assertEqual(native.shape, legacy.shape)
                self.assertEqual(native[(0,) + native_center], 1)
                self.assertEqual(legacy[(0,) + legacy_center], 1)
                self.assertEqual(native[(0,) + legacy_center], 0)
                self.assertEqual(legacy[(0,) + native_center], 0)
                pose = np.eye(4)
                pose[2, 3] = 2.
                if center[0] < 0:
                    pose[:3, :3] = np.diag([-1., -1., 1.])
                # Independently apply local ray geometry, avoiding a shared E helper.
                ray = (np.linalg.inv(pose) @ [*center, 1.])[:3]
                uv = (200 + 200 * ray[1] / ray[0], 112 - 200 * ray[2] / ray[0])
                np.testing.assert_allclose(uv, expected_pixel, rtol=0, atol=1e-8)
                point_rh = np.array([center[0], -center[1], center[2], 1.])
                K = observation()['intrinsics'][0]
                optical = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1.]])
                E = optical @ np.linalg.inv(pose) @ np.diag([1., -1., 1., 1.])
                pixel = K @ (E @ point_rh)[:3]
                np.testing.assert_allclose(pixel[:2] / pixel[2], expected_pixel, rtol=0, atol=1e-8)

    def test_only_roundoff_can_be_repaired_for_the_optional_release_reference(self):
        source = np.array([footprint([10., 4., 1.], 0.)])
        literal, info = released_vehicle_reference(source)
        self.assertEqual(info['status'], 'literal')
        skew = source.copy()
        skew[:, 0] += 5e-7 * skew[:, 1]
        before = skew.copy()
        with self.assertRaisesRegex(ValueError, 'orthogonal'):
            released_vehicle_bev(skew)
        mask, info = released_vehicle_reference(skew)
        self.assertEqual(info['status'], 'rounded_pose_reference')
        self.assertLess(info['max_corner_delta_m'], 1e-5)
        self.assertEqual(mask.shape, literal.shape)
        np.testing.assert_array_equal(skew, before)
        skew[:, 0] += .1 * skew[:, 1]
        unavailable, info = released_vehicle_reference(skew)
        self.assertEqual(info['status'], 'unavailable')
        self.assertEqual(unavailable.size, 0)


if __name__ == '__main__':
    unittest.main()
