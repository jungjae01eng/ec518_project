"""Pure camera calibration and fresh/canonical capture admission contracts."""

from copy import deepcopy
import unittest

import numpy as np

from tests.fixtures.pipeline import CaptureProvider, canonical_fixture
from av_rig_design.simulation.contracts import _tensor_case, rig_calibration, validate_capture_case


class CaptureContractTest(unittest.TestCase):
    def vehicle_lane_case(self, count=1):
        rig = [[0., 0., 1.5, 0., float(index * 30), 90.] for index in range(count)]
        case = CaptureProvider().case(rig, 'train', 0)
        case['targets'] = {key: case['targets'][key] for key in ('vehicle_bev', 'lane_bev', 'lane_valid')}
        metadata = case['metadata']
        for key in list(metadata):
            if key.startswith('signal_'):
                del metadata[key]
        metadata.update(task_scope='vehicle_lane',
            vehicle_target_scope='npc_and_static_vehicle_components_excluding_ego',
            fresh_scene_protocol='mucar_v3_vehicle_lane_fresh_v1',
            map_name='Town03_Opt', map_fingerprint='a' * 64,
            capture_configuration_sha256='b' * 64, lane_review_sha256='c' * 64,
            lane_negative_mask_sha256='d' * 64, lane_catalog_sha256='e' * 64,
            lane_status='reviewed_scoped', layout_id='train0', approach_id='anchor0',
            lane_review_approach_id='anchor0', ego_world_pose_carla=np.eye(4).tolist(),
            lane_review_ego_pose_carla=np.eye(4).tolist(),
            teacher_frame_ids=[metadata['snapshot_frame']] * 3,
            semantic_frame_ids=[metadata['snapshot_frame']] * count,
            depth_frame_ids=[metadata['snapshot_frame']] * count)
        partitions = {'train': {('whole-map:Town03_Opt', -1)}}
        return case, rig, partitions

    def test_two_task_case_has_no_signal_dependency_and_retains_actual_views(self):
        for count in (1, 3, 6):
            case, rig, partitions = self.vehicle_lane_case(count)
            self.assertEqual(validate_capture_case(case, 'train', partitions, 'live', rig,
                                                   supervision='vehicle_lane'), 'train0')
            inputs, targets = _tensor_case(case, 'cpu', supervision='vehicle_lane')
            self.assertEqual(inputs['image'].shape[1], count)
            self.assertEqual(set(targets), {'vehicle_bev', 'lane_bev', 'lane_valid'})
            self.assertEqual(tuple(targets['lane_valid'].shape), (1, 1, 200, 200))

    def test_two_task_contract_rejects_missing_stale_or_unreviewed_labels(self):
        case, rig, partitions = self.vehicle_lane_case()
        mutations = [
            ('metadata', 'teacher_frame_ids', [10, 10, 11]),
            ('metadata', 'semantic_frame_ids', [11]),
            ('metadata', 'depth_frame_ids', [11]),
            ('metadata', 'lane_source_frame', 11),
            ('metadata', 'calibration_frame', 11),
            ('metadata', 'lane_status', 'candidate_unverified'),
            ('metadata', 'lane_review_sha256', None),
            ('metadata', 'lane_review_approach_id', 'another-anchor'),
            ('metadata', 'vehicle_target_scope', 'npc_only'),
            ('targets', 'lane_valid', np.zeros((1, 1, 200, 200), bool)),
            ('targets', 'lane_valid', np.ones((1, 1, 200, 200), np.uint8)),
            ('targets', 'lane_bev', np.zeros((1, 1, 100, 100), np.float32)),
            ('inputs', 'extrinsics', case['inputs']['extrinsics'] * 2),
        ]
        for section, name, value in mutations:
            changed = deepcopy(case)
            changed[section][name] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                validate_capture_case(changed, 'train', partitions, 'live', rig, supervision='vehicle_lane')
        missing = deepcopy(case)
        del missing['targets']['lane_valid']
        with self.assertRaisesRegex(ValueError, 'target fields'):
            validate_capture_case(missing, 'train', partitions, 'live', rig, supervision='vehicle_lane')
        moved = deepcopy(case)
        moved['metadata']['ego_world_pose_carla'][0][3] = .01
        with self.assertRaisesRegex(ValueError, 'reviewed lane anchor'):
            validate_capture_case(moved, 'train', partitions, 'live', rig, supervision='vehicle_lane')

    def test_two_task_empty_paint_is_valid_only_with_known_negative_support(self):
        case, rig, partitions = self.vehicle_lane_case()
        case['targets']['lane_bev'][:] = 0
        validate_capture_case(case, 'train', partitions, 'live', rig, supervision='vehicle_lane')
        case['targets']['lane_valid'][:] = False
        with self.assertRaisesRegex(ValueError, 'no known lane supervision'):
            validate_capture_case(case, 'train', partitions, 'live', rig, supervision='vehicle_lane')

    def test_reviewed_teacher_reconstructs_two_task_masks_deterministically(self):
        from tests.fixtures.geometry import BEV, teacher
        from av_rig_design.simulation.labels import build_lane_bev
        source = teacher()
        source['lane_negative_valid'] = np.zeros((200, 200), bool)
        source['lane_negative_valid'][70:100, 90:110] = True
        first = build_lane_bev(source, np.eye(4), BEV)
        repeated = build_lane_bev(deepcopy(source), np.eye(4), BEV)
        np.testing.assert_array_equal(first[0], repeated[0])
        np.testing.assert_array_equal(first[1], repeated[1])
        self.assertGreater(int(first[0].sum()), 0)
        self.assertGreater(int((first[1] & ~first[0].astype(bool)).sum()), 0)
        self.assertFalse(first[1][0, 0, 0, 0])
        self.assertFalse(np.any(first[0][~first[1]]))
        case, rig, partitions = self.vehicle_lane_case()
        case['targets'].update(lane_bev=first[0], lane_valid=first[1])
        validate_capture_case(case, 'train', partitions, 'live', rig, supervision='vehicle_lane')

    def test_vehicle_bank_mode_is_explicit_and_preserves_frame_calibration_partition_checks(self):
        rig = [[0., 0., 1.5, 0., 0., 90.]]
        provider = CaptureProvider()
        case = provider.case(rig, 'train', 0)
        case['targets'] = {'vehicle_bev': case['targets']['vehicle_bev']}
        metadata = case['metadata']
        for key in list(metadata):
            if key.startswith(('signal_', 'lane_')):
                metadata.pop(key)
        metadata.update(task_scope='vehicle_only', vehicle_target_scope='npc_only',
                        bank_manifest_sha256='a'*64, layout_id='train0')
        self.assertEqual(validate_capture_case(case, 'train', provider.partitions, 'live', rig,
                                              supervision='vehicle'), 'train0')
        with self.assertRaisesRegex(ValueError, 'target fields'):
            validate_capture_case(case, 'train', provider.partitions, 'live', rig)
        mutations = [
            ('metadata', 'label_frame', 9), ('metadata', 'calibration_frame', 9),
            ('metadata', 'rgb_frame_ids', [9]), ('metadata', 'junction_id', 2),
            ('metadata', 'vehicle_target_scope', 'npc_and_static'),
            ('metadata', 'bank_manifest_sha256', 'invalid'),
            ('inputs', 'intrinsics', case['inputs']['intrinsics'] * 2),
        ]
        for section, name, value in mutations:
            changed = deepcopy(case)
            changed[section][name] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                validate_capture_case(changed, 'train', provider.partitions, 'live', rig,
                                      supervision='vehicle')

    def test_canonical_lineage_is_explicit_and_current_dynamic_frames_remain_required(self):
        rig = [[0., 0., 1.5, 0., 0., 90.]]
        provider = CaptureProvider()
        original = provider.case(rig, 'design_validation', 0)
        canonical, contract = canonical_fixture(original)
        # Source frame77 in another world is distinct from current RGB frame10.
        self.assertEqual(validate_capture_case(canonical, 'design_validation', provider.partitions,
                                               'live', rig, contract), 'design_validation0')
        with self.assertRaisesRegex(ValueError, 'target protocol'):
            validate_capture_case(canonical, 'design_validation', provider.partitions, 'live', rig)
        with self.assertRaisesRegex(ValueError, 'target protocol'):
            validate_capture_case(original, 'design_validation', provider.partitions, 'live', rig, contract)
        fresh_stale = deepcopy(original)
        fresh_stale['metadata']['lane_source_frame'] = 77
        with self.assertRaisesRegex(ValueError, 'lane/calibration lineage'):
            validate_capture_case(fresh_stale, 'design_validation', provider.partitions, 'live', rig)
        for field in ('label_frame', 'signal_frame', 'calibration_frame'):
            changed = deepcopy(canonical)
            changed['metadata'][field] = 77
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_capture_case(changed, 'design_validation', provider.partitions, 'live', rig, contract)

    def test_canonical_contract_rejects_tampered_targets_partition_pose_and_lineage(self):
        rig = [[0., 0., 1.5, 0., 0., 90.]]
        provider = CaptureProvider()
        original, contract = canonical_fixture(provider.case(rig, 'design_validation', 0))
        for name in ('vehicle_bev', 'lane_bev', 'lane_valid'):
            changed = deepcopy(original)
            index = (0, 0, 1, 0) if name == 'lane_valid' else (0, 0, 0, 0)
            changed['targets'][name][index] = 1 - changed['targets'][name][index]
            with self.subTest(target=name), self.assertRaisesRegex(ValueError, 'target hash'):
                validate_capture_case(changed, 'design_validation', provider.partitions, 'live', rig, contract)
        for field, value in (('contract_sha256', 'd'*64), ('key', 'train:other'),
                             ('source_frame', 78), ('source_world_episode_id', 'different-world'),
                             ('annotation_id', 'different-annotation')):
            changed = deepcopy(original)
            changed['metadata']['lane_annotation'][field] = value
            with self.subTest(lineage=field), self.assertRaises(ValueError):
                validate_capture_case(changed, 'design_validation', provider.partitions, 'live', rig, contract)
        wrong = deepcopy(contract)
        next(iter(wrong['entries'].values()))['partition'] = ['train-map', 1]
        with self.assertRaisesRegex(ValueError, 'partition'):
            validate_capture_case(original, 'design_validation', provider.partitions, 'live', rig, wrong)
        moved = deepcopy(original)
        moved['metadata']['ego_world_pose_carla'] = np.eye(4).tolist()
        moved['metadata']['ego_world_pose_carla'][0][3] = 2.1e-4
        with self.assertRaisesRegex(ValueError, 'ego poses'):
            validate_capture_case(moved, 'design_validation', provider.partitions, 'live', rig, contract)

    def test_forward_camera_calibration_has_expected_optical_axes_and_pixel_center(self):
        intrinsics, extrinsics = rig_calibration([[0., 0., 1.5, 0., 0., 90.]])
        np.testing.assert_allclose(intrinsics[0, 0], [[200., 0., 200.], [0., 200., 112.], [0., 0., 1.]])
        np.testing.assert_allclose(extrinsics[0, 0], [[0., -1., 0., 0.], [0., 0., -1., 1.5],
                                                   [1., 0., 0., 0.], [0., 0., 0., 1.]])


if __name__ == '__main__':
    unittest.main()
