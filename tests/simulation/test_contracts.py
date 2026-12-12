"""Pure camera calibration and fresh/canonical capture admission contracts."""

from copy import deepcopy
import unittest

import numpy as np

from tests.fixtures.pipeline import CaptureProvider, canonical_fixture
from av_rig_design.simulation.contracts import rig_calibration, validate_capture_case


class CaptureContractTest(unittest.TestCase):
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
