"""CPU checks for class pixels, unknown regions and governing-head association."""

from itertools import product
import unittest

import numpy as np

from scripts.signal_detection_labels import governing_pixels, semantic_masks


class SignalDetectionLabelTests(unittest.TestCase):
    def test_native_class_requires_known_semantics_and_usable_depth(self):
        ids = np.ones((6, 224, 400), dtype=np.uint8)
        depth = np.ones(ids.shape, dtype=np.float32)
        ids[0, 0, :6] = [7, 6, 8, 0, 255, 7]
        depth[0, 0, 5] = np.nan
        record = dict(rig_semantic=ids, rig_depth_m=depth)
        meta = dict(auxiliary_evidence=dict(traffic_light_tag=7))
        positive, known = semantic_masks(record, meta)
        self.assertEqual(positive[0, 0, :6].tolist(), [True, False, False, False, False, False])
        self.assertEqual(known[0, 0, :6].tolist(), [True, True, True, False, False, False])

    def test_only_depth_matched_class_pixels_are_governing(self):
        # The box includes a semantic light, a background pixel and a deeper unrelated light.
        ids = np.ones((6, 224, 400), dtype=np.uint8)
        ids[0, 0, :2] = 7
        depth = np.full(ids.shape, 10, dtype=np.float32)
        depth[0, 0, 1] = 30
        K = np.tile(np.diag([10., 10., 1.]), (6, 1, 1))
        E = np.tile(np.eye(4), (6, 1, 1))
        record = dict(rig_semantic=ids, rig_depth_m=depth, intrinsics=K, extrinsics=E,
                      ego_world_pose_carla=np.eye(4))
        box = list(product([0., 4.], [-1., 0.], [9., 11.]))
        evidence = dict(in_fov=True, depth_tolerance_m=0.1, heads=[dict(matched_semantic_depth_pixels=1)])
        signal = dict(status='unique', state_valid=True, signal_id=42,
                      visibility=[evidence] + [dict(in_fov=False)] * 5)
        meta = dict(annotations=dict(signal=signal), auxiliary_evidence=dict(traffic_light_tag=7,
                    light_records=[dict(id=42, head_boxes_world_carla=[box])]))
        out = governing_pixels(record, meta)
        self.assertEqual(np.argwhere(out).tolist(), [[0, 0, 0]])
        evidence['heads'][0]['matched_semantic_depth_pixels'] = 2
        with self.assertRaisesRegex(ValueError, 'retained head evidence'):
            governing_pixels(record, meta)
