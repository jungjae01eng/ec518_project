"""Synthetic native-pixel tests for scene-pooled signal proposal scores."""
import unittest

import numpy as np

from scripts.signal_detection_metrics import score_scene, summarize


class DetectionMetricTests(unittest.TestCase):
    def test_cross_camera_ranking_duplicate_unknown_and_governing_evidence(self):
        # The left light is visible in two cameras. Only view 1 controls this approach.
        semantic = np.zeros((6, 12, 15), bool)
        semantic[:2, 4:6, 2:5] = True
        known = np.ones_like(semantic)
        known[1, 8, 10] = False
        governing = np.zeros_like(semantic)
        governing[1, 4:6, 2:4] = True
        heads = [(4, 1, (1, 4, 5, 6))]
        centers = [(0, 2, 4), (0, 4, 4), (1, 10, 8), (1, 1, 4), (1, 3, 4)]
        proposals = [dict(view=v, x=x, y=y, score=10-i) for i, (v, x, y) in enumerate(centers)]
        scored = score_scene(proposals, semantic, known, heads, governing)
        self.assertEqual(scored['first_governing_pixel_index'], 4)
        self.assertTrue(scored['ranked'][3]['governing_box'])
        self.assertFalse(scored['ranked'][3]['governing_pixel'])
        metrics = summarize([scored])
        self.assertEqual(metrics['1']['component_recall'], .5)
        self.assertEqual(metrics['3']['unknown'], 1)
        self.assertEqual(metrics['3']['duplicate_proposals'], 1)
        self.assertEqual(metrics['3']['governing_box_scenes'], 0)
        self.assertEqual(metrics['1']['governing_no_same_view_scenes'], 1)
        self.assertAlmostEqual(metrics['3']['governing_closest_pixel_median_px'], np.hypot(7, 3))
        self.assertEqual(metrics['5']['false_positives'], 2)
        self.assertEqual(metrics['5']['governing_pixel_scene_recall'], 1)
        self.assertEqual(metrics['5']['governing_closest_pixel_median_px'], 0)
        self.assertEqual(metrics['5']['centroid_error_count'], 2)
        self.assertAlmostEqual(metrics['1']['matched_centroid_mean_px'], np.hypot(1, .5))
        self.assertEqual(metrics['5'], metrics['10'])

    def test_absence_and_empty_denominators(self):
        background = np.zeros((6, 12, 15), bool)
        scored = score_scene([], background, ~background, [], background)
        metrics = summarize([scored])['1']
        self.assertIsNone(scored['first_governing_pixel_index'])
        for name in ('governing_pixel_scene_recall', 'matched_centroid_mean_px', 'component_recall'):
            self.assertIsNone(metrics[name])
        # A verified absence of a governing light can still contain other lights.
        visible_light = background.copy()
        visible_light[2, 6, 10] = True
        scored = score_scene([dict(view=2, y=6, x=10, score=1)], visible_light, ~background, [], background)
        metrics = summarize([scored])['1']
        self.assertEqual(metrics['false_positives'], 0)
        self.assertEqual(metrics['component_recall'], 1)
        self.assertIsNone(metrics['governing_pixel_scene_recall'])
