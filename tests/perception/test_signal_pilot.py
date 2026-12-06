"""CPU fixtures for the manual pilot. Never read research datasets or checkpoints."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

# These scripts are also directly executable, so resolve their sibling import as the CLI does.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import evaluate_signal_pilot as pilot
import signal_pilot_panel as panel
sys.path.pop(0)


class Probe:
    """Record fitted inputs and make deterministic synthetic predictions."""
    def fit(self, x, y):
        self.x, self.y = np.array(x), np.array(y)
        return self

    def decision_function(self, x):
        return np.asarray(x)[:, 0]

    def predict(self, x):
        return np.zeros(len(x), dtype=int)


def features(value=0):
    dense = np.zeros((6, 28, 50, 2), dtype=np.float32)
    dense[3, 10, 20, 0] = 2 + value
    return dict(dense=dense, rgb=np.full((6, 224, 400, 3), 30+value, dtype=np.uint8),
                pooled=np.full((6, 4), value, dtype=float), logits=np.zeros((6, 3)))


def scenes():
    return [dict(sample_id=f's-{i}', scene_seed=i, sha256=str(i), junction=str(i//4),
                 state=i%4-1, heads=[] if i%4 == 0 else [(10, 0, [4, 4, 12, 20])],
                 invisible_views=[1]) for i in range(12)]


class SignalPilotTests(unittest.TestCase):
    def test_predicted_crop_independent_of_held_annotations(self):
        f = features()
        fitted = (Probe(), [8, 16], 1, Probe(), Probe(), Probe())
        prediction = pilot.predict(fitted, f)
        self.assertEqual(prediction['predicted_view'], 3)
        self.assertEqual(prediction['predicted_box'], [160, 76, 168, 92])
        original = scenes()[1]
        changed = dict(original, state=2, heads=[(999, 5, [0, 0, 400, 224])], invisible_views=[3])
        a, b = pilot.score(fitted, f, original), pilot.score(fitted, f, changed)
        for key in ('predicted_view', 'predicted_box', 'predicted_crop', 'detected', 'locator_score', 'cutoff'):
            self.assertEqual(a[key], b[key])
            self.assertEqual(a[key], prediction[key])
        self.assertNotEqual(a['truth'], b['truth'])
        # Abstention must depend on the trained cutoff, not held-out visibility.
        self.assertEqual(pilot.predict((Probe(), [8, 16], 3, Probe(), Probe(), Probe()), f)['predicted_crop'], -1)

    def test_fold_partition_and_duplicate_rejection(self):
        rows = scenes()
        held_all = []
        for group, train, held in pilot.junction_folds(rows):
            self.assertFalse(set(train) & set(held))
            self.assertEqual(set(train) | set(held), set(range(len(rows))))
            self.assertTrue(all(rows[i]['junction'] != group for i in train))
            held_all.extend(held)
        self.assertEqual(sorted(held_all), list(range(len(rows))))
        for key in ('sample_id', 'scene_seed', 'sha256'):
            broken = deepcopy(rows)
            broken[4][key] = broken[0][key]
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                list(pilot.junction_folds(broken))
        with self.assertRaisesRegex(ValueError, 'Missing training support'):
            list(pilot.junction_folds(rows[:4]))

    def test_fit_excludes_held_features_labels_boxes_and_calibration(self):
        rows = scenes()
        fs = [features(i) for i in range(len(rows))]
        _, train, held = next(pilot.junction_folds(rows))
        def fit():
            with patch.object(pilot, 'classifier', side_effect=Probe):
                return pilot.train_fold(rows, fs, train)
        before = fit()
        for i in held:
            rows[i].update(state=999, heads=[(10, 5, [0, 0, 400, 224])])
            fs[i] = features(100)
        after = fit()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2], after[2])
        for i in (0, 3, 4, 5):
            np.testing.assert_array_equal(before[i].x, after[i].x)
            np.testing.assert_array_equal(before[i].y, after[i].y)

    def test_absence_requires_actual_unambiguous_junction(self):
        roads = {'1': '-1', '2': '100', '3': '200'}
        aux = dict(path_complete=True, path_end_reason='junction_reached',
                   ego_path=[{'road_id': 1}, {'road_id': 2}])
        self.assertEqual(panel.absence_junction(aux, roads), '100')
        for change in ({'path_complete': False}, {'path_end_reason': 'range_limit'},
                       {'ego_path': [{'road_id': 1}]}, {'ego_path': [{'road_id': 999}]},
                       {'ego_path': [{'road_id': 3}, {'road_id': 2}]}):
            self.assertIsNone(panel.absence_junction(dict(aux, **change), roads))

    def test_heads_reject_invalid_geometry_and_unverified_visibility(self):
        head = dict(projected_hull_pixels=[[1, 2], [3, 2], [3, 4]], matched_semantic_depth_pixels=3)
        info = dict(visible=True, visibility_valid=True, heads=[head])
        self.assertEqual(panel.verified_heads({'visibility': [info]}), [(3, 0, [1, 2, 3, 4])])
        for change in ({'matched_semantic_depth_pixels': -1}, {'matched_semantic_depth_pixels': 0},
                       {'projected_hull_pixels': [[1, 2, 3]]*3},
                       {'projected_hull_pixels': [[np.nan, 1]]*3}):
            self.assertEqual(panel.verified_heads({'visibility': [dict(info, heads=[dict(head, **change)])]}), [])
        self.assertEqual(panel.verified_heads({'visibility': [dict(info, visibility_valid=False)]}), [])

    def test_extraction_preserves_parameters_and_all_buffers(self):
        pm = nn.Module()
        pm.cvt = nn.Module()
        enc = pm.cvt.encoder = nn.Module()
        enc.norm = nn.Identity()
        enc.backbone = nn.Module()
        enc.backbone.layers = nn.Sequential(nn.BatchNorm2d(3), nn.AvgPool2d(8))
        enc.backbone.idx_pick = [1]
        enc.down = nn.Identity()
        pm.signal_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 3))
        pm.lane_head = nn.Linear(3, 1)
        pm.register_buffer('grid', torch.ones(2), persistent=False)
        pm.eval().requires_grad_(False)
        original = pilot._state_hashes(pm)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'train').mkdir()
            np.savez(root/'train/sample.npz', image=np.zeros((6, 3, 224, 400), dtype=np.uint8),
                     intrinsics=np.tile(np.eye(3), (6, 1, 1)), extrinsics=np.tile(np.eye(4), (6, 1, 1)),
                     camera_ego_poses_carla=np.tile(np.eye(4), (6, 1, 1)), camera_fov_degrees=np.ones(6))
            with patch.object(pilot, 'validate_camera_geometry'):
                result = pilot.extract(pm, root, {'path': 'sample.npz'})
                self.assertEqual(result['dense'].shape, (6, 28, 50, 6))
                self.assertEqual(pilot._state_hashes(pm), original)
                self.assertTrue(all(p.grad is None for p in pm.parameters()))
                pm.train()
                with self.assertRaisesRegex(ValueError, 'frozen PM'):
                    pilot.extract(pm, root, {'path': 'sample.npz'})
                pm.eval().requires_grad_(True)
                with self.assertRaisesRegex(ValueError, 'frozen PM'):
                    pilot.extract(pm, root, {'path': 'sample.npz'})
        pm.grid.add_(1)
        self.assertNotEqual(pilot._state_hashes(pm), original)

    def test_real_classifier_fit_and_fresh_full_image_prediction(self):
        rows = scenes()
        fs = [features(i) for i in range(len(rows))]
        _, train, held = next(pilot.junction_folds(rows))
        fitted = pilot.train_fold(rows, fs, train)
        fresh = fitted[4]
        np.testing.assert_array_equal(fresh[-1].classes_, [0, 1, 2])
        self.assertEqual(fresh[-1].n_features_in_, fs[0]['pooled'].shape[1])
        for i in held:
            result = pilot.score(fitted, fs[i], rows[i])
            expected = int(fresh.predict([fs[i]['pooled'].mean(0)])[0])
            self.assertEqual(result['fresh_full_image'], expected)
            self.assertNotIn('fresh_full', result)

    def test_metrics_count_abstention_as_miss(self):
        rows = [dict.fromkeys(pilot.ARMS, i) | dict(truth=i, detected=False,
                correct_head=False, predicted_crop=-1) for i in range(3)]
        rows.append(dict(truth=-1, detected=True, predicted_crop=0))
        rows.append(dict(truth=-1, detected=False, predicted_crop=-1))
        summary = pilot.summarize(rows)
        self.assertEqual(summary['predicted_crop']['balanced_accuracy'], 0)
        self.assertEqual(summary['predicted_crop']['support'], [1,1,1])
        self.assertEqual(summary['predicted_crop']['confusion_RYG_abstain'], [[0,0,0,1]]*3)
        self.assertEqual(summary['predicted_crop']['absence_false_positives'],
                         dict(count=1, total=2, rate=0.5))
        for arm in pilot.ARMS:
            if arm != 'predicted_crop':
                self.assertEqual(summary[arm]['balanced_accuracy'], 1)
                self.assertIsNone(summary[arm]['absence_false_positives'])
        # Missing predictions must not silently disappear from recall denominators.
        rows[0]['fresh_full_image'] = None
        with self.assertRaisesRegex(ValueError, 'Missing or invalid'):
            pilot.summarize(rows)


if __name__ == '__main__':
    unittest.main()
