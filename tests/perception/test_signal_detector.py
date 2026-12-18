"""Check signal candidate mining, ranking, association and color scoring on synthetic data."""

import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts.signal_pilot_detector import fit_detector, propose, training_examples

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from evaluate_signal_detection import selection_metrics, mine_training_fold
sys.path.pop(0)


class SignalDetectorTest(unittest.TestCase):
    def test_mining_preserves_counts_positive_and_random_slots(self):
        image = np.zeros((12, 12, 3), np.uint8)
        image[..., 0] = np.arange(144).reshape(12, 12)
        positive = np.zeros((12, 12), bool)
        positive[0, 0] = True
        negative = ~positive
        negative[0, 1] = False
        scores = np.arange(144, dtype=float).reshape(12, 12)
        scores[0, :2] = 9999  # Neither a positive nor an unknown may be mined.
        original, labels = training_examples(image, positive, negative, seed=42)
        mined, targets = training_examples(image, positive, negative, seed=42, hard_scores=scores)
        np.testing.assert_array_equal(labels, targets)
        np.testing.assert_array_equal(original[:33], mined[:33])
        ids = mined[1:, 4, 4, 0]
        self.assertEqual(len(set(ids)), 64)
        self.assertTrue(negative.ravel()[ids].all())
        available = np.setdiff1d(np.flatnonzero(negative), ids[:32])
        expected = available[np.argsort(-scores.ravel()[available], kind='stable')[:32]]
        np.testing.assert_array_equal(ids[32:], expected)

    def test_training_budget_optimizer_and_shuffle_continue_after_mining(self):
        image = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)
        positive = np.zeros((10, 10), bool)
        positive[4:6, 4:6] = True
        examples = [training_examples(image, positive, ~positive, seed=42)]
        calls = []
        original_step = torch.optim.Adam.step
        def step(optimizer, *args, **kwargs):
            calls.append(optimizer)
            return original_step(optimizer, *args, **kwargs)
        def mine(model):
            self.assertEqual(len(calls), 3)
            self.assertFalse(model.training)
            return examples
        baseline = fit_detector(examples)
        with patch.object(torch.optim.Adam, 'step', step):
            result = fit_detector(examples, mine_negatives=mine)
        self.assertEqual(len(calls), 6)
        self.assertEqual(len({id(optimizer) for optimizer in calls}), 1)
        for before, after in zip(baseline.parameters(), result.parameters()):
            self.assertTrue(torch.equal(before, after))

    def test_mining_reads_training_indices_only(self):
        scenes = [dict(sample_id='train'), dict(sample_id='held')]
        with patch('evaluate_signal_detection.prepare_examples', return_value=[['pair']]) as prepare:
            self.assertEqual(mine_training_fold('root', scenes, [0], 'model'), ['pair'])
            prepare.assert_called_once_with('root', [scenes[0]], mining_model='model')

    def test_detection_ranking_association_and_color_are_separate(self):
        def row(correct_pixels, association, colors, state=0):
            return dict(state=state, candidates=[dict(association_score=s, color=c)
                        for s, c in zip(association, colors)], evidence=dict(
                        ranked=[dict(governing_pixel=value) for value in correct_pixels]))

        rows = [row([False, False], [1, 0], [0, 0]),
                row([False, True], [2, 1], [0, 0]),
                row([False, True], [0, 1], [0, 1]),
                row([False, True], [0, 1], [1, 0]),
                row([False, False], [1, 0], [0, 0], state=-1)]
        counts = selection_metrics(rows)
        self.assertEqual(counts['1']['proposal_miss'], 4)
        for reason in ('proposal_miss', 'association_miss', 'color_miss', 'localized_and_correct'):
            self.assertEqual(counts['3'][reason], 1)
        self.assertEqual(counts['3']['localized_and_correct_recall_RYG'], [0.25, None, None])

    def test_supervised_centers_and_border_replication(self):
        image = np.arange(9*9*3, dtype=np.uint8).reshape(9, 9, 3)
        positive = np.zeros((9, 9), bool)
        negative = positive.copy()
        positive[0, 0] = negative[8, 8] = True
        patches, labels = training_examples(image, positive, negative, seed=42)
        np.testing.assert_array_equal(labels, [1, 0])
        np.testing.assert_array_equal(patches[:, 4, 4], image[[0, 8], [0, 8]])
        np.testing.assert_array_equal(patches[0, 0, 0], image[0, 0])
        with self.assertRaisesRegex(ValueError, 'both positive and negative'):
            training_examples(image, positive, positive, seed=42)

    def test_fit_and_label_free_native_scan(self):
        rng = np.random.default_rng(2022)
        views = rng.integers(0, 255, (2, 16, 20, 3), dtype=np.uint8)
        pos = np.zeros((16, 20), bool)
        pos[4:8, 6:8] = True
        examples = [training_examples(rgb, pos, ~pos, seed=i) for i, rgb in enumerate(views)]
        state = torch.random.get_rng_state().clone()
        model = fit_detector(examples)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertFalse(model.training)
        output = propose(model, views)
        self.assertEqual(len(output), 10)
        self.assertEqual(output, sorted(output, key=lambda point: -point['score']))
        for proposal in output:
            self.assertEqual(set(proposal), {'view', 'x', 'y', 'score'})
            x, y = proposal['x'], proposal['y']
            self.assertTrue(0 <= x < 20 and 0 <= y < 16 and proposal['view'] in {0, 1})
            mask = np.zeros_like(pos)
            mask[y, x] = True
            patch, _ = training_examples(views[proposal['view']], mask, np.zeros_like(pos), seed=1)
            single = model(torch.from_numpy(patch).permute(0, 3, 1, 2).float() / 255)
            self.assertAlmostEqual(proposal['score'], float(single.sigmoid().item()), places=6)

    def test_nms_and_camera_tie_break(self):
        # A center-pixel model exposes two adjacent and two distinct local maxima.
        model = nn.Conv2d(3, 1, 9, bias=False)
        with torch.no_grad():
            model.weight.zero_()
            model.weight[0, 0, 4, 4] = 1.
        rgb = np.zeros((2, 16, 20, 3), dtype=np.uint8)
        rgb[0, 0, 1:3, 0] = 255
        rgb[1, 0, 1, 0] = 255
        rgb[0, 13, 15, 0] = 225
        peaks = propose(model.eval(), rgb, top_k=3)
        self.assertEqual([(p['view'], p['x'], p['y']) for p in peaks],
                         [(0, 1, 0), (1, 1, 0), (0, 15, 13)])
