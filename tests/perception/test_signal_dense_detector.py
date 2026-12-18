"""Synthetic contracts for the independent dense signal architecture comparison."""
import json
import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from scripts.signal_dense_detector import make_model, masked_focal_loss, model_info


class DenseSignalDetectorTest(unittest.TestCase):
    def test_original_initialization_state_keys_and_border_parity(self):
        # Same RNG seed must yield exactly the historical patch model's parameters.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2022)
            original = nn.Sequential(nn.Conv2d(3, 12, 3), nn.ReLU(),
                                     nn.Conv2d(12, 12, 3, dilation=2), nn.ReLU(),
                                     nn.Conv2d(12, 1, 3))
            torch.manual_seed(2022)
            dense = make_model('original1753')
        self.assertEqual(set(original.state_dict()), set(dense.state_dict()))
        for key, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, dense.state_dict()[key]))
        image = torch.rand(1, 3, 16, 20)
        padded = F.pad(image, (4,) * 4, mode='replicate')
        output = dense(image)
        for y, x in ((0, 0), (0, 19), (15, 0), (15, 19), (7, 10)):
            patch = padded[:, :, y:y + 9, x:x + 9]
            torch.testing.assert_close(output[:, :, y, x], original(patch)[:, :, 0, 0])
        self.assertEqual(model_info(dense)['parameters'], 1753)

    def test_six_view_native_output_and_batch_independence(self):
        image = torch.rand(6, 3, 224, 400)
        for variant in ('original1753', 'unet'):
            model = make_model(variant).eval()
            with torch.no_grad():
                batched = model(image)
                singles = torch.cat([model(view[None]) for view in image])
            self.assertEqual(batched.shape, (6, 1, 224, 400))
            self.assertTrue(torch.isfinite(batched).all())
            torch.testing.assert_close(batched, singles, rtol=1e-5, atol=1e-6)
            self.assertFalse(any(isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.Dropout))
                                 for m in model.modules()))
            json.dumps(model_info(model), allow_nan=False)

    def test_masked_focal_formula_and_empty_positive_image(self):
        logits = torch.zeros(2, 1, 2, 2, requires_grad=True)
        targets = torch.tensor([[[[1., 0.], [float('nan'), float('nan')]]],
                                [[[0., 0.], [0., float('nan')]]]])
        known = torch.isfinite(targets)
        loss = masked_focal_loss(logits, targets, known)
        # At zero logit each focal term is .25*log(2). Image1 uses both
        # class halves, image2 only its negative half. Unknown pixels do not count.
        self.assertAlmostEqual(float(loss), .75 * .25 * math.log(2), places=7)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.equal(logits.grad[~known], torch.zeros_like(logits.grad[~known])))
        separate = torch.stack([masked_focal_loss(logits[i:i+1], targets[i:i+1], known[i:i+1])
                                for i in range(2)]).mean()
        torch.testing.assert_close(loss, separate)

    def test_all_unknown_is_differentiable_zero_and_extreme_logits_are_finite(self):
        logits = torch.tensor([[[[-1000., 1000.], [1000., -1000.]]]], requires_grad=True)
        unknown = torch.zeros_like(logits, dtype=torch.bool)
        loss = masked_focal_loss(logits, torch.full_like(logits, float('nan')), unknown)
        self.assertEqual(float(loss), 0.)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))
        logits.grad = None
        loss = masked_focal_loss(logits, torch.tensor([[[[1., 0.], [1., 0.]]]]), ~unknown)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_no_governing_signal_still_trains_known_generic_pixels(self):
        # Governing eligibility is not a model/loss input; semantic negatives
        # remain useful even when no eligible governing signal exists in a view.
        for variant in ('original1753', 'unet'):
            model = make_model(variant)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            before = model.state_dict()[next(iter(model.state_dict()))].clone()
            logits = model(torch.rand(2, 3, 16, 20))
            target = torch.zeros_like(logits)
            target[0, :, 4:6, 4:6] = 1
            known = torch.ones_like(logits, dtype=torch.bool)
            known[:, :, 0] = False
            target[~known] = float('nan')
            loss = masked_focal_loss(logits, target, known)
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))
            optimizer.step()
            self.assertFalse(torch.equal(before, model.state_dict()[next(iter(model.state_dict()))]))

    def test_reject_invalid_contract(self):
        logits = torch.zeros(1, 1, 4, 4)
        known = torch.ones_like(logits, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, 'finite binary'):
            masked_focal_loss(logits, torch.full_like(logits, float('nan')), known)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            masked_focal_loss(logits, logits, known.float())
        with self.assertRaisesRegex(ValueError, 'finite'):
            masked_focal_loss(logits + float('inf'), logits, known)
        with self.assertRaisesRegex(ValueError, 'divisible'):
            make_model('unet')(torch.zeros(1, 3, 15, 20))
        with self.assertRaisesRegex(ValueError, 'floating'):
            make_model('original1753')(torch.zeros(1, 3, 16, 20, dtype=torch.uint8))

    def test_unet_theoretical_support_interior_parity(self):
        # Replace max-pool by avg-pool solely in this structural support test:
        # positive weights/inputs activate every possible dependency, including
        # those an actual max-pool would select only for some input images.
        model = make_model('unet')
        model.pool = nn.AvgPool2d(2)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(.05)
        rgb = torch.ones(1, 3, 80, 80, requires_grad=True)
        output = model(rgb)
        for offset in range(4):
            gradient, = torch.autograd.grad(output[0, 0, 40+offset, 40+offset], rgb,
                                            retain_graph=True)
            positions = (gradient[0, 0] != 0).nonzero()
            extent = positions.max(0).values - positions.min(0).values + 1
            self.assertEqual(extent.tolist(), [44, 44])
        self.assertEqual(model_info(model)['receptive_field_pixels'], 44)


if __name__ == '__main__':
    unittest.main()
