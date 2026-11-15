"""Bilinear decoder backward compatibility; GPU checks require an explicit opt-in.

PyTorch 1.11 documents CUDA bilinear backward as nondeterministic. Strict mode
rejects it; allowing nondeterminism preserves the inherited decoder/checkpoints.
See pytorch/pytorch v1.11.0 torch/__init__.py and
aten/src/ATen/native/cuda/UpSampleBilinear2d.cu.
"""

from contextlib import contextmanager
import os
import unittest
import warnings

import torch
from torch.nn import functional as F


@contextmanager
def deterministic_mode(enabled, warn_only=False):
    """Limit diagnostic flags to this check, including its failure paths."""
    original = (torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled())
    try:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        yield
    finally:
        torch.use_deterministic_algorithms(original[0], warn_only=original[1])


def bilinear_backward(device):
    """Exercise the real decoder's factor-two/align-corners interpolation semantics."""
    value = torch.linspace(-1., 1., 40, device=device).reshape(1, 2, 4, 5).requires_grad_()
    output = F.interpolate(value, scale_factor=2, mode='bilinear', align_corners=True)
    loss = output.square().mean()
    loss.backward()
    return output.detach().cpu(), loss.detach().cpu(), value.grad.detach().cpu()


class GPUCompatibilityTest(unittest.TestCase):
    def test_cpu_strict_backward_preserves_interpolation_semantics(self):
        # CPU remains the exact deterministic reference; no GPU context is opened.
        with deterministic_mode(True):
            output, loss, gradient = bilinear_backward('cpu')
            repeated = bilinear_backward('cpu')
        self.assertEqual(tuple(output.shape), (1, 2, 8, 10))
        source = torch.linspace(-1., 1., 40).reshape(1, 2, 4, 5)
        self.assertTrue(torch.equal(output[..., 0, 0], source[..., 0, 0]))
        self.assertTrue(torch.equal(output[..., -1, -1], source[..., -1, -1]))
        for value, other in zip((output, loss, gradient), repeated):
            self.assertTrue(torch.isfinite(value).all())
            self.assertTrue(torch.equal(value, other))
        self.assertGreater(float(gradient.norm()), 0.)

    def test_diagnostic_mode_restores_both_flags_after_failure(self):
        original = (torch.are_deterministic_algorithms_enabled(),
                    torch.is_deterministic_algorithms_warn_only_enabled())
        for enabled, warn_only in ((True, True), (False, False)):
            with self.assertRaisesRegex(RuntimeError, 'controlled diagnostic failure'):
                with deterministic_mode(enabled, warn_only):
                    raise RuntimeError('controlled diagnostic failure')
            self.assertEqual(original, (torch.are_deterministic_algorithms_enabled(),
                                       torch.is_deterministic_algorithms_warn_only_enabled()))

    @unittest.skipUnless(os.environ.get('EC518_RUN_CUDA_TESTS') == '1',
                         'GPU operator checks require a coordinated resource reservation')
    def test_cuda_bilinear_backward_mode_matrix_matches_cpu(self):
        if not torch.cuda.is_available() or not torch.__version__.startswith('1.11.'):
            self.skipTest('This regression describes the pinned PyTorch 1.11 CUDA behavior')
        with deterministic_mode(True):
            reference = bilinear_backward('cpu')
            with self.assertRaisesRegex(RuntimeError, 'upsample_bilinear2d_backward_out_cuda'):
                bilinear_backward('cuda')
        # Neither successful CUDA mode promises bitwise repeatability. Compare
        # the original interpolation's forward/loss/gradient with a CPU reference.
        for enabled, warn_only in ((False, False), (True, True)):
            with self.subTest(enabled=enabled, warn_only=warn_only):
                with warnings.catch_warnings(record=True) as observed:
                    warnings.simplefilter('always')
                    with deterministic_mode(enabled, warn_only):
                        actual = bilinear_backward('cuda')
                if warn_only:
                    self.assertTrue(any('upsample_bilinear2d_backward_out_cuda' in str(item.message)
                                        for item in observed))
                for value, expected in zip(actual, reference):
                    self.assertTrue(torch.isfinite(value).all())
                    torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
