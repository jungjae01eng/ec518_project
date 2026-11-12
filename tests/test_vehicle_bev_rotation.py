"""Regression for floating-point drift in captured CARLA box rotations."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design'))
from env import CARLAEnv


class VehicleBevRotationTest(unittest.TestCase):
    # Corners are the exact 4x8 box recorded in retry01's live failure trace.
    def setUp(self):
        self.corners = np.array([
            [-5.041037424909, -7.008143994564, -6.588871037547, -4.621764467892,
             -5.035743018243, -7.002849587899, -6.583576630882, -4.616470061226],
            [-0.743778743445, -2.029755209405, -2.671100095446, -1.385123629486,
             -0.740259073231, -2.026235539191, -2.667580425232, -1.381603959272],
            [-0.080605865308, -0.071547945907, -0.071525198961, -0.080583118363,
             1.568876016145, 1.577933935546, 1.577956682492, 1.56889876309],
            [1., 1., 1., 1., 1., 1., 1., 1.],
        ])
        self.env = object.__new__(CARLAEnv)

    def test_captured_box_produces_finite_nonempty_bev(self):
        bev, boxes = self.env._boxes_to_bev(self.corners[None])

        self.assertTrue(np.isfinite(bev).all())
        self.assertGreater(np.count_nonzero(bev), 0)
        self.assertEqual(len(boxes), 1)

    def test_material_shear_keeps_geometry_error_diagnostic(self):
        sheared = self.corners.copy()
        sheared[0, 1] += 1e-4

        with self.assertRaisesRegex(ValueError, 'box_index=0') as raised:
            self.env._boxes_to_bev(sheared[None])

        error = raised.exception
        self.assertIsInstance(error.__cause__, ValueError)
        for detail in ('corners=', 'edge_lengths=', 'edge_dot_products=',
                       'orthogonality_max_error=', 'determinant='):
            self.assertIn(detail, str(error))


if __name__ == '__main__':
    unittest.main()
