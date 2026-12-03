"""Direction sign, orthogonal separation, and undefined-target checks."""

import unittest

import numpy as np

from lerobot.grad_project.tools.task1_center_bias_probe import center_metrics


class CenterBiasTest(unittest.TestCase):
    def test_direction_and_orthogonal_error(self):
        ref = np.zeros((15, 3))
        plane = np.diag([1., 1., 0.])
        for delta, signed, orthogonal in [([.01, 0, 0], 10, 0),
                                           ([-.01, 0, 0], -10, 0),
                                           ([0, .01, 0], 0, 10),
                                           ([0, 0, .01], 0, 0)]:
            with self.subTest(delta=delta):
                scores = center_metrics(ref + delta, ref, np.array([.1, 0, 0]), plane)
                self.assertAlmostEqual(scores['signed_center_mm'], signed)
                self.assertAlmostEqual(scores['orthogonal_rmse_mm'], orthogonal)

    def test_close_target_has_no_direction(self):
        ref = np.zeros((15, 3))
        result = center_metrics(ref, ref, np.array([.001, 0, 0]), np.eye(3))
        self.assertTrue(np.isnan(result['signed_center_mm']))
        self.assertEqual(result['planar_rmse_mm'], 0)


if __name__ == '__main__':
    unittest.main()
