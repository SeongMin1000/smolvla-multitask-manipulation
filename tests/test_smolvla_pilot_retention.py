"""Analytical checks for scientific tail/retention metric definitions."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'project/scripts/tools'))
from analyze_smolvla_pcgrad_pilot_retention import bootstrap_delta, detailed_score


class CartesianCommand:
    """Known positions independent of the production URDF implementation."""

    @staticmethod
    def points(commands):
        return np.asarray(commands)[..., :3]


class PilotRetentionMetricsTest(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros((20, 6))
        self.ref[17:, 5] = 40
        self.plane = np.diag([1., 1., 0.])
        self.normal = np.array([0., 0., 1.])

    def measure(self, pred, axis=None):
        return detailed_score(pred, self.ref, CartesianCommand(), self.plane, self.normal, 17, axis)

    def test_constant_offset_is_not_extra_directional_motion(self):
        pred = self.ref.copy()
        pred[:, 0] = .02
        pred[:, 2] = .04
        result = self.measure(pred, np.array([1., 0., 0.]))
        self.assertAlmostEqual(result['near_peak_mm'], 20)
        self.assertEqual(result['near_over10'], 1)
        self.assertEqual(result['near_over20'], 1)
        self.assertAlmostEqual(result['signed_toward_slot_mm'], 20)
        self.assertAlmostEqual(result['extra_slot_displacement_mm'], 0)
        self.assertAlmostEqual(result['release_height_mm'], 40)

    def test_last15_window_excludes_earlier_large_error(self):
        pred = self.ref.copy()
        pred[0, 0] = .2
        pred[3:18, 0] = np.linspace(0, .03, 15)
        result = self.measure(pred, np.array([1., 0., 0.]))
        self.assertAlmostEqual(result['whole_peak_mm'], 200)
        self.assertAlmostEqual(result['near_peak_mm'], 30)
        self.assertAlmostEqual(result['positive_slot_error_mm'], 15)
        self.assertAlmostEqual(result['extra_slot_displacement_mm'], 30)

    def test_missing_open_is_censored_and_threshold_sensitive(self):
        pred = self.ref.copy()
        pred[:, 5] = 30
        result = self.measure(pred)
        self.assertEqual(result['contains_open_25'], 1)
        self.assertEqual(result['contains_open_35'], 0)
        self.assertTrue(np.isnan(result['first_open_delay_frames']))
        self.assertTrue(np.isnan(result['open_planar_vs_demo_release_mm']))
        self.assertEqual(result['gt_sustained_open'], 1)
        self.assertEqual(result['gt_open_post_frames'], 2)
        pred[:2, 5] = 40
        result = self.measure(pred)
        self.assertEqual(result['contains_open_35'], 1)
        self.assertEqual(result['sustained_open_35'], 0)

    def test_bootstrap_preserves_episode_clusters_and_color_macro(self):
        clustered = pd.DataFrame({'episode':[0,0,1,1], 'color':['Red','Blue']*2, 'delta':[-1.]*4})
        self.assertEqual(bootstrap_delta(clustered, 'delta', np.random.default_rng(0), 100), (-1.,-1.,-1.))
        unequal = pd.DataFrame({'episode':[0,1,2,3], 'color':['Red']*3+['Blue'], 'delta':[-1.,-1.,-1.,-3.]})
        self.assertEqual(bootstrap_delta(unequal, 'delta', np.random.default_rng(0), 100), (-2.,-2.,-2.))


if __name__ == '__main__':
    unittest.main()
