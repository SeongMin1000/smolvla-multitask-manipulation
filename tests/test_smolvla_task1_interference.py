import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'project/scripts/tools'))
from diagnose_smolvla_task1_slot_interference import slot_error_metrics


class SlotInterferenceMetricsTest(unittest.TestCase):
    def test_initial_offset_is_not_growing_drift(self):
        error=np.tile([2.,3.,0.],(15,1))
        result=slot_error_metrics(error,np.array([1.,0.,0.]))
        self.assertEqual(result['positive_slot_mm'],2.)
        self.assertEqual(result['excess_slotward_motion_mm'],0.)
        self.assertAlmostEqual(result['planar_rmse_mm'],np.sqrt(13))

    def test_signed_cancellation_does_not_hide_positive_error(self):
        error=np.zeros((10,3));error[:5,0]=-12;error[5:,0]=12
        result=slot_error_metrics(error,np.array([1.,0.,0.]))
        self.assertEqual(result['signed_slot_mm'],0.)
        self.assertEqual(result['positive_slot_mm'],6.)
        self.assertEqual(result['peak_positive_slot_mm'],12.)
        self.assertEqual(result['slot_ge10_3frames'],1.)
        self.assertEqual(result['excess_slotward_motion_mm'],24.)

    def test_isolated_threshold_crossings_are_not_sustained(self):
        error=np.zeros((8,3));error[[0,2,4],0]=10
        result=slot_error_metrics(error,np.array([1.,0.,0.]))
        self.assertEqual(result['slot_ge10'],1.)
        self.assertEqual(result['slot_ge10_3frames'],0.)
        self.assertEqual(result['slot_ge20'],0.)


if __name__=='__main__':unittest.main()
