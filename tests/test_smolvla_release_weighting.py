import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'project/scripts/train'))
from train_smolvla_release_weighted_pilot import release_weights,weighted_loss_sum


class ReleaseWeightingTest(unittest.TestCase):
    def test_landmark_window_inclusive_and_missing_is_neutral(self):
        expected=np.ones(25,np.float32);expected[6:23]=4
        np.testing.assert_array_equal(release_weights(0,25,20,4),expected)
        np.testing.assert_array_equal(release_weights(10,8,None,4),np.ones(8))
        np.testing.assert_array_equal(release_weights(0,25,20,1),np.ones(25))

    def test_masking_and_weight_one_equal_valid_mean(self):
        losses=torch.tensor([[[1.,3.],[100.,100.]],[[5.,7.],[9.,11.]]])
        valid=torch.tensor([[True,False],[True,True]])
        total,mass=weighted_loss_sum(losses,torch.ones(2,2),valid)
        self.assertAlmostEqual(float(total/mass),6.)

    def test_accumulated_gradient_matches_independent_numpy_formula(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(4,5,6));y=rng.normal(size=(4,5,6))
        valid=np.array([[1,1,1,1,1],[1,1,0,0,0],[1,1,1,1,0],[1,1,1,0,0]],bool)
        weights=np.array([[1,1,4,4,4],[4,4,4,1,1],[1,1,1,4,4],[1,4,4,4,4]],float)
        denominator=(weights*valid).sum()*6
        expected=(2*(weights*valid)[...,None]*x*(.3*x-y)).sum()/denominator
        parameter=torch.tensor(.3,dtype=torch.float64,requires_grad=True)
        total_gradient=0.
        for start,stop in [(0,2),(2,4)]:
            loss=(parameter*torch.tensor(x[start:stop])-torch.tensor(y[start:stop]))**2
            numerator,_=weighted_loss_sum(loss,torch.tensor(weights[start:stop]),torch.tensor(valid[start:stop]))
            total_gradient+=float(torch.autograd.grad(numerator/denominator,parameter)[0])
        self.assertAlmostEqual(total_gradient,expected,places=12)


if __name__=='__main__':unittest.main()
