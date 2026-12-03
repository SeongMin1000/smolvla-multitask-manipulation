"""Analytic checks of the new full-FT gradient combination."""
import importlib.util
from pathlib import Path

import torch

PATH=Path(__file__).resolve().parents[1]/'project/scripts/train/train_smolvla_575_fullft_pcgrad_pair.py'
spec=importlib.util.spec_from_file_location('fullft_pair',PATH)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_off_retains_weighted_task_contributions():
    p=torch.nn.Parameter(torch.zeros(2))
    g1=torch.tensor([1.,2.])*.75
    g2=torch.tensor([-3.,1.])*.25
    info=module.assign_gradient([p],[g1],[g2],'OFF')
    torch.testing.assert_close(p.grad,g1+g2)
    assert info['projected']==0


def test_two_task_projection_uses_original_gradients():
    p=torch.nn.Parameter(torch.zeros(2))
    g1=torch.tensor([-2.,1.]);g2=torch.tensor([1.,0.])
    info=module.assign_gradient([p],[g1],[g2],'GLOBAL')
    torch.testing.assert_close(p.grad,torch.tensor([.2,1.4]))
    torch.testing.assert_close(g1,torch.tensor([-2.,1.]))
    torch.testing.assert_close(g2,torch.tensor([1.,0.]))
    assert info['projected']==1


def test_nonshared_gradients_and_aligned_tasks_are_retained():
    params=[torch.nn.Parameter(torch.zeros(2)) for _ in range(3)]
    a,b=torch.tensor([1.,2.]),torch.tensor([3.,4.])
    info=module.assign_gradient(params,[a,None,a],[b,b,None],'GLOBAL')
    for p,expected in zip(params,[a+b,b,a],strict=True):
        torch.testing.assert_close(p.grad,expected)
    assert info['projected']==0
