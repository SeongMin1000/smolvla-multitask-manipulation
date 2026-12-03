"""Exact endpoints, extrapolation and invalid-input protection for CAG."""

import pytest
import torch

from lerobot.grad_project.inference.tfcag import mix_action_chunks


@pytest.mark.parametrize("scale", [0.0, 1.0])
def test_exact_endpoints_and_no_input_mutation(scale):
    cond = torch.tensor([[[2.0, 4.0]]])
    null = torch.tensor([[[1.0, 1.0]]])
    result = mix_action_chunks(cond, null, scale)
    expected = cond if scale == 1 else null
    assert torch.equal(result, expected)
    result.zero_()
    assert torch.equal(cond, torch.tensor([[[2.0, 4.0]]]))
    assert torch.equal(null, torch.tensor([[[1.0, 1.0]]]))


def test_guidance_extrapolates_instead_of_averaging():
    cond = torch.tensor([[[2.0, 4.0]]])
    null = torch.tensor([[[1.0, 1.0]]])
    assert torch.equal(mix_action_chunks(cond, null, 1.5), torch.tensor([[[2.5, 5.5]]]))


@pytest.mark.parametrize("scale", [-1, float("nan"), float("inf")])
def test_invalid_scale(scale):
    with pytest.raises(ValueError, match="scale"):
        mix_action_chunks(torch.zeros(1, 2, 3), torch.zeros(1, 2, 3), scale)


def test_shape_and_dtype_must_match():
    with pytest.raises(ValueError, match="matching"):
        mix_action_chunks(torch.zeros(1, 2, 3), torch.zeros(1, 2, 4), 1.5)
    with pytest.raises(ValueError, match="dtypes"):
        mix_action_chunks(torch.zeros(1, 2, 3), torch.zeros(1, 2, 3, dtype=torch.float64), 1.5)


def test_nonfinite_branch_is_rejected_even_for_original_endpoint():
    with pytest.raises(ValueError, match="finite"):
        mix_action_chunks(torch.zeros(1, 2, 3), torch.full((1, 2, 3), float("nan")), 1)
