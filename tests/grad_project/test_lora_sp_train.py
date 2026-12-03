import numpy as np
import pytest
import torch

from lerobot.grad_project.training.lora_sp_train import FrameBatches, learning_rate, microbatch_weights


def test_padding_weighted_microbatches_match_native_valid_action_loss_and_gradient():
    counts = torch.tensor([50.0, 2.0, 37.0, 1.0, 50.0])
    parameter = torch.tensor(0.8, requires_grad=True)
    targets = torch.tensor([0.0, 9.0, 2.0, -7.0, 0.5])
    full = ((parameter - targets).square() * counts).sum() / counts.sum()
    reference = torch.autograd.grad(full, parameter)[0]
    total, auxiliary_fraction = 0.0, 0.0
    for first in range(0, 5, 2):
        last = min(5, first + 2)
        weights, fraction = microbatch_weights(counts, first, last)
        loss = ((parameter - targets[first:last]).square() * weights).sum()
        total += float(loss.detach())
        auxiliary_fraction += fraction
        loss.backward()
    assert total == pytest.approx(float(full.detach()), rel=1e-6)
    torch.testing.assert_close(parameter.grad, reference)
    assert auxiliary_fraction == pytest.approx(1.0)


def test_resume_sampler_preserves_future_frame_batches_and_exclusions():
    eligible = np.arange(100, 200)
    full = list(FrameBatches(eligible, 1000, 10, 16))
    resumed = list(FrameBatches(eligible, 1000, 10, 16, start=4))
    assert resumed == full[4:]
    assert all(len({r[2] for r in batch}) == 16 for batch in full)
    assert all(100 <= r[2] < 200 for batch in full for r in batch)
    assert full != list(FrameBatches(eligible, 1001, 10, 16))


def test_schedule_has_nonzero_first_update_and_declared_endpoints():
    values = [learning_rate(s, 10000, 500, 1e-4, 1e-5) for s in (1, 500, 501, 10000)]
    assert 0 < values[0] < values[1]
    assert values[1] == 1e-4
    assert values[1] > values[2] > values[3]
    assert values[3] == pytest.approx(1e-5)


def test_empty_valid_actions_rejected():
    with pytest.raises(ValueError, match="No valid actions"):
        microbatch_weights(torch.zeros(3), 0, 2)
