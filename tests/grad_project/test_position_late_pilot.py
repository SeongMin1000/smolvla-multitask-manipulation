"""Time-weight calculus, microbatch alignment, checkpoint identity and update caps."""

import pytest
import torch

from lerobot.grad_project.training.position_late_pilot import (
    TimedGeometry,
    late_multiplier,
    optimizer_identity,
    train,
)


def test_weight_preserves_high_noise_and_boosts_bounded_low_noise():
    times = torch.tensor([1.0, 0.75, 0.5, 0.4, 0.25, 0.125, 0.01, 0.0])
    expected = torch.tensor([1.0, 1.0, 1.0, 1.5625, 4.0, 16.0, 16.0, 16.0])
    torch.testing.assert_close(late_multiplier(times), expected)
    assert torch.isfinite(late_multiplier(times)).all()
    with pytest.raises(ValueError):
        late_multiplier(torch.tensor([float("nan")]))


class Geometry:
    def __call__(self, estimate, _target, mask):
        self.loss = estimate.square().sum(1)
        return self.loss, mask, torch.sqrt(self.loss.detach())


def test_a_is_exact_unweighted_loss_tensor():
    geometry = Geometry()
    estimate = torch.tensor([[1.0, 2.0]], requires_grad=True)
    wrapper = TimedGeometry(geometry, torch.tensor([0.1]), "A")
    result, _, _ = wrapper(estimate, None, torch.tensor([True]))
    assert result is geometry.loss
    assert wrapper.diagnostics()["mean_active_time_weight"] == 1


def test_b_weights_gradient_but_keeps_unweighted_diagnostics():
    x = torch.tensor([[2.0], [2.0]], requires_grad=True)
    wrapper = TimedGeometry(Geometry(), torch.tensor([1.0, 0.25]), "B")
    values, _, _ = wrapper(x, None, torch.tensor([True, True]))
    values.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[4.0], [16.0]]))
    assert wrapper.diagnostics()["unweighted_position_loss"] == 4
    assert wrapper.diagnostics()["mean_active_time_weight"] == 2.5


def test_weights_follow_microbatch_times_and_masked_samples():
    wrapper = TimedGeometry(Geometry(), torch.tensor([1.0, 0.5, 0.25, 0.125, 0.1]), "B")
    a, _, _ = wrapper(torch.ones(2, 1), None, torch.tensor([True, False]))
    b, _, _ = wrapper(torch.ones(3, 1), None, torch.tensor([True, True, False]))
    torch.testing.assert_close(a, torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(b, torch.tensor([4.0, 16.0, 16.0]))
    assert wrapper.diagnostics()["mean_active_time_weight"] == 7
    with pytest.raises(RuntimeError):
        wrapper(torch.ones(1, 1), None, torch.tensor([True]))


def test_optimizer_identity_includes_moments_and_global_step():
    state = {
        "state": {
            0: {
                "step": torch.tensor(40000.0),
                "exp_avg": torch.tensor([1.0, 2.0]),
                "exp_avg_sq": torch.tensor([3.0, 4.0]),
            }
        },
        "param_groups": [{"params": [0], "lr": 0.0000085}],
    }
    a = optimizer_identity(state)
    assert a["step_min"] == a["step_max"] == 40000
    state["state"][0]["exp_avg"][1] += 1
    assert a["tensor_sha256"] != optimizer_identity(state)["tensor_sha256"]


def test_authorized_update_caps_are_enforced_before_any_io():
    for updates, smoke in [(1001, False), (13, True), (0, False)]:
        with pytest.raises(ValueError):
            train(None, None, "B", updates, smoke)
