"""Native entry parity, ten-step differentiation and strict preflight scope."""

from types import SimpleNamespace

import pytest
import torch

from lerobot.grad_project.training.final_chunk_preflight import native_final, run, save_forecasts


class DummyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.2))
        self.config = SimpleNamespace(
            num_steps=10, chunk_size=50, use_cache=True, adapt_to_pi_aloha=False, rtc_config=None
        )
        self.seen = []

    def _get_action_chunk(self, batch, noise):
        self.seen.append(set(batch))
        x = noise
        for _ in range(10):
            x = x - 0.1 * (x * self.weight + batch["observation.state"])
        return x


def test_exact_undecorated_native_loop_keeps_gradient_to_model():
    policy = DummyPolicy()
    b = {"observation.state": torch.tensor(0.1), "action": torch.tensor(99.0)}
    noise = torch.ones(1, 50, 6)
    with torch.no_grad():
        expected = policy._get_action_chunk({"observation.state": b["observation.state"]}, noise)
    actual = native_final(policy, b, noise)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward()
    assert policy.weight.grad is not None and policy.weight.grad.abs() > 0
    assert "action" not in policy.seen[-1]


def test_target_action_taint_does_not_change_generated_chunk():
    p = DummyPolicy()
    noise = torch.ones(1, 50, 6)
    a = native_final(
        p,
        {
            "observation.state": torch.tensor(0.1),
            "action": torch.tensor(1.0),
            "action_is_pad": torch.ones(50),
        },
        noise,
    )
    b = native_final(p, {"observation.state": torch.tensor(0.1), "action": torch.tensor(-999.0)}, noise)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert "action_is_pad" not in p.seen[-2]


def test_all_ten_computation_steps_affect_final_gradient():
    p = DummyPolicy()
    noise = torch.ones(1, 50, 6)
    out = native_final(p, {"observation.state": torch.tensor(0.1)}, noise)
    gradient = torch.autograd.grad(out.sum(), p.weight)[0]
    eps = 0.001
    with torch.no_grad():
        p.weight += eps
        plus = native_final(p, {"observation.state": torch.tensor(0.1)}, noise).sum()
        p.weight -= 2 * eps
        minus = native_final(p, {"observation.state": torch.tensor(0.1)}, noise).sum()
    torch.testing.assert_close(gradient, (plus - minus) / (2 * eps), rtol=0.001, atol=0.001)


def test_rejects_changed_sampler_and_long_update_requests():
    p = DummyPolicy()
    p.config.num_steps = 4
    with pytest.raises(ValueError):
        native_final(p, {}, torch.ones(1, 50, 6))
    with pytest.raises(ValueError):
        run(None, None, updates=5)


def test_training_and_probe_forecasts_are_both_retained(tmp_path):
    import numpy as np

    path = tmp_path / "A_4_native_actions.npz"
    save_forecasts(path, {"0": np.ones((1, 50, 6))})
    save_forecasts(path, {"10": np.zeros((1, 50, 6))})
    with np.load(path) as saved:
        assert set(saved.files) == {"0", "10"}
        assert saved["0"].sum() == 300
    with pytest.raises(ValueError):
        save_forecasts(path, {"0": np.zeros((1, 50, 6))})
