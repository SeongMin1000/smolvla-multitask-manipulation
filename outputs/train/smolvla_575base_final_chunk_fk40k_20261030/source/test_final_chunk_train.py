"""Final-trajectory loss accumulation and isolation of the historical FM stream."""

from contextlib import nullcontext

import pytest
import torch

from lerobot.grad_project.training import final_chunk_train as trainer


def test_final_generation_noise_is_reproducible_without_consuming_global_rng():
    torch.manual_seed(194)
    before = torch.get_rng_state().clone()
    a = trainer.final_noise(1010, 3, 16)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(a, trainer.final_noise(1010, 3, 16))
    assert not torch.equal(a, trainer.final_noise(1010, 4, 16))
    assert a.shape == (16, 50, 32)


class ToyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.7))


def geometry(predicted, target, mask):
    count = mask.sum(1)
    loss = (((predicted - target).square().mean(-1)) * mask).sum(1) / count.clamp_min(1)
    return loss, count > 0, loss.detach().sqrt()


def native(policy, batch, noise):
    policy.eval()
    return policy.weight * noise + batch["observation.state"][:, None, :]


@pytest.mark.parametrize("microbatch", [1, 2, 4])
def test_final_loss_counts_active_scenes_once_and_preserves_fm_gradients(monkeypatch, microbatch):
    monkeypatch.setattr(trainer, "native_final", native)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: nullcontext())
    policy = ToyPolicy().train()
    noise = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2) / 24
    batch = {"action": torch.zeros(4, 3, 2), "observation.state": torch.ones(4, 2)}
    mask = torch.tensor([[1, 0, 0], [0, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    policy.weight.grad = torch.tensor(3.0)  # Accumulated historical FM gradient.
    expected = geometry(native(policy, batch, noise), batch["action"], mask)[0][mask.any(1)].mean()
    derivative = torch.autograd.grad(expected, policy.weight)[0]
    policy.train()
    result = trainer.final_backward(policy, geometry, batch, mask, noise, 0.12, microbatch)
    assert result["position_loss"] == pytest.approx(float(expected.detach()))
    torch.testing.assert_close(policy.weight.grad, 3 + 0.12 * derivative)
    assert policy.training


def test_off_and_empty_masks_cannot_change_preexisting_gradients(monkeypatch):
    monkeypatch.setattr(trainer, "native_final", native)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: nullcontext())
    policy = ToyPolicy().eval()
    policy.weight.grad = torch.tensor(2.5)
    batch = {"action": torch.zeros(2, 3, 2), "observation.state": torch.ones(2, 2)}
    mask = torch.ones(2, 3, dtype=torch.bool)
    trainer.final_backward(policy, geometry, batch, mask, torch.ones(2, 3, 2), 0)
    assert policy.weight.grad == 2.5
    assert not policy.training
    result = trainer.final_backward(policy, geometry, batch, mask & False, torch.ones(2, 3, 2), 1)
    assert result == {"position_loss": 0.0, "final_planar_rmse_mm": 0.0}
    assert policy.weight.grad == 2.5
