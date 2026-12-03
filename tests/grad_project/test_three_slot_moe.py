"""Independent dense reference for the sparse train/inference path (paper equations 7–14)."""
from copy import deepcopy

import torch
from torch import nn

from lerobot.grad_project.training.three_slot_moe import SPEC, RoutedFFN, balance_contribution, take_stats


class TinyFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(4, 8, bias=False)
        self.up_proj = nn.Linear(4, 8, bias=False)
        self.down_proj = nn.Linear(8, 4, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def test_sparse_outputs_gradients_and_cross_task_balance():
    torch.manual_seed(83)
    original = TinyFFN()
    layer = nn.Module()
    layer.mlp = sparse = RoutedFFN(original)
    with torch.no_grad():
        sparse.router.weight.copy_(torch.eye(4))
        sparse.scaler.weight.uniform_(-0.2, 0.2)
    assert torch.equal(original.gate_proj.weight, sparse.shared.gate_proj.weight)
    assert not torch.equal(original.gate_proj.weight, sparse.experts[0].gate_proj.weight)
    reference = deepcopy(sparse)
    # Each microbatch is imbalanced. Using the three independent products of
    # means gives a different loss from the product for the effective batch.
    x = torch.eye(4)[[0, 0, 1, 2, 1, 3]].reshape(3, 2, 4).requires_grad_()
    y = x.detach().clone().requires_grad_()
    stats, outputs = [], []
    for part in x.split(1):
        outputs.append(sparse(part))
        stats.append(take_stats([layer]))
    actual = torch.cat(outputs)
    counts = torch.stack([counts for counts, _ in stats]).sum(0)
    balance = sum(balance_contribution(probs, counts) for _, probs in stats)
    fractions = counts / counts.sum(-1, keepdim=True)
    logits = reference.router(y)
    scores, ids = logits.topk(1)
    indices = ids.unsqueeze(-1).expand(-1, -1, -1, 4)
    selected = torch.stack([expert(y) for expert in reference.experts], dim=-2).gather(-2, indices)
    weights = scores.softmax(-1) + reference.scaler(y).gather(-1, ids)
    expected = 0.3 * reference.shared(y) + (weights.unsqueeze(-1) * selected).squeeze(-2)
    frequency = torch.tensor([2., 2., 1., 1.]) / 6
    reference_balance = 4 * (frequency * logits.softmax(-1).mean((0, 1))).sum()
    torch.testing.assert_close(fractions[0], frequency)
    torch.testing.assert_close(balance, reference_balance)
    torch.testing.assert_close(actual, expected)
    assert torch.autograd.grad(actual.sum(), sparse.router.weight, allow_unused=True, retain_graph=True)[0] is None
    (actual.square().mean() + SPEC["balance_weight"] * balance).backward()
    (expected.square().mean() + 0.01 * reference_balance).backward()
    torch.testing.assert_close(x.grad, y.grad)
    for (name, a), (_, b) in zip(sparse.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, msg=name)
    assert sparse.router.weight.grad.norm() > 0 and sparse.scaler.weight.grad.norm() > 0
    sparse.eval()
    torch.testing.assert_close(sparse(x), actual)
    assert sparse.routing_stats is None
