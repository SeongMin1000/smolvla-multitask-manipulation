import copy

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from lerobot.grad_project.training.lora_sp import (
    LoRASPConfig,
    LoRASPLinear,
    adapters,
    auxiliary_loss,
    collect_auxiliary,
    inject,
    select_mask,
)


def test_paper_selection_includes_the_vector_that_crosses_energy_target():
    scores = torch.tensor([[0.8, 0.5, 0.1]])
    assert select_mask(scores, 0.9, "paper").tolist() == [[True, True, False]]
    assert select_mask(scores, 0.9, "upstream").tolist() == [[True, False, False]]
    energy = scores.square()
    assert float((energy * select_mask(scores, 0.9, "upstream")).sum() / energy.sum()) < 0.9


def test_paper_random_inputs_retain_the_requested_score_energy_with_minimal_rank():
    scores = torch.rand(50, 32, generator=torch.Generator().manual_seed(1))
    mask = select_mask(scores, 0.9)
    retained = (scores.square() * mask).sum(-1)
    total = scores.square().sum(-1)
    assert bool((retained >= 0.9 * total - 1e-6).all())
    smallest_selected = scores.masked_fill(~mask, float("inf")).amin(-1).square()
    assert bool((retained - smallest_selected < 0.9 * total + 1e-6).all())
    assert bool(select_mask(scores, 1).all())
    assert select_mask(torch.zeros(1, 4), 0.9).sum() == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rank": 0},
        {"alpha": -1},
        {"energy_target": 0},
        {"energy_target": float("nan")},
        {"routing_rule": "other"},
        {"targets": ()},
    ],
)
def test_invalid_adapter_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        LoRASPConfig(**kwargs)


def test_zero_initialized_bank_preserves_base_prediction_and_weight_interface():
    base = nn.Linear(7, 5)
    original = copy.deepcopy(base)
    wrapped = LoRASPLinear(base, LoRASPConfig(rank=4, alpha=8))
    x = torch.randn(2, 3, 7)
    assert torch.equal(original(x), wrapped(x))
    assert wrapped.weight is base.weight and wrapped.bias is base.bias
    assert wrapped.in_features == 7 and wrapped.out_features == 5
    assert wrapped.auxiliary is None


@pytest.mark.parametrize("rule", ["paper", "upstream"])
def test_factorized_update_matches_explicit_input_conditioned_dense_matrix(rule):
    wrapped = LoRASPLinear(nn.Linear(4, 3), LoRASPConfig(rank=2, alpha=4, routing_rule=rule))
    with torch.no_grad():
        wrapped.U.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0], [-1.0, 2.0]]))
    x = torch.randn(2, 3, 4)
    actual = wrapped(x)
    expected = []
    for sample in x.reshape(-1, 4):
        scores = wrapped.router(sample)
        scores = F.softplus(scores) if rule == "paper" else scores
        selected = scores * select_mask(scores, 0.9, rule)
        update = wrapped.U @ torch.diag(selected) @ wrapped.V
        expected.append(F.linear(sample, wrapped.base.weight, wrapped.base.bias) + 2 * update @ sample)
    torch.testing.assert_close(actual, torch.stack(expected).reshape(2, 3, 3))


def test_shared_injection_freezes_base_and_updates_adapter_without_task_ids():
    policy = nn.ModuleDict({"q_proj": nn.Linear(4, 3), "other": nn.Linear(3, 2)})
    result = inject(policy, LoRASPConfig(rank=2, alpha=4))
    assert result["modules"] == 1
    layer = adapters(policy)["q_proj"]
    assert not layer.base.weight.requires_grad and not policy["other"].weight.requires_grad
    collect_auxiliary(policy, True)
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        predicted = layer(torch.randn(2, 3, 4))
        aux, stats = auxiliary_loss(policy)
        loss = predicted.square().mean() + aux
        loss.backward()
        assert torch.isfinite(loss) and layer.base.weight.grad is None
        optimizer.step()
    assert layer.U.abs().sum() > 0
    assert 1 <= stats["active_rank"] <= 2
    collect_auxiliary(policy, False)
    assert layer.auxiliary is None
    with pytest.raises(ValueError):
        auxiliary_loss(policy)
    with pytest.raises(ValueError):
        inject(policy, LoRASPConfig())


def test_adapter_state_round_trip_has_strict_matching_keys():
    a = nn.ModuleDict({"q_proj": nn.Linear(4, 3)})
    b = copy.deepcopy(a)
    cfg = LoRASPConfig(rank=2)
    inject(a, cfg)
    inject(b, cfg)
    with torch.no_grad():
        a["q_proj"].U.normal_()
    b.load_state_dict(a.state_dict(), strict=True)
    x = torch.randn(2, 3, 4)
    assert torch.equal(a["q_proj"](x), b["q_proj"](x))
