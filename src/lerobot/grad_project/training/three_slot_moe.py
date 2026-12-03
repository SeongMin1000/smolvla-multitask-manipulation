"""Action FFN upcycling for the Panda experiment, following SmolVLA-MoE v1, eq. 4–14."""
from copy import deepcopy

import torch
from torch import nn


SPEC = {
    "implementation": "smolvla-moe-v1-equation-11",
    "experts": 4,
    "top_k": 1,
    "layer_interval": 1,
    "shared_weight": 0.3,
    "init_noise": 0.02,
    "balance_weight": 0.01,
    "router_init": "pytorch_linear_default_no_bias",
    "scaler_init": "zeros_no_bias",
}


class RoutedFFN(nn.Module):
    def __init__(self, dense):
        super().__init__()
        self.shared = dense
        self.experts = nn.ModuleList(deepcopy(dense) for _ in range(SPEC["experts"]))
        weight = dense.gate_proj.weight
        options = dict(bias=False, dtype=weight.dtype, device=weight.device)
        self.router = nn.Linear(weight.shape[1], len(self.experts), **options)
        self.scaler = nn.Linear(weight.shape[1], len(self.experts), **options)
        nn.init.zeros_(self.scaler.weight)
        with torch.no_grad():
            for expert in self.experts:
                for parameter in expert.parameters():
                    noise = torch.randn_like(parameter) * (SPEC["init_noise"] * parameter.std())
                    parameter.add_(noise)
        self.routing_stats = None

    def forward(self, x):
        tokens = x.reshape(-1, x.shape[-1])
        logits = self.router(tokens).float()
        selected = logits.argmax(dim=-1)
        # The paper normalizes *after* top-k. For k=1 that weight is exactly 1.
        scale = 1 + self.scaler(tokens).gather(1, selected[:, None])
        shared = self.shared(tokens)
        routed = torch.zeros_like(shared)
        for index, expert in enumerate(self.experts):
            ids = torch.where(selected == index)[0]
            if ids.numel():
                values = expert(tokens.index_select(0, ids)) * scale.index_select(0, ids)
                routed.index_copy_(0, ids, values.to(routed.dtype))
        if self.training:
            counts = (selected[:, None] == torch.arange(len(self.experts), device=x.device)).sum(0)
            self.routing_stats = (counts, logits.softmax(-1).sum(0))
        return (SPEC["shared_weight"] * shared + routed).reshape_as(x)


def install(action_expert):
    device = next(action_expert.parameters()).device
    # Initialization of extra parameters must not shift the baseline flow noise stream.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        for layer in action_expert.layers:
            layer.mlp = RoutedFFN(layer.mlp)


def take_stats(layers):
    """Consume sums immediately after one microbatch, one row per action FFN."""
    counts, probabilities = zip(*(layer.mlp.routing_stats for layer in layers), strict=True)
    for layer in layers:
        layer.mlp.routing_stats = None
    return torch.stack(counts), torch.stack(probabilities)


def balance_contribution(probability_sum, counts):
    """Differentiable portion from this microbatch using whole-update counts."""
    totals = counts.sum(-1, keepdim=True)
    return counts.shape[-1] * ((counts / totals) * (probability_sum / totals)).sum(-1).mean()


def effective_batch_counts(policy, layers, batches):
    # f_i in Eq. 13 is discrete. Get it without retaining three vision graphs.
    # Replay identical training noise/timesteps in the subsequent differentiated forwards.
    counts = []
    with torch.random.fork_rng(devices=[next(policy.parameters()).device]), torch.no_grad():
        for batch in batches:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                policy(batch)
            selection, _ = take_stats(layers)
            counts.append(selection)
    return torch.stack(counts).sum(0)
