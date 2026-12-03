"""Input-conditioned shared LoRA-SP bank for the local SmolVLA architecture.

Independent implementation of arXiv:2603.07404. ``paper`` selects the smallest
nonnegative-score prefix reaching the energy target. ``upstream`` retains the
signed-score selection in public commit dfbf57d1fae902a3796e4d6b76823ce49331b9be.
They are different algorithms: neither equivalence nor paper-result reproduction
is implied. Both keep one shared bank, without task-specific checkpoints.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "out_proj")


@dataclass(frozen=True)
class LoRASPConfig:
    rank: int = 128
    alpha: float = 256.0
    energy_target: float = 0.9
    routing_rule: str = "paper"
    targets: tuple[str, ...] = TARGETS

    def __post_init__(self):
        if self.rank < 1 or not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Positive rank and finite positive alpha required")
        if not 0 < self.energy_target <= 1 or self.routing_rule not in {"paper", "upstream"}:
            raise ValueError("Energy must be in(0,1]; routing_rule must be paper/upstream")
        if not self.targets:
            raise ValueError("At least one target suffix is required")


def select_mask(scores: Tensor, energy_target: float, rule: str = "paper") -> Tensor:
    if not 0 < energy_target <= 1 or scores.ndim < 1 or scores.shape[-1] < 1:
        raise ValueError("Invalid score shape or energy target")
    values, indices = scores.float().sort(dim=-1, descending=True)
    energy = values.square()
    cumulative = energy.cumsum(-1)
    total = energy.sum(-1, keepdim=True)
    if rule == "paper":
        # Include the vector that crosses the threshold. At eta1 retain all vectors.
        mask = cumulative - energy < energy_target * total
        if energy_target == 1:
            mask = torch.ones_like(mask)
    elif rule == "upstream":
        mask = cumulative <= energy_target * total
    else:
        raise ValueError("Unknown routing rule")
    mask[..., 0] = True
    result = torch.zeros_like(mask)
    return result.scatter(-1, indices, mask)


class LoRASPLinear(nn.Module):
    def __init__(self, base: nn.Linear, config: LoRASPConfig):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRASPLinear wraps nn.Linear")
        self.base, self.adapter_config = base, config
        self.base.requires_grad_(False)
        # FP32 trainable bank, independent of the frozen base's storage dtype.
        self.V = nn.Parameter(torch.empty(config.rank, base.in_features, device=base.weight.device))
        self.U = nn.Parameter(torch.zeros(base.out_features, config.rank, device=base.weight.device))
        self.router = nn.Linear(base.in_features, config.rank, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.V, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.router.weight, a=math.sqrt(5))
        self.collect_aux = False
        self.auxiliary = None

    @property
    def weight(self):
        # SmolVLMWithExpert reads q/k/v/o_proj.weight.dtype before calling forward.
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x: Tensor) -> Tensor:
        base = self.base(x)
        logits = self.router(x).float()
        scores = F.softplus(logits) if self.adapter_config.routing_rule == "paper" else logits
        mask = select_mask(scores, self.adapter_config.energy_target, self.adapter_config.routing_rule)
        selected = scores * mask
        update = F.linear(F.linear(x, self.V) * selected, self.U)
        if self.collect_aux:
            selected_energy = (scores.square() * mask).sum()
            total_energy = scores.square().sum().clamp_min(1e-9)
            probabilities = (selected if self.adapter_config.routing_rule == "upstream" else logits).softmax(
                -1
            )
            dimensions = tuple(range(probabilities.ndim - 1))
            mean_probability = probabilities.mean(dim=dimensions) if dimensions else probabilities
            frequency = F.one_hot(probabilities.argmax(-1), self.adapter_config.rank).float()
            frequency = frequency.mean(dim=dimensions) if dimensions else frequency
            balance = self.adapter_config.rank * (mean_probability * frequency.detach()).sum()
            # Use the standard finite z-loss for the paper port. Preserve the public
            # expression in upstream mode, including its need for finite-value checks.
            log_z = logits.logsumexp(-1)
            z = (
                log_z.clamp(-1, 10).log1p().mean()
                if self.adapter_config.routing_rule == "upstream"
                else log_z.square().mean()
            )
            self.auxiliary = {
                "spectral": 1 - selected_energy / total_energy,
                "balance": balance,
                "z": z,
                "active_rank": mask.float().sum(-1).mean().detach(),
                "retained_score_energy": (selected_energy / total_energy).detach(),
            }
        return base + (self.adapter_config.alpha / self.adapter_config.rank * update).to(base.dtype)


def adapters(policy: nn.Module) -> dict[str, LoRASPLinear]:
    return {name: module for name, module in policy.named_modules() if isinstance(module, LoRASPLinear)}


def inject(policy: nn.Module, config: LoRASPConfig) -> dict:
    if adapters(policy):
        raise ValueError("Policy already has LoRA-SP adapters")
    targets = [
        (name, module)
        for name, module in policy.named_modules()
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in config.targets
    ]
    if not targets:
        raise ValueError("No matching linear modules")
    policy.requires_grad_(False)
    for name, module in targets:
        parent_name, _, child = name.rpartition(".")
        parent = policy.get_submodule(parent_name) if parent_name else policy
        setattr(parent, child, LoRASPLinear(module, config))
    groups = {}
    for name, layer in adapters(policy).items():
        group = (
            "vision" if ".vision_model." in name else "action_expert" if ".lm_expert." in name else "language"
        )
        item = groups.setdefault(group, {"modules": 0, "trainable_elements": 0})
        item["modules"] += 1
        item["trainable_elements"] += sum(p.numel() for p in layer.parameters() if p.requires_grad)
    return {
        "modules": len(targets),
        "groups": groups,
        "trainable_elements": sum(p.numel() for p in policy.parameters() if p.requires_grad),
        "total_elements": sum(p.numel() for p in policy.parameters()),
        "module_names": [name for name, _ in targets],
    }


def collect_auxiliary(policy: nn.Module, enabled: bool) -> None:
    for layer in adapters(policy).values():
        layer.collect_aux, layer.auxiliary = enabled, None


def auxiliary_loss(policy: nn.Module) -> tuple[Tensor, dict]:
    states = [layer.auxiliary for layer in adapters(policy).values() if layer.auxiliary is not None]
    if not states:
        raise ValueError("No captured adapter forward; enable collect_auxiliary before the training forward")
    mean = {key: torch.stack([s[key] for s in states]).mean() for key in states[0]}
    loss = 0.01 * mean["spectral"] + 0.001 * (mean["balance"] + mean["z"])
    return loss, {key: float(value.detach()) for key, value in mean.items()}


def save_checkpoint(
    policy: nn.Module, directory: Path, config: LoRASPConfig, preprocessor, postprocessor
) -> None:
    """One complete model.safetensors including base/bank/router, plus processors."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    names = list(adapters(policy))
    if not names:
        raise ValueError("No adapter modules to save")
    collect_auxiliary(policy, False)
    policy.save_pretrained(directory)
    preprocessor.save_pretrained(directory)
    postprocessor.save_pretrained(directory)
    metadata = {
        "format_version": 1,
        "config": dataclasses.asdict(config),
        "module_names": names,
        "loader": "lerobot.grad_project.training.lora_sp.load_checkpoint",
        "cannot_dense_merge": "Input-conditioned weights require the custom loader at inference.",
        "paper_result_reproduction": False,
    }
    (directory / "lora_sp.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_checkpoint(directory: Path, device: str = "cpu"):
    from safetensors.torch import load_model

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    directory = Path(directory)
    metadata = json.loads((directory / "lora_sp.json").read_text())
    if metadata["format_version"] != 1:
        raise ValueError("Unknown LoRA-SP checkpoint format")
    config = PreTrainedConfig.from_pretrained(directory)
    config.device = "cpu"
    policy = SmolVLAPolicy(config).float()
    values = metadata["config"]
    values["targets"] = tuple(values["targets"])
    inject(policy, LoRASPConfig(**values))
    if list(adapters(policy)) != metadata["module_names"]:
        raise ValueError("Module layout changed")
    load_model(policy, directory / "model.safetensors", strict=True, device="cpu")
    return policy.to(device).eval()
