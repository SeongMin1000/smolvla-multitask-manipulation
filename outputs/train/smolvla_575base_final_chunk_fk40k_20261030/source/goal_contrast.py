"""Train-only, context-to-future goal matching; native SmolVLA remains unchanged."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Sampler

COLORS = ("Red", "Yellow", "Wood", "Green", "Blue")
EMBEDDING = "model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight"
GOAL_REGION = (160, 160, 460, 390)


def mask_goal_background(image):
    """Fixed training-goal ROI, without moving any pixel or current policy input."""
    if tuple(image.shape) != (3, 480, 640) or image.dtype != torch.uint8:
        raise ValueError("Expected native uint8 Top frame")
    x0, y0, x1, y1 = GOAL_REGION
    masked = torch.full_like(image, 128)
    masked[:, y0:y1, x0:x1] = image[:, y0:y1, x0:x1]
    return masked


def freeze_embeddings(policy):
    named = dict(policy.named_parameters())
    if EMBEDDING not in named or tuple(named[EMBEDDING].shape) != (49280, 960):
        raise ValueError("Unexpected parent embedding layout")
    named[EMBEDDING].requires_grad_(False)
    return sum(p.numel() for p in policy.parameters() if p.requires_grad)


class ContextQuery(nn.Module):
    """Hook last context norm, take actual state token (attends images/language).

    Query has no access to future/action targets. Hook is disabled for ordinary
    inference. This does not modify the policy state_dict or native forward.
    """

    def __init__(self, policy, dimension=256):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(960), nn.Linear(960, dimension))
        self.active = False
        self.indices = None
        self.hidden = None
        self.handles = [
            policy.model.vlm_with_expert.get_vlm_model().text_model.norm.register_forward_hook(
                self._capture_hidden
            ),
        ]

    def _capture_hidden(self, module, args, output):
        if self.active:
            if self.indices is None or len(self.indices) != len(output):
                raise RuntimeError("Explicit state-token indices are required")
            self.hidden = output[torch.arange(len(output), device=output.device), self.indices]

    def set_indices(self, indices):
        self.indices = indices
        self.hidden = None
        self.active = True

    def query(self):
        if self.hidden is None:
            raise RuntimeError("Native context capture failed")
        return F.normalize(self.projection(self.hidden.float()), dim=-1)

    def clear(self):
        self.active = False
        self.hidden = None
        self.indices = None

    def close(self):
        self.clear()
        for handle in self.handles:
            handle.remove()


class PrefixCapture:
    """Trainer-only embed_prefix wrapper records exact masks without another pass."""

    def __init__(self, policy, query):
        self.model, self.query = policy.model, query
        self.original = self.model.embed_prefix

        def wrapped(*args, **kwargs):
            result = self.original(*args, **kwargs)
            if query.active:
                masks = result[1]
                positions = torch.arange(masks.shape[1], device=masks.device).expand_as(masks)
                query.indices = positions.masked_fill(~masks, -1).max(dim=1).values
            return result

        self.model.embed_prefix = wrapped

    def close(self):
        self.model.embed_prefix = self.original


def goal_loss(correct, swapped, own_goal, other_goal, temperature=0.1):
    if temperature <= 0 or correct.shape != swapped.shape or correct.shape != own_goal.shape:
        raise ValueError("Invalid contrastive shape or temperature")
    positive = (correct * own_goal).sum(-1)
    wrong_goal = (correct * other_goal).sum(-1)
    wrong_language = (swapped * own_goal).sum(-1)
    loss = 0.5 * (
        F.softplus((wrong_goal - positive) / temperature)
        + F.softplus((wrong_language - positive) / temperature)
    )
    return loss, {
        "positive": positive.detach(),
        "goal_margin": (positive - wrong_goal).detach(),
        "language_margin": (positive - wrong_language).detach(),
    }


def spatial_goal(tokens, projection):
    """Keep spatial order, use frozen seeded orthogonal target projection."""
    side = math.isqrt(tokens.shape[1])
    if side * side != tokens.shape[1]:
        raise ValueError("Image connector tokens must form a square spatial grid")
    grid = tokens.float().transpose(1, 2).reshape(len(tokens), tokens.shape[-1], side, side)
    pooled = F.adaptive_avg_pool2d(grid, (4, 4)).flatten(1)
    return F.normalize(pooled @ projection.to(pooled), dim=-1)


class PairedBatches(Sampler):
    """8 uniform frames +4 color/event-matched task pairs; identical OFF/ON."""

    def __init__(self, eligible, annotations, seed, steps, start=0):
        self.eligible = np.asarray(eligible)
        self.annotations = annotations
        self.seed, self.steps, self.start = seed, steps, start
        self.groups = {
            (color, task): [r for r in annotations if r["color"] == color and r["task"] == task]
            for color in COLORS
            for task in (0, 1)
        }
        if any(not group for group in self.groups.values()):
            raise ValueError("Each color/task needs at least one reviewed placement")

    def __len__(self):
        return self.steps - self.start

    def __iter__(self):
        for step in range(self.start + 1, self.steps + 1):
            rng = np.random.default_rng(self.seed + step)
            general = rng.choice(self.eligible, 8, replace=False)
            requests = [(step, pos, int(index), -1) for pos, index in enumerate(general)]
            # Five consecutive steps expose every color four times.
            colors = [COLORS[(step + j) % 5] for j in range(4)]
            for j, color in enumerate(colors):
                phase = (step + j) % 2
                for task in (0, 1):
                    group = self.groups[color, task]
                    record = group[int(rng.integers(len(group)))]
                    low, high = record["transport"] if phase == 0 else record["pre_release"]
                    frame = int(rng.integers(low, high + 1))
                    requests.append((step, len(requests), record["offset"] + frame, record["episode"]))
            yield requests
