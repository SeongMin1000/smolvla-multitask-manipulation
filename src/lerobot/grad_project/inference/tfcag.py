"""Training-free, action-chunk-space CAG for one frozen policy.

Adaptation of Eq. (4), https://arxiv.org/abs/2602.17659. This module mixes
completed action chunks, not flow velocities. It does not implement a trained
vision-action prior, robot control, or a guarantee of language grounding.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def mix_action_chunks(conditional: Tensor, unconditional: Tensor, scale: float) -> Tensor:
    """Return ``unconditional + scale * (conditional - unconditional)``.

    Scale1 is the exact original chunk; scale0 is the exact null-instruction
    chunk. Both branches must use the same observation and initial noise.
    Inputs are neither modified nor clipped, including the gripper command.
    """
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Guidance scale must be finite and nonnegative")
    if conditional.shape != unconditional.shape or conditional.ndim != 3:
        raise ValueError("Expected two matching [batch, horizon, action] tensors")
    if conditional.device != unconditional.device or conditional.dtype != unconditional.dtype:
        raise ValueError("Branch devices and dtypes must match")
    if not conditional.is_floating_point():
        raise ValueError("Action chunks must be floating point")
    if not torch.isfinite(conditional).all() or not torch.isfinite(unconditional).all():
        raise ValueError("Branch predictions must be finite")
    if scale == 1:
        return conditional.clone()
    if scale == 0:
        return unconditional.clone()
    result = unconditional + scale * (conditional - unconditional)
    if not torch.isfinite(result).all():
        raise ValueError("Guided prediction is nonfinite")
    return result
