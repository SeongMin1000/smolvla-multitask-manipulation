"""Training-only command-space geometry supervision for native SmolVLA flow matching.

This is a one-step clean-action estimate at a sampled flow time, NOT a generated
ten-step action chunk or a closed-loop trajectory. No policy architecture changes.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from torch import nn

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def axis_rotation(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation, with derivatives in radians, including at zero."""
    axis = axis.to(angle)
    x, y, z = axis.unbind()
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    eye = torch.eye(3, dtype=angle.dtype, device=angle.device)
    return eye + angle.sin()[..., None, None] * skew + (1 - angle.cos())[..., None, None] * (skew @ skew)


class TorchFK(nn.Module):
    """Differentiable URDF base_link -> gripper_frame_link position, metres/degrees."""

    def __init__(self, urdf: Path):
        super().__init__()
        by_child = {j.find("child").attrib["link"]: j for j in ET.parse(urdf).getroot().findall("joint")}
        chain, link = [], "gripper_frame_link"
        while link in by_child:
            joint = by_child[link]
            chain.append(joint)
            link = joint.find("parent").attrib["link"]
        if link != "base_link":
            raise ValueError("URDF does not connect the requested frames")
        self.indices, names = [], []
        for i, joint in enumerate(reversed(chain)):
            origin = joint.find("origin")
            attrs = {} if origin is None else origin.attrib
            xyz = torch.tensor([float(v) for v in attrs.get("xyz", "0 0 0").split()], dtype=torch.float64)
            rpy = [float(v) for v in attrs.get("rpy", "0 0 0").split()]
            rotation = torch.eye(3, dtype=torch.float64)
            for axis, angle in zip(torch.eye(3, dtype=torch.float64), rpy, strict=True):
                rotation = axis_rotation(axis, torch.tensor(angle, dtype=torch.float64)) @ rotation
            index = None
            axis = torch.zeros(3, dtype=torch.float64)
            if joint.attrib["type"] in ("revolute", "continuous"):
                index = JOINTS.index(joint.attrib["name"])
                names.append(joint.attrib["name"])
                axis = torch.tensor(
                    [float(v) for v in joint.find("axis").attrib["xyz"].split()], dtype=torch.float64
                )
                axis = axis / torch.linalg.vector_norm(axis)
            elif joint.attrib["type"] != "fixed":
                raise ValueError("Unsupported URDF joint type")
            self.indices.append(index)
            self.register_buffer(f"origin_rotation_{i}", rotation)
            self.register_buffer(f"origin_xyz_{i}", xyz)
            self.register_buffer(f"axis_{i}", axis)
        if tuple(names) != JOINTS[:5]:
            raise ValueError(f"Unexpected joint order: {names}")

    def forward(self, degrees: torch.Tensor) -> torch.Tensor:
        if degrees.shape[-1] != 6:
            raise ValueError("Expected six physical command dimensions")
        rotation = torch.eye(3, dtype=degrees.dtype, device=degrees.device).expand(*degrees.shape[:-1], 3, 3)
        point = torch.zeros(*degrees.shape[:-1], 3, dtype=degrees.dtype, device=degrees.device)
        for i, index in enumerate(self.indices):
            point = point + (rotation @ getattr(self, f"origin_xyz_{i}").to(degrees)[..., None]).squeeze(-1)
            rotation = rotation @ getattr(self, f"origin_rotation_{i}").to(degrees)
            if index is not None:
                rotation = rotation @ axis_rotation(
                    getattr(self, f"axis_{i}"), degrees[..., index] * (math.pi / 180)
                )
        return point


class ActionUnnormalize(nn.Module):
    def __init__(self, processor: Path):
        super().__init__()
        from safetensors.torch import load_file

        steps = json.loads((processor / "policy_postprocessor.json").read_text())["steps"]
        step = next(s for s in steps if s["registry_name"] == "unnormalizer_processor")
        if step["config"]["norm_map"]["ACTION"] != "MEAN_STD":
            raise ValueError("Position supervision requires the locked MEAN_STD action normalizer")
        state = load_file(str(processor / step["state_file"]))
        self.eps = step["config"]["eps"]
        self.register_buffer("mean", state["action.mean"].float())
        self.register_buffer("std", state["action.std"].float())
        if self.mean.shape != (6,) or self.std.shape != (6,) or not bool((self.std > 0).all()):
            raise ValueError("Invalid physical action statistics")

    def forward(self, normalized):
        return normalized[..., :6] * (self.std.to(normalized) + self.eps) + self.mean.to(normalized)


def clean_estimate(actions, velocity, noise, times):
    """x_t - t*v(x_t,t); equals clean target exactly for target velocity noise-actions."""
    t = times[:, None, None].float()
    actions, velocity, noise = actions.float(), velocity[..., :6].float(), noise[..., :6].float()
    return t * noise + (1 - t) * actions - t * velocity


def phase_mask(raw, records, padding):
    """Match each future target frame, never the anchor alone or a distant endpoint."""
    by_episode = {r["episode"]: r for r in records}
    result = torch.zeros_like(padding, dtype=torch.bool)
    for i, (episode, frame) in enumerate(
        zip(raw["episode_index"].flatten().tolist(), raw["frame_index"].flatten().tolist(), strict=True)
    ):
        row = by_episode.get(int(episode))
        if row is None:
            continue
        future = int(frame) + torch.arange(padding.shape[1], device=padding.device)
        result[i] = (future >= row["transport"][0]) & (future <= row["goal"]) & ~padding[i]
    return result


class VelocityCapture:
    """Observe the native action projection without replacing any policy forward."""

    def __init__(self, policy):
        self.value = None
        self.active = False
        self.handle = policy.model.action_out_proj.register_forward_hook(self.capture)

    def capture(self, _module, _inputs, output):
        if self.active:
            if self.value is not None:
                raise RuntimeError("Previous flow output still held")
            self.value = output

    def clear(self):
        self.value = None

    def close(self):
        self.handle.remove()
        self.clear()


class PositionLoss(nn.Module):
    def __init__(self, plan):
        super().__init__()
        self.fk = TorchFK(Path(plan["urdf"]))
        self.unnormalize = ActionUnnormalize(Path(plan["processor"]))
        normal = torch.tensor(plan["table_plane_normal"], dtype=torch.float64)
        if not torch.isclose(normal.norm(), torch.tensor(1.0, dtype=torch.float64), atol=1e-8):
            raise ValueError("Table normal is not a unit vector")
        self.register_buffer("plane", torch.eye(3, dtype=torch.float64) - torch.outer(normal, normal))
        self.scale_m = float(plan["position_scale_m"])
        if self.scale_m <= 0:
            raise ValueError("Invalid position loss scale")

    def forward(self, estimate, target, mask):
        # All kinematics run FP32 even when the policy forward uses BF16.
        with torch.autocast(estimate.device.type, enabled=False):
            predicted = self.fk(self.unnormalize(estimate.float()))
            with torch.no_grad():
                truth = self.fk(self.unnormalize(target.float()))
            difference = (predicted - truth) @ self.plane.to(predicted)
            squared = difference.square().sum(-1)
            counts = mask.sum(1)
            sample_loss = (squared * mask).sum(1) / counts.clamp_min(1) / self.scale_m**2
            rmse = ((squared.detach() * mask).sum(1) / counts.clamp_min(1)).sqrt() * 1000
        return sample_loss, counts > 0, rmse


def validate_geometry(plan):
    """Compare independent historical NumPy FK and finite-difference derivatives."""
    import sys

    from lerobot.grad_project.paths import lerobot_root

    sys.path.insert(0, str(lerobot_root() / "project/scripts/tools"))
    from analyze_smolvla_descent_slot_direction import URDFFK

    fk = TorchFK(Path(plan["urdf"])).double()
    reference = URDFFK(Path(plan["urdf"]))
    reference.validate()
    q = torch.tensor(
        np.random.default_rng(42).uniform(-90, 90, (64, 6)), dtype=torch.float64, requires_grad=True
    )
    error = float((fk(q).detach() - torch.tensor(reference.points(q.detach().numpy()))).abs().max())
    weights = torch.tensor([0.7, -0.3, 0.2], dtype=torch.float64)
    gradient = torch.autograd.grad((fk(q) * weights).sum(), q)[0]
    finite = torch.zeros_like(q)
    for j in range(6):
        plus, minus = q.detach().clone(), q.detach().clone()
        plus[:, j] += 1e-4
        minus[:, j] -= 1e-4
        finite[:, j] = ((fk(plus) - fk(minus)) * weights).sum(-1) / 2e-4
    grad_error = float((gradient - finite).abs().max())
    if error > 1e-12 or grad_error > 1e-10 or gradient[:, 5].abs().max() != 0:
        raise RuntimeError(f"FK parity/gradient gate failed: {error, grad_error}")
    return {
        "numpy_fk_max_error_m": error,
        "finite_difference_max_gradient_error_m_per_degree": grad_error,
        "gripper_has_zero_position_gradient": True,
    }
