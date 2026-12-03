"""Geometry/flow calculus and temporal-label guards for the position auxiliary."""

import json
from pathlib import Path

import pytest
import torch

from lerobot.grad_project.training.position_loss import (
    ActionUnnormalize,
    PositionLoss,
    TorchFK,
    VelocityCapture,
    clean_estimate,
    phase_mask,
)


@pytest.fixture
def geometry(tmp_path):
    # Independent analytic fixture: length2 rod rotates about Z at shoulder pan.
    joints = []
    for i, name in enumerate(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")):
        parent = "base_link" if i == 0 else f"link{i - 1}"
        joints.append(
            f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="link{i}"/><origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>'
        )
    joints.append(
        '<joint name="tip" type="fixed"><parent link="link4"/><child link="gripper_frame_link"/><origin xyz="2 0 0" rpy="0 0 0"/></joint>'
    )
    urdf = tmp_path / "robot.urdf"
    urdf.write_text('<robot name="fixture">' + "".join(joints) + "</robot>")
    from safetensors.torch import save_file

    save_file({"action.mean": torch.zeros(6), "action.std": torch.ones(6)}, tmp_path / "stats.safetensors")
    (tmp_path / "policy_postprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "state_file": "stats.safetensors",
                        "config": {"norm_map": {"ACTION": "MEAN_STD"}, "eps": 1e-8},
                    }
                ]
            }
        )
    )
    return {
        "urdf": str(urdf),
        "processor": str(tmp_path),
        "table_plane_normal": [0, 0, 1],
        "position_scale_m": 0.01,
    }


def test_fk_known_rotation_and_degrees(geometry):
    q = torch.zeros(2, 6, dtype=torch.float64)
    q[1, 0] = 90
    actual = TorchFK(geometry["urdf"])(q)
    torch.testing.assert_close(
        actual, torch.tensor([[2.0, 0, 0], [0, 2.0, 0]], dtype=torch.float64), atol=1e-12, rtol=0
    )


def test_fk_autograd_matches_analytic_jacobian(geometry):
    q = torch.zeros(1, 6, dtype=torch.float64, requires_grad=True)
    fk = TorchFK(geometry["urdf"])
    grad = torch.autograd.grad(fk(q)[0, 1], q)[0]
    torch.testing.assert_close(grad[0, :5], torch.full((5,), 2 * torch.pi / 180, dtype=torch.float64))
    assert grad[0, 5] == 0
    assert torch.autograd.gradcheck(fk, (q,))


def test_flow_clean_reconstruction_and_gradient_sign():
    target = torch.randn(3, 50, 6)
    noise = torch.randn(3, 50, 32)
    times = torch.tensor([0.0, 0.4, 1.0])
    velocity = (noise[..., :6] - target).requires_grad_()
    estimate = clean_estimate(target, velocity, noise, times)
    torch.testing.assert_close(estimate, target)
    gradient = torch.autograd.grad(estimate.sum(), velocity)[0]
    torch.testing.assert_close(gradient, -times[:, None, None].expand_as(gradient))


def test_phase_mask_follows_future_time_excludes_opening_and_padding():
    raw = {"episode_index": torch.tensor([625, 626, 625, 575]), "frame_index": torch.tensor([8, 16, 0, 8])}
    records = [
        {"episode": 625, "transport": [10, 14], "goal": 19},
        {"episode": 626, "transport": [10, 14], "goal": 19},
    ]
    padding = torch.zeros(4, 12, dtype=torch.bool)
    padding[0, 10:] = True
    mask = phase_mask(raw, records, padding)
    assert mask[0].tolist() == [False, False] + [True] * 8 + [False] * 2
    assert mask[1].tolist() == [True] * 4 + [False] * 8
    assert mask[2].tolist() == [False] * 10 + [True] * 2
    assert not mask[3].any()  # No fabricated phase labels for HIL/unreviewed data.


def test_same_time_targets_zero_loss_and_padding_cannot_contribute(geometry):
    loss = PositionLoss(geometry).float()
    target = torch.zeros(2, 4, 6)
    estimate = target.clone()
    estimate[0, 3, 0] = 90
    estimate[1, :, 0] = 90
    estimate.requires_grad_()
    mask = torch.tensor([[True, True, True, False], [False] * 4])
    values, active, _ = loss(estimate, target, mask)
    assert values.tolist() == [0, 0]
    assert active.tolist() == [True, False]
    values.sum().backward()
    assert estimate.grad.abs().sum() == 0


def test_position_penalty_changes_action_angles_and_not_gripper(geometry):
    loss = PositionLoss(geometry).float()
    target = torch.zeros(1, 3, 6)
    estimate = target.clone()
    estimate[..., 0] = 1
    estimate.requires_grad_()
    values, _, rmse = loss(estimate, target, torch.ones(1, 3, dtype=torch.bool))
    gradient = torch.autograd.grad(values.sum(), estimate)[0]
    assert values.item() > 0 and rmse.item() > 0
    assert (gradient[..., 0] > 0).all()  # Gradient descent must reduce the positive angular error.
    assert not gradient[..., 5].any()
    improved = estimate.detach() - 0.001 * gradient
    assert loss(improved, target, torch.ones(1, 3, dtype=torch.bool))[0] < values


def test_projection_ignores_height_normal_to_table(geometry):
    loss = PositionLoss(geometry).float()
    difference = torch.tensor([[[0.0, 0.0, 0.02]]])
    assert not (difference @ loss.plane.float()).any()


def test_unnormalization_keeps_gradient_and_device(geometry):
    transform = ActionUnnormalize(Path(geometry["processor"]))
    value = torch.randn(1, 50, 6, requires_grad=True)
    output = transform(value)
    assert output.device == value.device
    output.sum().backward()
    torch.testing.assert_close(value.grad, torch.ones_like(value))


def test_each_future_command_uses_its_own_time_target(geometry):
    loss = PositionLoss(geometry).float()
    target = torch.zeros(1, 4, 6)
    target[0, :, 0] = torch.tensor([0.0, 10.0, 20.0, 30.0])
    mask = torch.ones(1, 4, dtype=torch.bool)
    assert loss(target, target, mask)[0].item() == 0
    endpoint_everywhere = target[:, -1:].expand_as(target)
    assert loss(endpoint_everywhere, target, mask)[0].item() > 0


def test_velocity_hook_preserves_output_and_detaches_when_disabled():
    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.action_out_proj = torch.nn.Linear(3, 6)

    model = Dummy()
    capture = VelocityCapture(model)
    x = torch.randn(2, 3)
    expected = model.model.action_out_proj(x)
    assert capture.value is None
    capture.active = True
    actual = model.model.action_out_proj(x)
    assert capture.value is actual
    torch.testing.assert_close(actual, expected)
    capture.close()
    assert capture.value is None
