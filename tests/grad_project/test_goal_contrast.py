"""Data split, paired sampling, contrast signs, masking and context capture guards."""

import copy

import numpy as np
import pytest
import torch

from lerobot.grad_project.training.goal_contrast import (
    COLORS,
    ContextQuery,
    PairedBatches,
    PrefixCapture,
    goal_loss,
    mask_goal_background,
    spatial_goal,
)


def records():
    return [
        {
            "color": color,
            "task": task,
            "episode": 100 * task + i,
            "offset": (100 * task + i) * 1000,
            "transport": [40, 60],
            "pre_release": [70, 84],
        }
        for i, color in enumerate(COLORS)
        for task in (0, 1)
    ]


def test_sampler_pairs_balance_and_event_bounds():
    rows = records()
    sampler = PairedBatches(np.arange(10000, 20000), rows, seed=1010, steps=5)
    counts = dict.fromkeys(COLORS, 0)
    by_episode = {r["episode"]: r for r in rows}
    for step, batch in enumerate(sampler, 1):
        assert len(batch) == 16
        assert all(r[3] == -1 for r in batch[:8])
        assert len({r[2] for r in batch[:8]}) == 8
        for j in range(4):
            pair = batch[8 + j * 2 : 10 + j * 2]
            a, b = (by_episode[r[3]] for r in pair)
            assert a["color"] == b["color"]
            assert (a["task"], b["task"]) == (0, 1)
            counts[a["color"]] += 1
            phase = "transport" if (step + j) % 2 == 0 else "pre_release"
            for request, row in zip(pair, [a, b], strict=True):
                frame = request[2] - row["offset"]
                assert row[phase][0] <= frame <= row[phase][1]
    assert set(counts.values()) == {4}


def test_sampler_resume_reproduces_requests():
    a = list(PairedBatches(np.arange(1000), records(), 1010, 20))
    b = list(PairedBatches(np.arange(1000), records(), 1010, 20, start=9))
    assert a[9:] == b


def test_sampler_missing_color_rejected():
    with pytest.raises(ValueError, match="Each color/task"):
        PairedBatches(np.arange(1000), records()[:-1], 1, 2)


def test_goal_and_instruction_negatives_have_correct_signs():
    own = torch.tensor([[1.0, 0.0]])
    other = torch.tensor([[0.0, 1.0]])
    good, stats = goal_loss(own, other, own, other)
    bad_goal, _ = goal_loss(other, other, own, other)
    bad_instruction, _ = goal_loss(own, own, own, other)
    assert good < bad_goal
    assert good < bad_instruction
    assert stats["goal_margin"].item() == 1
    assert stats["language_margin"].item() == 1


def test_query_gradients_reach_correct_and_swapped_context():
    correct = torch.tensor([[0.6, 0.8]], requires_grad=True)
    swapped = torch.tensor([[0.8, 0.6]], requires_grad=True)
    goal = torch.tensor([[1.0, 0.0]])
    other = torch.tensor([[0.0, 1.0]])
    value, _ = goal_loss(correct, swapped, goal, other)
    value.mean().backward()
    assert correct.grad[0, 0] < 0 < correct.grad[0, 1]
    assert swapped.grad[0, 0] > 0


def test_zero_coefficient_retains_native_gradient():
    parameter = torch.tensor([0.2, 0.8], requires_grad=True)
    native = parameter.square().sum()
    auxiliary, _ = goal_loss(
        parameter[None], parameter.flip(0)[None], torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    )
    gradient = torch.autograd.grad(native + 0 * auxiliary.mean(), parameter)[0]
    assert torch.equal(gradient, 2 * parameter)


def test_spatial_teacher_retains_position_and_is_normalized():
    a = torch.zeros(1, 16, 2)
    a[0, 0, 0] = 1
    b = torch.zeros_like(a)
    b[0, 15, 0] = 1
    projection = torch.eye(32)
    x, y = spatial_goal(a, projection), spatial_goal(b, projection)
    assert torch.allclose(x.norm(dim=-1), torch.ones(1))
    assert (x * y).sum() == 0
    with pytest.raises(ValueError, match="square"):
        spatial_goal(torch.zeros(1, 15, 2), projection)


def test_goal_background_is_removed_without_geometry_change():
    image = torch.randint(0, 255, (3, 480, 640), dtype=torch.uint8)
    altered = image.clone()
    altered[:, :160] = 0
    masked = mask_goal_background(image)
    assert torch.equal(masked, mask_goal_background(altered))
    assert torch.equal(masked[:, 160:390, 160:460], image[:, 160:390, 160:460])
    assert bool((masked[:, :160] == 128).all())


class FakeText(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.Identity()


class FakeVLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.text_model = FakeText()


class FakeExpert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vlm = FakeVLM()

    def get_vlm_model(self):
        return self.vlm


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vlm_with_expert = FakeExpert()

    def embed_prefix(self):
        hidden = torch.arange(2 * 6 * 960).reshape(2, 6, 960).float()
        masks = torch.tensor(
            [[True, True, False, True, False, False], [True, False, True, True, True, False]]
        )
        return hidden, masks, torch.zeros(2, 6)


def test_actual_state_token_is_last_valid_not_count_minus_one():
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeModel()

    policy = Policy()
    before = copy.deepcopy(policy.state_dict())
    head = ContextQuery(policy)
    wrapper = PrefixCapture(policy, head)
    head.active = True
    hidden, masks, _ = policy.model.embed_prefix()
    policy.model.vlm_with_expert.get_vlm_model().text_model.norm(hidden)
    assert head.indices.tolist() == [3, 4]
    assert torch.equal(head.hidden, hidden[torch.arange(2), torch.tensor([3, 4])])
    assert torch.equal(masks, policy.model.embed_prefix()[1])
    assert policy.state_dict().keys() == before.keys()
    assert head.query().shape == (2, 256)
    wrapper.close()
    head.close()


def test_main_queue_rejects_unbounded_training(tmp_path):
    from lerobot.grad_project.training.goal_contrast_experiment import train_command

    with pytest.raises(ValueError, match="bounded40k"):
        train_command(tmp_path, tmp_path / "plan.json", "ON", 50000)
    assert "40000" in train_command(tmp_path, tmp_path / "plan.json", "ON")
    assert "--smoke" in train_command(tmp_path, tmp_path / "plan.json", "OFF", 12, True)


def test_queue_control_guard_rejects_augmented_input_difference(tmp_path):
    import json

    import pandas as pd

    from lerobot.grad_project.training.goal_contrast_experiment import verify_controls

    rows = [
        {
            "step": 1,
            "batch_fingerprint": "same",
            "input_fingerprint": "same",
            "fm_fingerprint": "same",
            "lr": 1e-6,
            "fm_loss": 0.2,
            "goal_loss": 0.7,
        }
    ]
    for mode in ["OFF", "ON"]:
        folder = tmp_path / mode
        folder.mkdir()
        (folder / "initial_probe.json").write_text(json.dumps({"core": "same", "head": "same"}))
        frame = pd.DataFrame(rows)
        frame["lambda"] = 0 if mode == "OFF" else 0.001
        frame.to_csv(folder / "training_metrics.csv", index=False)
    assert verify_controls(tmp_path, 1)["only_auxiliary_weight_differs"]
    frame.loc[0, "input_fingerprint"] = "different"
    frame.to_csv(tmp_path / "ON/training_metrics.csv", index=False)
    with pytest.raises(RuntimeError, match="input_fingerprint"):
        verify_controls(tmp_path, 1)
