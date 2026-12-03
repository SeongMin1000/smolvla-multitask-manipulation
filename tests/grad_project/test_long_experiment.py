"""Guard unchanged gradient mathematics, exact sampling and the authorized cap."""

import argparse
import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import Sampler

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = (
    ROOT
    / "outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019/source/train_smolvla_575_fullft_pcgrad_pair.py"
)
CONTINUATION = ROOT / "src/lerobot/grad_project/training/pcgrad_continue.py"
LORASP = ROOT / "src/lerobot/grad_project/training/lora_sp_long_train.py"


def extract(path, names):
    parsed = ast.parse(path.read_text())
    selected = [
        node
        for node in parsed.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    scope = {"torch": torch, "np": np, "math": math, "Sampler": Sampler, "Path": Path, "argparse": argparse}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope


@pytest.mark.skipif(not ORIGINAL.exists(), reason="Local pinned experiment snapshot unavailable")
def test_fullft_resume_preserves_original_gradient_combination_in_both_modes():
    names = {"geometry", "assign_gradient"}
    old, new = extract(ORIGINAL, names), extract(CONTINUATION, names)
    for mode in ["OFF", "GLOBAL"]:
        for seed in range(10):
            torch.manual_seed(seed)
            a, b = [torch.randn(11), None, torch.randn(3)], [torch.randn(11), torch.randn(5), None]
            expected = [torch.nn.Parameter(torch.zeros(n)) for n in [11, 5, 3]]
            actual = [torch.nn.Parameter(torch.zeros(n)) for n in [11, 5, 3]]
            result_a = old["assign_gradient"](
                expected,
                [x.clone() if x is not None else None for x in a],
                [x.clone() if x is not None else None for x in b],
                mode,
            )
            result_b = new["assign_gradient"](
                actual,
                [x.clone() if x is not None else None for x in a],
                [x.clone() if x is not None else None for x in b],
                mode,
            )
            assert result_a == result_b
            for p, q in zip(expected, actual, strict=True):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


@pytest.mark.skipif(not ORIGINAL.exists(), reason="Local pinned experiment snapshot unavailable")
def test_all_three_arms_have_exactly_the_same_future_frame_sequence():
    original = extract(ORIGINAL, {"FixedBatches"})["FixedBatches"]
    continued = extract(CONTINUATION, {"FixedBatches"})["FixedBatches"]
    lora = extract(LORASP, {"FrameBatches"})["FrameBatches"]
    eligible = np.arange(500, 1500)
    old = list(original(eligible, 1000, 10008, start=10000))
    assert old == list(continued(eligible, 1000, 10008, start=10000))
    assert old == list(lora(eligible, 1000, 10008, 16, start=10000))


def test_long_schedule_does_not_decay_to_floor_at_the_50k_stop():
    lr = extract(LORASP, {"learning_rate"})["learning_rate"]
    assert lr(50000, 150000, 1500, 1e-4, 1e-5) > 7e-5
    assert lr(150000, 150000, 1500, 1e-4, 1e-5) == pytest.approx(1e-5)


@pytest.mark.parametrize("source", [CONTINUATION, LORASP])
def test_both_trainers_reject_training_beyond_authorized_50k(source, monkeypatch):
    main = extract(source, {"main"})["main"]
    args = ["trainer", "--steps", "50001", "--output-dir", "/tmp/not-created"]
    if source == CONTINUATION:
        args += [
            "--mode",
            "OFF",
            "--policy-path",
            "missing",
            "--processor-path",
            "missing",
            "--data-root",
            "missing",
            "--manifest",
            "missing",
        ]
    else:
        args += ["--plan", "missing"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


@pytest.mark.skipif(not ORIGINAL.exists(), reason="Local pinned experiment snapshot unavailable")
def test_fullft_backward_and_augmentation_code_are_preserved_from_pinned_trainer():
    names = {"task_gradients", "SeededDataset"}
    old = ast.parse(ORIGINAL.read_text())
    new = ast.parse(CONTINUATION.read_text())

    class NormalizeDictSyntax(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "dict"
                and not node.args
                and all(k.arg is not None for k in node.keywords)
            ):
                return ast.Dict(
                    keys=[ast.Constant(k.arg) for k in node.keywords], values=[k.value for k in node.keywords]
                )
            return node

    def bodies(tree):
        tree = NormalizeDictSyntax().visit(tree)
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        }

    assert bodies(old) == bodies(new)
