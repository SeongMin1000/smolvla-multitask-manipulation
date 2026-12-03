"""Durable sequential ON/OFF40k queue and frozen command-FK comparison."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.goal_contrast_train import verify_plan
from lerobot.grad_project.training.lora_sp_preflight import write
from lerobot.grad_project.training.resource_probe import environment


def verify_controls(directory, steps):
    a = pd.read_csv(directory / "OFF/training_metrics.csv")
    b = pd.read_csv(directory / "ON/training_metrics.csv")
    expected = list(range(1, steps + 1))
    if a.step.tolist() != expected or b.step.tolist() != expected:
        raise RuntimeError("Unexpected update count")
    for key in ["step", "batch_fingerprint", "input_fingerprint", "fm_fingerprint", "lr"]:
        if not a[key].equals(b[key]):
            raise RuntimeError(f"OFF/ON controls differ: {key}")
    if not (a["lambda"] == 0).all() or not (b["lambda"] > 0).all():
        raise RuntimeError("Wrong auxiliary switch")
    initial = [json.loads((directory / mode / "initial_probe.json").read_text()) for mode in ["OFF", "ON"]]
    if initial[0] != initial[1]:
        raise RuntimeError("OFF/ON initial parameters differ")
    if steps <= 20 and (a.fm_loss.iloc[0] != b.fm_loss.iloc[0] or a.goal_loss.iloc[0] != b.goal_loss.iloc[0]):
        raise RuntimeError("Initial forward losses differ")
    result = {
        "steps_each": steps,
        "identical_initial_core_and_head": True,
        "identical_batches_augmented_inputs_fm_noise_times_lr": True,
        "first_fm_loss_max_diff": abs(a.fm_loss.iloc[0] - b.fm_loss.iloc[0]),
        "first_goal_loss_max_diff": abs(a.goal_loss.iloc[0] - b.goal_loss.iloc[0]),
        "only_auxiliary_weight_differs": True,
    }
    write(directory / "matched_controls.json", result)
    return result


def train_command(out, plan_path, mode, steps=40000, smoke=False):
    if steps != 40000 and not (smoke and 1 <= steps <= 20):
        raise ValueError("Only bounded40k main or<=20smoke authorized")
    command = [
        sys.executable,
        "-m",
        "lerobot.grad_project.training.goal_contrast_train",
        "--plan",
        str(plan_path),
        "--output-dir",
        str(out / mode),
        "--mode",
        mode,
        "--steps",
        str(steps),
    ]
    return command + (["--smoke"] if smoke else [])


def evaluation_plan(out, plan):
    cases = {"BASE575": {"path": plan["parent"], "kind": "standard", "step": 0}}
    for mode in ["OFF", "ON"]:
        for step in [1000, 5000, 10000, 20000, 30000, 40000]:
            cases[f"{mode}_{step:06d}"] = {
                "path": str(out / mode / "checkpoints" / f"{step:06d}" / "pretrained_model"),
                "kind": "standard",
                "step": step,
            }
    return cases


def summarize(out):
    directory = out / "evaluation"
    macro = pd.read_csv(directory / "summary_macro.csv")
    comparisons = []
    for step in [1000, 5000, 10000, 20000, 30000, 40000]:
        control = macro[macro.model == f"OFF_{step:06d}"].drop(columns="model")
        treatment = macro[macro.model == f"ON_{step:06d}"]
        paired = treatment.merge(
            control, on=["source", "task", "protocol", "window"], suffixes=("", "_off"), validate="one_to_one"
        )
        paired["step"] = step
        for metric in [
            "planar_rmse_mm",
            "positive_toward_mm",
            "signed_toward_mm",
            "gripper_command_mae",
            "signed_error_growth_mm",
        ]:
            paired[metric + "_delta_vs_off"] = paired[metric] - paired[metric + "_off"]
        comparisons.append(paired)
    pd.concat(comparisons, ignore_index=True).to_csv(directory / "paired_vs_matched_OFF.csv", index=False)
    # The historical evaluator includes LoRA pilot boilerplate; correct explicitly in metadata.
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["post_run_experiment_clarification"] = {
        "parent": "575285k, fixed865processors; both same sampler/denseFT/embedding freeze",
        "comparison": "goal-contrast ON versus matchedOFF, not LoRA or PCGrad",
        "goal_target": "observed pre-release arrival keyframes, not verified block success",
        "endpoint": 40000,
        "all_saved_curves": True,
        "limits": [
            "Reused data/parent statistics exposure",
            "No physical rollout/contact/block-motion validation",
            "Single training seed; goal representation includes local gripper/context",
        ],
    }
    write(directory / "manifest.json", manifest)
    (directory / "COMPLETE").write_text("All13 frozen native-policy command-FK comparisons complete.\n")


def run(plan_path):
    root = lerobot_root()
    plan = json.loads(plan_path.read_text())
    out = plan_path.parent
    verify_plan(plan)
    if not (out / "numerical_preflight_final/COMPLETE").exists():
        raise RuntimeError("Final numerical/leakage/policy/export preflight missing")
    verify_controls(out / "smoke_final", 12)
    if shutil.disk_usage(out).free < 90 * 1024**3:
        raise RuntimeError("Need90GiB free; retain all existing models")
    write(out / "experiment_manifest.json", plan)
    write(out / "evaluation_cases.json", evaluation_plan(out, plan))
    source = out / "source"
    source.mkdir(exist_ok=False)
    for path in plan["source_sha256"]:
        shutil.copy2(path, source / Path(path).name)
    env = environment(root)
    completed = []
    active = None

    def stage(label, command):
        nonlocal active
        verify_plan(plan)
        if shutil.disk_usage(out).free < 35 * 1024**3:
            raise RuntimeError("Need35GiB free before next stage")
        with (out / f"{label}_console.log").open("x") as stream:
            active = subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
            write(out / f"{label}_command.json", {"argv": command, "pid": active.pid})
            while active.poll() is None:
                write(
                    out / "pipeline_status.json",
                    {
                        "state": "running",
                        "stage": label,
                        "child_pid": active.pid,
                        "supervisor_pid": os.getpid(),
                        "completed": completed,
                        "steps_each": 40000,
                        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    },
                )
                time.sleep(10)
            if active.returncode != 0:
                raise RuntimeError(f"Stage{label} failed:{active.returncode}")
            active = None
            completed.append(label)

    try:
        for mode in ["ON", "OFF"]:
            stage(mode, train_command(out, plan_path, mode))
        verify_controls(out, 40000)
        stage(
            "evaluation",
            [
                sys.executable,
                "-m",
                "lerobot.grad_project.tools.lora_sp_long_evaluate",
                "--output-dir",
                str(out / "evaluation"),
                "--experiment",
                str(out),
                "--case-plan",
                str(out / "evaluation_cases.json"),
            ],
        )
        summarize(out)
        write(
            out / "pipeline_status.json",
            {"state": "complete", "completed": completed, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
        )
        (out / "COMPLETE").write_text("Matched40k goal contrast ON/OFF and frozen evaluation complete.\n")
    except BaseException as error:
        if active is not None and active.poll() is None:
            active.terminate()
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                active.kill()
                active.wait()
        write(
            out / "pipeline_status.json",
            {
                "state": "failed",
                "completed": completed,
                "error": repr(error),
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    run(args.plan.resolve())


if __name__ == "__main__":
    main()
