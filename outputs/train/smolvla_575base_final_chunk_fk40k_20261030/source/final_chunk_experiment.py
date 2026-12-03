"""Durable one-model40k native-final-chunk FK experiment with an existing matched OFF control."""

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


def verify_control(plan, on, report_path, shadow=None):
    historical = Path(plan["historical_control"])
    old = pd.read_csv(historical / "training_metrics.csv")
    current = pd.read_csv(on / "training_metrics.csv")
    count = len(current)
    if current.step.tolist() != list(range(1, count + 1)):
        raise RuntimeError("New training steps are not contiguous")
    old = old.iloc[:count]
    for key in ("step", "batch_fingerprint", "input_fingerprint", "fm_fingerprint", "lr"):
        if not current[key].equals(old[key]):
            raise RuntimeError(f"HistoricalOFF/newON controls differ: {key}")
    initial = json.loads((on / "initial_probe.json").read_text())["core"]
    if initial != json.loads((historical / "initial_probe.json").read_text())["core"]:
        raise RuntimeError("HistoricalOFF/newON initial policy changed")
    result = {
        "steps_checked": count,
        "identical_initial_core": True,
        "identical_batches_augmented_inputs_fm_noise_times_lr": True,
        "native_first_fm_abs_difference": float(abs(current.fm_loss.iloc[0] - old.fm_loss.iloc[0])),
        "control": str(historical),
        "new_model": str(on),
        "bitwise_training_reproduction_claim": False,
    }
    if shadow is not None:
        baseline = pd.read_csv(shadow / "training_metrics.csv")
        if len(baseline) != count or not (baseline["lambda"] == 0).all():
            raise RuntimeError("ShadowOFF switch/steps mismatch")
        for key in (
            "step",
            "batch_fingerprint",
            "input_fingerprint",
            "fm_fingerprint",
            "lr",
            "phase_mask_fingerprint",
        ):
            if not current[key].equals(baseline[key]):
                raise RuntimeError(f"ShadowOFF/newON mismatch: {key}")
        result["shadow_off_fm_max_abs_vs_historical"] = float((baseline.fm_loss - old.fm_loss).abs().max())
        result["shadow_off_initial_fm_abs_vs_on"] = float(
            abs(baseline.fm_loss.iloc[0] - current.fm_loss.iloc[0])
        )
        result["shadow_off_postupdate_relative_fm_max_vs_historical"] = float(
            ((baseline.fm_loss - old.fm_loss).abs() / old.fm_loss.abs().clip(lower=1e-8)).max()
        )
        result["numerical_limit"] = (
            "Independent BF16 backward/optimizer traces are not bitwise identical; postupdate shadow loss differences are reported, not efficacy. Native full-gradient parity is audited separately."
        )
        if result["shadow_off_initial_fm_abs_vs_on"] > 1e-6:
            raise RuntimeError(f"ShadowOFF parity needs inspection: {result}")
    if result["native_first_fm_abs_difference"] > 1e-6:
        raise RuntimeError("Native first forward differs from historicalOFF")
    write(report_path, result)
    return result


def summarize(out):
    directory = out / "evaluation"
    macro = pd.read_csv(directory / "summary_macro.csv")
    colors = pd.read_csv(directory / "summary_by_color.csv")
    for name, frame, keys in (
        ("macro", macro, ["source", "task", "protocol", "window"]),
        ("colors", colors, ["source", "task", "protocol", "window", "color"]),
    ):
        rows = []
        for step in (1000, 5000, 10000, 20000, 30000, 40000):
            control = frame[frame.model == f"OFF_{step:06d}"].drop(columns="model")
            current = frame[frame.model == f"ON_{step:06d}"]
            paired = current.merge(control, on=keys, suffixes=("", "_off"), validate="one_to_one")
            paired["step"] = step
            for metric in ("planar_rmse_mm", "positive_toward_mm", "signed_toward_mm", "gripper_command_mae"):
                paired[metric + "_delta_vs_off"] = paired[metric] - paired[metric + "_off"]
            rows.append(paired)
        pd.concat(rows, ignore_index=True).to_csv(
            directory / f"position_vs_historical_OFF_{name}.csv", index=False
        )
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["experiment_clarification"] = {
        "comparison": "Native-final-chunk FK auxiliary ON versus reused matched goal-contrastOFF; neither arm uses goal contrast",
        "endpoint": 40000,
        "actual_trainable": "dense core355428576, frozen token embedding; no LoRA/PCGrad/RWFM",
        "auxiliary": "train-time backprop through all native10denoising stages and prefix cache; planar FK of actual final50commands; unchanged inference",
        "limitation": "Command FK on recorded observations, no generated-observation feedback, no physical success proof; one seed/data reuse/candidateURDF",
    }
    write(directory / "manifest.json", manifest)
    (directory / "COMPLETE").write_text("All13 command-FK checkpoint comparisons complete.\n")


def run(plan_path):
    plan = json.loads(plan_path.read_text())
    out, root = plan_path.parent, lerobot_root()
    verify_plan(plan)
    if not (Path(plan["native_preflight"]) / "COMPLETE").exists() or plan["position_lambda"] <= 0:
        raise RuntimeError("Numerical preflight/coefficient missing")
    gate = json.loads((Path(plan["native_preflight"]) / "execution_gate.json").read_text())
    if (
        gate["native_forward_max_abs"] != 0
        or gate["target_action_taint_max_abs"] != 0
        or not gate["all_steps_receive_gradient"]
        or gate["denoising_steps"] != 10
    ):
        raise RuntimeError("Actual native sampler parity/gradient/target isolation gate failed")
    smoke_on = out / plan["smoke_on"]
    smoke_manifest = json.loads((smoke_on / "experiment_manifest.json").read_text())
    if smoke_manifest["final_microbatch"] != plan["final_microbatch"]:
        raise RuntimeError("Main auxiliary microbatch differs from the GPU resource probe")
    verify_control(plan, smoke_on, out / "smoke_validation.json", out / "smoke/OFF")
    if shutil.disk_usage(out).free < 60 * 1024**3:
        raise RuntimeError("Need60GiB free; preserve all existing models")
    source = out / "source"
    source.mkdir(exist_ok=False)
    for path in plan["input_hashes"]:
        if path.endswith(".py"):
            shutil.copy2(path, source / Path(path).name)
    write(out / "experiment_manifest.json", plan)
    control = Path(plan["historical_control"])
    cases = {"BASE575": {"path": plan["parent"], "kind": "standard", "step": 0}}
    for mode, directory in (("OFF", control), ("ON", out / "ON")):
        for step in (1000, 5000, 10000, 20000, 30000, 40000):
            cases[f"{mode}_{step:06d}"] = {
                "path": str(directory / "checkpoints" / f"{step:06d}" / "pretrained_model"),
                "kind": "standard",
                "step": step,
            }
    write(out / "evaluation_cases.json", cases)
    if not (Path(plan["old_experiment"]) / "evaluation/BASE575_actions.npz").exists():
        raise RuntimeError("Historical reference forecasts missing")
    env = environment(root)
    active, completed = None, []

    def stage(label, command):
        nonlocal active
        verify_plan(plan)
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
                        "actual_new_models": 1,
                        "steps": 40000,
                        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    },
                )
                time.sleep(10)
            if active.returncode != 0:
                raise RuntimeError(f"Stage{label} failed:{active.returncode}")
            completed.append(label)
            active = None

    try:
        stage(
            "ON",
            [
                sys.executable,
                "-m",
                "lerobot.grad_project.training.final_chunk_train",
                "--plan",
                str(plan_path),
                "--output-dir",
                str(out / "ON"),
                "--mode",
                "ON",
                "--steps",
                "40000",
            ],
        )
        verify_control(plan, out / "ON", out / "matched_controls.json")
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
            {
                "state": "complete",
                "completed": completed,
                "actual_new_models": 1,
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
        (out / "COMPLETE").write_text(
            "Native-final-chunk-loss40k and matched historicalOFF comparisons complete.\n"
        )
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
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan.resolve())


if __name__ == "__main__":
    main()
