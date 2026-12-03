"""Bounded 40k->41k continuation: identical state, standard versus low-noise position weights.

Never edits the parent trainer/model. This tests a time-weighting intervention,
not a physical rollout or a claimed solution to semantic task interference.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.goal_contrast import PairedBatches
from lerobot.grad_project.training.goal_contrast_train import (
    GoalFrames,
    annotations,
    datasets,
    evaluate_fm,
    load_policy,
    noise_time,
    train_indices,
    verify_plan,
)
from lerobot.grad_project.training.lora_sp_long_train import (
    data_fingerprint,
    fixed_probes,
    learning_rate,
    prepare,
)
from lerobot.grad_project.training.lora_sp_preflight import fingerprint, sha, write
from lerobot.grad_project.training.position_loss import PositionLoss, VelocityCapture
from lerobot.grad_project.training.position_train import batch_backward, save
from lerobot.grad_project.training.resource_probe import environment


def late_multiplier(times, cutoff=0.5, maximum=16.0):
    """w=max(1,min(16,(0.5/t)^2)); base loss and high-noise supervision stay intact."""
    if cutoff <= 0 or maximum < 1 or not bool(torch.isfinite(times).all()) or bool((times < 0).any()):
        raise ValueError("Invalid time weights")
    return ((cutoff / times.float().clamp_min(1e-6)) ** 2).clamp(min=1.0, max=maximum)


class TimedGeometry:
    """Only the per-sample position loss changes; use the frozen native backward loop."""

    def __init__(self, geometry, times, mode):
        if mode not in ("A", "B"):
            raise ValueError(mode)
        self.geometry, self.times, self.mode = geometry, times, mode
        self.cursor = 0
        self.unweighted_sum, self.active_count, self.weight_sum = 0.0, 0, 0.0

    def __call__(self, estimate, target, mask):
        first, last = self.cursor, self.cursor + len(estimate)
        if last > len(self.times):
            raise RuntimeError("Microbatch/time alignment overflow")
        loss, active, rmse = self.geometry(estimate, target, mask)
        weights = late_multiplier(self.times[first:last]) if self.mode == "B" else torch.ones_like(loss)
        self.unweighted_sum += float((loss.detach() * active).sum())
        self.active_count += int(active.sum())
        self.weight_sum += float((weights.detach() * active).sum())
        self.cursor = last
        return (loss * weights if self.mode == "B" else loss), active, rmse

    def diagnostics(self):
        if self.cursor != len(self.times):
            raise RuntimeError("Incomplete microbatch/time alignment")
        return {
            "unweighted_position_loss": self.unweighted_sum / max(1, self.active_count),
            "mean_active_time_weight": self.weight_sum / max(1, self.active_count),
        }


def optimizer_identity(state):
    tensors = [
        (f"{index}/{key}", value.reshape(-1))
        for index, values in sorted(state["state"].items())
        for key, value in sorted(values.items())
        if isinstance(value, torch.Tensor)
    ]
    steps = [float(v["step"]) for v in state["state"].values() if "step" in v]
    return {
        "tensor_sha256": fingerprint(tensors),
        "tensor_count": len(tensors),
        "state_parameter_count": len(state["state"]),
        "param_groups": state["param_groups"],
        "step_min": min(steps),
        "step_max": max(steps),
    }


def prepare_plan(original_path, out):
    original = json.loads(original_path.read_text())
    verify_plan(original)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = original_path.parent / "ON/checkpoints/040000"
    if not (original_path.parent / "ON/COMPLETE").exists():
        raise RuntimeError("Parent training is incomplete")
    plan = dict(original)
    plan.update(
        plan_path=str(out / "plan.json"),
        original_plan=str(original_path),
        continuation_checkpoint=str(checkpoint),
        start_step=40000,
        additional_steps=1000,
        end_step=41000,
        cutoff=0.5,
        maximum_time_weight=16.0,
        treatment="A unchanged; B multiply only existing position auxiliary by clamp((0.5/t)^2,1,16)",
        actual_parent="completed position-lossON40k, identical weights/optimizer/RNG in both arms",
        endpoint=41000,
        automatic_extension=False,
        evaluation_uses_training_proxy=False,
    )
    plan["input_hashes"] = dict(original["input_hashes"])
    pins = [
        original_path,
        checkpoint / "training_state.pt",
        checkpoint / "pretrained_model/model.safetensors",
        original_path.parent / "ON/experiment_manifest.json",
        Path(__file__),
    ]
    for p in pins:
        plan["input_hashes"][str(p)] = sha(p)
    plan["continuation_weight_sha256"] = sha(checkpoint / "pretrained_model/model.safetensors")
    plan["continuation_state_sha256"] = sha(checkpoint / "training_state.pt")
    plan["criteria"] = [
        "Compare B41000 with A41000 at same total updates, BASE40K retained",
        "Task2 original long50/release15 slotward and planar errors",
        "Task1 original release planar/centerward and Clean retention",
        "All colors and10/20mm episode peaks, 40500 curves retained",
        "No efficacy claim from training loss or reused-scene single-seed pilot",
    ]
    write(out / "plan.json", plan)


def train(plan_path, out, mode, updates, smoke=False):
    from lerobot.utils.collate import lerobot_collate_fn

    if mode not in ("A", "B") or not 1 <= updates <= 1000 or (smoke and updates > 12):
        raise ValueError("Authorized cap is1000additional updates per arm; smoke<=12")
    plan = json.loads(plan_path.read_text())
    verify_plan(plan)
    out.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available() or shutil.disk_usage(out).free < 35 * 1024**3:
        raise RuntimeError("Need CUDA and35GiB free")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger().addHandler(logging.FileHandler(out / "train.log"))
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    checkpoint = Path(plan["continuation_checkpoint"])
    policy, pre, post = load_policy(dict(plan, parent=str(checkpoint / "pretrained_model")))
    geometry = PositionLoss(plan).cuda().float()
    capture = VelocityCapture(policy)
    parameters = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=False)
    original_manifest = Path(plan["original_plan"]).parent / "ON/experiment_manifest.json"
    if state["step"] != 40000 or state["manifest_sha256"] != sha(original_manifest):
        raise RuntimeError("Parent optimizer/manifest identity mismatch")
    identity = optimizer_identity(state["optimizer"])
    if identity["step_min"] != 40000 or identity["step_max"] != 40000:
        raise RuntimeError("Optimizer is not at the expected global step")
    optimizer.load_state_dict(state["optimizer"])
    augmented, plain = datasets(plan)
    episodes, eligible = train_indices(plan)
    records = annotations(plan)
    probes = fixed_probes(episodes, plan["excluded_episodes"])
    generator = torch.Generator()
    generator.set_state(state["loader_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    del state
    manifest = {
        "plan": plan,
        "mode": mode,
        "smoke": smoke,
        "start_step": 40000,
        "additional_updates": updates,
        "end_step": 40000 + updates,
        "trainable_core": sum(p.numel() for p in parameters),
        "position_lambda": plan["position_lambda"],
        "restore_optimizer": True,
        "restore_rng": True,
        "schedule": "continue historical150k schedule at global40001, no LR/aux warmup reset",
        "trainability": "same dense core, token embedding frozen",
        "precision": "FP32 weights/moments, BF16 compute",
        "microbatch": 4,
        "batch": 16,
        "workers": 2,
        "upload": False,
        "physical_robot": False,
    }
    write(out / "experiment_manifest.json", manifest)
    initial = {
        "core": fingerprint(policy.named_parameters()),
        "optimizer": identity,
        "continuation_weight_sha256": plan["continuation_weight_sha256"],
        "continuation_state_sha256": plan["continuation_state_sha256"],
    }
    write(out / "initial_probe.json", initial)
    frozen = fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad)
    loader = DataLoader(
        GoalFrames(augmented, plan["seed"]),
        batch_sampler=PairedBatches(eligible, records, plan["seed"], 40000 + updates, 40000),
        num_workers=2,
        prefetch_factor=2,
        multiprocessing_context="spawn",
        pin_memory=True,
        collate_fn=lerobot_collate_fn,
        generator=generator,
    )
    fields = [
        "step",
        "additional_step",
        "fm_loss",
        "position_loss",
        "unweighted_position_loss",
        "proxy_planar_rmse_mm",
        "position_samples",
        "position_points",
        "phase_mask_fingerprint",
        "mean_active_time_weight",
        "lambda",
        "lr",
        "grad_norm",
        "step_seconds",
        "peak_vram_gib",
        "batch_fingerprint",
        "input_fingerprint",
        "fm_fingerprint",
    ]
    began = time.monotonic()
    with (out / "training_metrics.csv").open("w", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for step, raw in enumerate(loader, 40001):
            tick = time.monotonic()
            policy.train()
            optimizer.zero_grad(set_to_none=True)
            batch_hash = data_fingerprint([raw["index"], raw["aux_episode"]])
            input_hash = data_fingerprint(
                [
                    raw[k]
                    for k in [
                        "observation.images.top",
                        "observation.images.wrist",
                        "observation.state",
                        "action",
                    ]
                ]
            )
            batch = prepare(raw, pre)
            noise, times = noise_time(plan["seed"], step)
            weighted = TimedGeometry(geometry, times, mode)
            metrics = batch_backward(
                policy, capture, weighted, batch, raw, records, noise, times, plan["position_lambda"]
            )
            metrics.update(weighted.diagnostics())
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=True))
            lr = learning_rate(step, plan["schedule_steps"], 1500, 1e-5, 1e-6)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            if not np.isfinite(metrics["fm_loss"] + metrics["position_loss"]):
                raise RuntimeError("Nonfinite loss")
            row = dict(
                step=step,
                additional_step=step - 40000,
                **metrics,
                **{"lambda": plan["position_lambda"]},
                lr=lr,
                grad_norm=norm,
                step_seconds=time.monotonic() - tick,
                peak_vram_gib=torch.cuda.max_memory_allocated() / 1024**3,
                batch_fingerprint=batch_hash,
                input_fingerprint=input_hash,
                fm_fingerprint=data_fingerprint([noise, times]),
            )
            writer.writerow(row)
            if step == 40001 or step % 10 == 0:
                elapsed = time.monotonic() - began
                write(
                    out / "status.json",
                    dict(
                        state="training",
                        mode=mode,
                        pid=os.getpid(),
                        step=step,
                        additional_step=step - 40000,
                        additional_total=updates,
                        elapsed_seconds=elapsed,
                        remaining_seconds=elapsed / (step - 40000) * (40000 + updates - step),
                        mean_step_seconds=elapsed / (step - 40000),
                        updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        **metrics,
                    ),
                )
                logging.info(
                    "%s %d/%d global%d FM%.6f position%.6f weight%.2f",
                    mode,
                    step - 40000,
                    updates,
                    step,
                    metrics["fm_loss"],
                    metrics["position_loss"],
                    metrics["mean_active_time_weight"],
                )
            if step in ({40000 + updates} if smoke else {40500, 40000 + updates}):
                optimizer.zero_grad(set_to_none=True)
                save(
                    out, step, policy, optimizer, pre, post, generator, sha(out / "experiment_manifest.json")
                )
                if not smoke:
                    evaluate_fm(policy, pre, plain, probes, out, step)
            del batch, raw, noise, times, weighted
    capture.close()
    if fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad) != frozen:
        raise RuntimeError("Frozen parameters changed")
    verify_plan(plan)
    write(
        out / "status.json",
        {
            "state": "complete",
            "mode": mode,
            "step": 40000 + updates,
            "additional_step": updates,
            "elapsed_seconds": time.monotonic() - began,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        },
    )
    (out / "COMPLETE").write_text("Bounded continuation complete; no rollout success claim.\n")


def verify_controls(folder, updates):
    a = pd.read_csv(folder / "A/training_metrics.csv")
    b = pd.read_csv(folder / "B/training_metrics.csv")
    expected = list(range(40001, 40001 + updates))
    if a.step.tolist() != expected or b.step.tolist() != expected:
        raise RuntimeError("Wrong update range")
    for key in [
        "step",
        "batch_fingerprint",
        "input_fingerprint",
        "fm_fingerprint",
        "phase_mask_fingerprint",
        "lambda",
        "lr",
    ]:
        if not a[key].equals(b[key]):
            raise RuntimeError(f"A/B controls changed: {key}")
    initial = [json.loads((folder / mode / "initial_probe.json").read_text()) for mode in ["A", "B"]]
    if initial[0] != initial[1]:
        raise RuntimeError("Initial model/optimizer state differs")
    if abs(a.fm_loss.iloc[0] - b.fm_loss.iloc[0]) > 1e-6:
        raise RuntimeError("Initial native FM forward differs")
    if not np.allclose(a.position_loss, a.unweighted_position_loss, atol=1e-7):
        raise RuntimeError("A is not unweighted original")
    if (
        not (b.mean_active_time_weight > 1).any()
        or (b.position_loss + 1e-7 < b.unweighted_position_loss).any()
    ):
        raise RuntimeError("B weights were not applied")
    result = {
        "updates_each": updates,
        "global_range": [40001, 40000 + updates],
        "same_core_optimizer_rng_checkpoint": True,
        "same_batches_augmentation_noise_times_lr_lambda_phase_masks": True,
        "first_fm_abs_diff": float(abs(a.fm_loss.iloc[0] - b.fm_loss.iloc[0])),
        "B_mean_time_weight": float(b.mean_active_time_weight.mean()),
        "bitwise_backward_reproduction_claim": False,
    }
    write(folder / "matched_controls.json", result)
    return result


def summarize(out):
    directory = out / "evaluation"
    macro = pd.read_csv(directory / "summary_macro.csv")
    colors = pd.read_csv(directory / "summary_by_color.csv")
    keys = ["source", "task", "protocol", "window"]
    for name, frame, k in [("macro", macro, keys), ("colors", colors, keys + ["color"])]:
        rows = []
        for step in [40500, 41000]:
            a = frame[frame.model == f"A_{step:06d}"].drop(columns="model")
            b = frame[frame.model == f"B_{step:06d}"]
            paired = b.merge(a, on=k, suffixes=("_B", "_A"), validate="one_to_one")
            paired["step"] = step
            for metric in ["planar_rmse_mm", "positive_toward_mm", "signed_toward_mm"]:
                paired[metric + "_delta_B_minus_A"] = paired[metric + "_B"] - paired[metric + "_A"]
            rows.append(paired)
        pd.concat(rows, ignore_index=True).to_csv(
            directory / ("late_pilot_B_vs_A_" + name + ".csv"), index=False
        )
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["experiment_clarification"] = {
        "actual_parent": "positionON40k",
        "comparison": "Astandard versus Blow-noise time weighting,1000updates each; same optimizer/RNG restored",
        "primary_step": 41000,
        "baseline": "BASE40K is starting model; BASE575 only historical reference",
        "limits": "Reused-scene/single-seed short pilot, commanded FK not physical rollout or cumulative block error",
    }
    write(directory / "manifest.json", manifest)


def supervise(plan_path):
    plan = json.loads(plan_path.read_text())
    verify_plan(plan)
    out = plan_path.parent
    root = lerobot_root()
    verify_controls(out / "smoke", 8)
    if shutil.disk_usage(out).free < 55 * 1024**3:
        raise RuntimeError("Need55GiB free")
    snapshot = out / "source"
    snapshot.mkdir(exist_ok=False)
    for p in plan["input_hashes"]:
        if p.endswith(".py"):
            shutil.copy2(p, snapshot / Path(p).name)
    write(out / "experiment_manifest.json", plan)
    cases = {
        "BASE575": {"path": plan["parent"], "kind": "standard", "step": 0},
        "BASE40K": {
            "path": str(Path(plan["continuation_checkpoint"]) / "pretrained_model"),
            "kind": "standard",
            "step": 40000,
        },
    }
    for mode in ["A", "B"]:
        for step in [40500, 41000]:
            cases[f"{mode}_{step:06d}"] = {
                "path": str(out / mode / "checkpoints" / f"{step:06d}" / "pretrained_model"),
                "kind": "standard",
                "step": step,
            }
    write(out / "evaluation_cases.json", cases)
    env = environment(root)
    active = None
    completed = []

    def stage(label, command):
        nonlocal active
        verify_plan(plan)
        with (out / (label + "_console.log")).open("x") as stream:
            active = subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
            write(out / (label + "_command.json"), {"argv": command, "pid": active.pid})
            while active.poll() is None:
                write(
                    out / "pipeline_status.json",
                    {
                        "state": "running",
                        "stage": label,
                        "completed": completed,
                        "supervisor_pid": os.getpid(),
                        "child_pid": active.pid,
                        "updates_each": 1000,
                        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    },
                )
                time.sleep(10)
            if active.returncode != 0:
                raise RuntimeError(f"Stage{label} failed:{active.returncode}")
            completed.append(label)
            active = None

    try:
        for mode in ["A", "B"]:
            stage(
                mode,
                [
                    sys.executable,
                    "-m",
                    "lerobot.grad_project.training.position_late_pilot",
                    "--phase",
                    "train",
                    "--plan",
                    str(plan_path),
                    "--output-dir",
                    str(out / mode),
                    "--mode",
                    mode,
                    "--updates",
                    "1000",
                ],
            )
        verify_controls(out, 1000)
        stage(
            "evaluation",
            [
                sys.executable,
                "-m",
                "lerobot.grad_project.tools.lora_sp_long_evaluate",
                "--experiment",
                str(out),
                "--case-plan",
                str(out / "evaluation_cases.json"),
                "--output-dir",
                str(out / "evaluation"),
            ],
        )
        summarize(out)
        write(
            out / "pipeline_status.json",
            {"state": "complete", "completed": completed, "updates_each": 1000, "global_end": 41000},
        )
        (out / "COMPLETE").write_text(
            "Both bounded continuations and six-checkpoint native evaluation complete.\n"
        )
    except BaseException as error:
        if active is not None and active.poll() is None:
            active.terminate()
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                active.kill()
                active.wait()
        write(out / "pipeline_status.json", {"state": "failed", "completed": completed, "error": repr(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["prepare", "train", "supervise"], required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=["A", "B"])
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare_plan(args.plan.resolve(), args.output_dir.resolve())
    elif args.phase == "train":
        train(args.plan.resolve(), args.output_dir.resolve(), args.mode, args.updates, args.smoke)
    else:
        supervise(args.plan.resolve())


if __name__ == "__main__":
    main()
