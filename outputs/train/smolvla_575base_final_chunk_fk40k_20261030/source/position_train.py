"""Same575/same865/same batches, adding only a train-time planar FK loss."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.grad_project.training.goal_contrast import EMBEDDING, PairedBatches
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
    slice_batch,
)
from lerobot.grad_project.training.lora_sp_preflight import fingerprint, sha, write
from lerobot.grad_project.training.position_loss import (
    PositionLoss,
    VelocityCapture,
    clean_estimate,
    phase_mask,
)


def batch_backward(
    policy, capture, geometry, batch, raw, records, noise, times, coefficient, objective="combined"
):
    """One shared native forward/microbatch; position loss has no extra policy pass."""
    if objective not in ("combined", "fm", "position"):
        raise ValueError(objective)
    valid = (~batch["action_is_pad"]).sum(1).float()
    mask = phase_mask(raw, records, batch["action_is_pad"])
    active_samples = (mask.sum(1) > 0).sum().clamp_min(1)
    total_fm, total_position, total_rmse = 0.0, 0.0, 0.0
    capture.active = True
    try:
        for first in range(0, len(valid), 4):
            last = min(first + 4, len(valid))
            current = slice_batch(batch, first, last, len(valid))
            capture.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses, _ = policy(current, noise=noise[first:last], time=times[first:last], reduction="none")
                fm = (losses * (valid[first:last] / valid.sum())).sum()
            if capture.value is None:
                raise RuntimeError("Native velocity projection was not captured")
            estimate = clean_estimate(current["action"], capture.value, noise[first:last], times[first:last])
            sample, active, rmse = geometry(estimate, current["action"], mask[first:last])
            position = (sample * active).sum() / active_samples
            if objective == "fm" or (objective == "combined" and coefficient == 0):
                fm.backward()
            elif objective == "position":
                position.backward()
            else:
                (fm + coefficient * position).backward()
            total_fm += float(fm.detach())
            total_position += float(position.detach())
            total_rmse += float((rmse * active).sum() / active_samples)
            capture.clear()
            del current, losses, estimate, sample, position, fm
    finally:
        capture.active = False
        capture.clear()
    return {
        "fm_loss": total_fm,
        "position_loss": total_position,
        "proxy_planar_rmse_mm": total_rmse,
        "position_samples": int((mask.sum(1) > 0).sum()),
        "position_points": int(mask.sum()),
        "phase_mask_fingerprint": data_fingerprint([mask]),
    }


def save(out, step, policy, optimizer, pre, post, generator, manifest_hash):
    folder = out / "checkpoints" / f"{step:06d}"
    pending = folder.with_name(folder.name + ".writing")
    export = pending / "pretrained_model"
    export.mkdir(parents=True, exist_ok=False)
    policy.save_pretrained(export)
    pre.save_pretrained(export)
    post.save_pretrained(export)
    shutil.copy2(out / "experiment_manifest.json", export / "position_training.json")
    torch.save(
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "loader_rng": generator.get_state(),
            "manifest_sha256": manifest_hash,
        },
        pending / "training_state.pt",
    )
    pending.rename(folder)
    last = out / "checkpoints/last"
    if last.is_symlink():
        last.unlink()
    last.symlink_to(folder.name, target_is_directory=True)


def train(args, plan):
    from lerobot.utils.collate import lerobot_collate_fn

    verify_plan(plan)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=bool(args.resume))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger().addHandler(logging.FileHandler(out / "train.log"))
    if not torch.cuda.is_available() or shutil.disk_usage(out).free < 35 * 1024**3:
        raise RuntimeError("Need CUDA and35GiB free")
    torch.set_num_threads(8)
    torch.manual_seed(plan["seed"])
    np.random.seed(plan["seed"])
    random.seed(plan["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    policy, pre, post = load_policy(plan)
    parameters = [p for p in policy.parameters() if p.requires_grad]
    capture = VelocityCapture(policy)
    geometry = PositionLoss(plan).cuda().float()
    augmented, plain = datasets(plan)
    episodes, eligible = train_indices(plan)
    records = annotations(plan)
    probes = fixed_probes(episodes, plan["excluded_episodes"])
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    manifest = {
        "plan": plan,
        "mode": args.mode,
        "steps": args.steps,
        "smoke": args.smoke,
        "trainable_core": sum(p.numel() for p in parameters),
        "frozen_embedding": EMBEDDING,
        "precision": "FP32weights/moments,BF16policy_compute,FP32_FK",
        "microbatch": 4,
        "sampling": "identical historical8uniform+4samecolor/task/eventpairs; all16nativeFM",
        "actual_lambda_peak": plan["position_lambda"] if args.mode == "ON" else 0,
        "auxiliary": "squared planar FK distance/10mm^2 on sampled-time clean-action estimate, per-active-sample mean",
        "position_target": "own recorded commands at each matching future index in reviewed pre-opening band",
        "inference": "unchanged native10step flow generation, no auxiliary at deployment",
        "no_closed_loop_claim": True,
        "pcgrad": False,
        "rwfm": False,
        "lora": False,
        "goal_contrast": False,
        "upload": False,
    }
    manifest_path = out / "experiment_manifest.json"
    if args.resume:
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError("Resume recipe changed")
        from safetensors.torch import load_file

        policy.load_state_dict(
            load_file(str(args.resume / "pretrained_model/model.safetensors")), strict=True
        )
    else:
        write(manifest_path, manifest)
        pre.save_pretrained(out / "processors")
        post.save_pretrained(out / "processors")
    manifest_hash = sha(manifest_path)
    generator = torch.Generator().manual_seed(plan["seed"])
    start = 0
    if args.resume:
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != manifest_hash:
            raise RuntimeError("Resume identity changed")
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        generator.set_state(state["loader_rng"])
    else:
        write(out / "initial_probe.json", {"core": fingerprint(policy.named_parameters())})
        if not args.smoke:
            evaluate_fm(policy, pre, plain, probes, out, 0)
    frozen = fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad)
    loader = DataLoader(
        GoalFrames(augmented, plan["seed"]),
        batch_sampler=PairedBatches(eligible, records, plan["seed"], args.steps, start),
        num_workers=2,
        prefetch_factor=2,
        multiprocessing_context="spawn",
        pin_memory=True,
        collate_fn=lerobot_collate_fn,
        generator=generator,
    )
    fields = [
        "step",
        "fm_loss",
        "position_loss",
        "proxy_planar_rmse_mm",
        "position_samples",
        "position_points",
        "phase_mask_fingerprint",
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
    with (out / "training_metrics.csv").open("a" if args.resume else "w", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not args.resume:
            writer.writeheader()
        for step, raw in enumerate(loader, start + 1):
            tick = time.monotonic()
            policy.train()
            optimizer.zero_grad(set_to_none=True)
            batch_hash = data_fingerprint([raw["index"], raw["aux_episode"]])
            input_hash = data_fingerprint(
                [
                    raw[k]
                    for k in (
                        "observation.images.top",
                        "observation.images.wrist",
                        "observation.state",
                        "action",
                    )
                ]
            )
            batch = prepare(raw, pre)
            noise, times = noise_time(plan["seed"], step)
            coefficient = (
                plan["position_lambda"] * min(1.0, step / plan["aux_warmup"]) if args.mode == "ON" else 0.0
            )
            metrics = batch_backward(
                policy, capture, geometry, batch, raw, records, noise, times, coefficient
            )
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=True))
            lr = learning_rate(step, plan["schedule_steps"], 1500, 1e-5, 1e-6)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            if not np.isfinite(metrics["fm_loss"] + metrics["position_loss"]):
                raise RuntimeError("Nonfinite loss")
            row = dict(
                step=step,
                **metrics,
                **{"lambda": coefficient},
                lr=lr,
                grad_norm=norm,
                step_seconds=time.monotonic() - tick,
                peak_vram_gib=torch.cuda.max_memory_allocated() / 1024**3,
                batch_fingerprint=batch_hash,
                input_fingerprint=input_hash,
                fm_fingerprint=data_fingerprint([noise, times]),
            )
            writer.writerow(row)
            if step == 1 or step % 10 == 0:
                elapsed = time.monotonic() - began
                write(
                    out / "status.json",
                    dict(
                        state="training",
                        mode=args.mode,
                        pid=os.getpid(),
                        step=step,
                        total=args.steps,
                        elapsed_seconds=elapsed,
                        mean_step_seconds=elapsed / (step - start),
                        remaining_seconds=elapsed / (step - start) * (args.steps - step),
                        updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        **metrics,
                        peak_vram_gib=row["peak_vram_gib"],
                    ),
                )
                logging.info(
                    "%s %d/%d FM%.6f position%.6f proxy%.2fmm %.2fs/update",
                    args.mode,
                    step,
                    args.steps,
                    metrics["fm_loss"],
                    metrics["position_loss"],
                    metrics["proxy_planar_rmse_mm"],
                    elapsed / (step - start),
                )
            if step in ({args.steps} if args.smoke else {1000, 5000, 10000, 20000, 30000, 40000}):
                optimizer.zero_grad(set_to_none=True)
                save(out, step, policy, optimizer, pre, post, generator, manifest_hash)
                if not args.smoke:
                    evaluate_fm(policy, pre, plain, probes, out, step)
            del batch, raw, noise, times
    if fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad) != frozen:
        raise RuntimeError("Frozen parameters changed")
    verify_plan(plan)
    capture.close()
    write(
        out / "status.json",
        {
            "state": "complete",
            "mode": args.mode,
            "step": args.steps,
            "total": args.steps,
            "elapsed_seconds": time.monotonic() - began,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        },
    )
    (out / "COMPLETE").write_text(
        "Bounded offline FK-position training complete; no physical success claim.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("ON", "OFF"), default="ON")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.steps > 40000 or (args.smoke and args.steps > 20):
        parser.error("Maximum40k main updates or20 smoke updates")
    train(args, json.loads(args.plan.read_text()))


if __name__ == "__main__":
    main()
