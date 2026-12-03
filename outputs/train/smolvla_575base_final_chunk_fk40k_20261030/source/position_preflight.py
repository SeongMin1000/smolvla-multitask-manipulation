"""Pin the existing control recipe; validate FK and real-data auxiliary gradients."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.goal_contrast import PairedBatches
from lerobot.grad_project.training.goal_contrast_preflight import grad_norms
from lerobot.grad_project.training.goal_contrast_train import (
    GoalFrames,
    annotations,
    datasets,
    load_policy,
    noise_time,
    train_indices,
    verify_plan,
)
from lerobot.grad_project.training.lora_sp_long_train import prepare, slice_batch
from lerobot.grad_project.training.lora_sp_preflight import sha, write
from lerobot.grad_project.training.position_loss import PositionLoss, VelocityCapture, validate_geometry
from lerobot.grad_project.training.position_train import batch_backward


def audit_full_fm_gradients(policy, capture, geometry, batch, raw, records, noise, times):
    """Compare all native FM gradients, including a native repeated-backward trace."""
    valid = (~batch["action_is_pad"]).sum(1).float()
    reference, results = {}, {}
    for label in ("native", "native_repeat", "position_zero"):
        policy.zero_grad(set_to_none=True)
        policy.train()
        if label == "position_zero":
            value = batch_backward(policy, capture, geometry, batch, raw, records, noise, times, 0)["fm_loss"]
        else:
            value = 0.0
            for first in range(0, 16, 4):
                current = slice_batch(batch, first, first + 4, 16)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses, _ = policy(
                        current,
                        noise=noise[first : first + 4],
                        time=times[first : first + 4],
                        reduction="none",
                    )
                    loss = (losses * (valid[first : first + 4] / valid.sum())).sum()
                loss.backward()
                value += float(loss.detach())
                del current, loss, losses
        if label == "native":
            reference = {
                n: p.grad.detach().cpu().clone() for n, p in policy.named_parameters() if p.grad is not None
            }
            results["native_fm_loss"] = value
            continue
        squared, reference_squared, maximum = 0.0, 0.0, 0.0
        for name, parameter in policy.named_parameters():
            if name not in reference:
                if parameter.grad is not None:
                    raise RuntimeError("A formerly disconnected parameter gained an FM gradient")
                continue
            if parameter.grad is None:
                raise RuntimeError("A native FM gradient became disconnected")
            actual = parameter.grad.detach().cpu()
            difference = actual - reference[name]
            squared += float(difference.double().square().sum())
            reference_squared += float(reference[name].double().square().sum())
            maximum = max(maximum, float(difference.abs().max()))
        results[label] = {
            "fm_loss": value,
            "gradient_relative_l2": (squared / reference_squared) ** 0.5,
            "gradient_max_abs": maximum,
        }
        if abs(value - results["native_fm_loss"]) > 1e-7 or results[label]["gradient_relative_l2"] > 0.01:
            raise RuntimeError(f"Full FM gradient comparison needs inspection: {results}")
    policy.zero_grad(set_to_none=True)
    return results


def build_plan(old_path, out):
    out.mkdir(parents=True, exist_ok=False)
    old = json.loads(old_path.read_text())
    verify_plan(old)
    control = old_path.parent / "OFF"
    if not (control / "COMPLETE").exists():
        raise RuntimeError("Historical OFF is incomplete")
    metrics = pd.read_csv(control / "training_metrics.csv")
    if metrics.step.tolist() != list(range(1, 40001)) or not (metrics["lambda"] == 0).all():
        raise RuntimeError("Historical OFF recipe is not the expected40000-update control")
    root = lerobot_root()
    geometry_path = (
        root
        / "outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json"
    )
    geometry = json.loads(geometry_path.read_text())
    plan = {
        k: old[k]
        for k in (
            "parent",
            "parent_sha256",
            "processor",
            "dataset",
            "data_root",
            "data_revision",
            "excluded_episodes",
            "annotations",
            "seed",
            "batch_size",
            "microbatch",
            "prompts",
            "parent_exposure",
        )
    }
    plan.update(
        plan_path=str(out / "plan.json"),
        historical_plan=str(old_path),
        historical_control=str(control),
        old_experiment=str(root / "outputs/train/smolvla_575base_original865_three_methods_50k_20261022"),
        urdf=geometry["urdf"],
        table_plane_normal=geometry["table_plane_normal"],
        position_scale_m=0.01,
        position_lambda=0.0,
        aux_warmup=1000,
        steps=40000,
        schedule_steps=old["schedule_steps"],
        physical_robot=False,
        upload=False,
        objective="nativeFM + lambda*mean_sample(mean_valid_frame(||P(FK(a_hat0)-FK(a_gt))||^2)/(0.01m)^2)",
        estimate="x_t - t*v_pred, where x_t=t*noise+(1-t)*a_gt; training proxy, NOT a native10-step generated chunk",
        phase="reviewed185placementepisodes; future frame in[transport_start,release-1], exclude padding/opening and unknown phases",
        scope="No contrast/PCGrad/LoRA/RWFM; native dense FT with only token embedding frozen, identical historicalOFF mask",
        controls="HistoricalOFF reused only after shadowOFF and native parity gates; same batches/augmentation/FMnoise/time/LR",
        limitations=[
            "Recorded-scene command FK only; no closed-loop accumulated error or physical block success",
            "CandidateURDF/calibration not established identical to historical robot; geometry proxy",
            "Reused evaluation episodes/normalizer exposure and single training seed",
            "Local window and sampled-time estimate loss do not supervise an entire multi-second rollout",
        ],
        primary_endpoint=40000,
        criteria=old["criteria"],
    )
    # Retain immutable dependencies, excluding the unused visual-goal cache.
    pins = {p: h for p, h in old["input_hashes"].items() if "goal_cache" not in p}
    for p in (
        old_path,
        control / "experiment_manifest.json",
        control / "training_metrics.csv",
        control / "initial_probe.json",
        geometry_path,
        Path(geometry["urdf"]),
    ):
        pins[str(p)] = sha(p)
    sources = [
        root / "src/lerobot/grad_project/training" / f"position_{suffix}.py"
        for suffix in ("loss", "train", "preflight", "experiment")
    ]
    for p in sources:
        pins[str(p)] = sha(p)
    # Pin normalizer config and all native/preprocessing modules used by the loss path.
    for p in (
        Path(plan["processor"]) / "policy_postprocessor.json",
        root / "src/lerobot/processor/normalize_processor.py",
        root / "src/lerobot/grad_project/training/goal_contrast_preflight.py",
    ):
        pins[str(p)] = sha(p)
    plan["input_hashes"] = pins
    plan["source_sha256"] = {str(p): sha(p) for p in sources}
    write(out / "geometry_validation.json", validate_geometry(plan))
    write(out / "plan.json", plan)
    return plan


def run(plan_path, out):
    from lerobot.utils.collate import lerobot_collate_fn

    plan = json.loads(plan_path.read_text())
    verify_plan(plan)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.manual_seed(plan["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    policy, pre, post = load_policy(plan)
    geometry = PositionLoss(plan).cuda().float()
    augmented, _ = datasets(plan)
    _, eligible = train_indices(plan)
    records = annotations(plan)
    loader = DataLoader(
        GoalFrames(augmented, plan["seed"]),
        batch_sampler=PairedBatches(eligible, records, plan["seed"], 5),
        num_workers=0,
        collate_fn=lerobot_collate_fn,
    )
    capture = VelocityCapture(policy)
    calibration = []
    parity = {}
    for step, raw in enumerate(loader, 1):
        if step not in (1, 3, 5):
            continue
        batch = prepare(raw, pre)
        noise, times = noise_time(plan["seed"], step)
        if step == 1:
            parity["full_fm_gradient_audit"] = audit_full_fm_gradients(
                policy, capture, geometry, batch, raw, records, noise, times
            )
            # Native forward/scalar and selected-gradient equality with passive hook.
            micro = slice_batch(batch, 8, 10, 16)
            chosen = [
                p
                for n, p in policy.named_parameters()
                if p.requires_grad and ("action_out_proj.weight" in n or "state_proj.weight" in n)
            ]
            policy.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native, _ = policy(micro, noise=noise[8:10], time=times[8:10])
            native_value = float(native.detach())
            original_grad = [g.detach().cpu() for g in torch.autograd.grad(native, chosen)]
            del native
            capture.active = True
            with torch.autocast("cuda", dtype=torch.bfloat16):
                wrapped, _ = policy(micro, noise=noise[8:10], time=times[8:10])
            wrapped_grad = torch.autograd.grad(wrapped, chosen)
            parity["native_fm_scalar_difference"] = abs(native_value - float(wrapped.detach()))
            parity["selected_native_gradient_max_difference"] = max(
                float((a - b.cpu()).abs().max()) for a, b in zip(original_grad, wrapped_grad, strict=True)
            )
            capture.active = False
            capture.clear()
            del wrapped, wrapped_grad, original_grad
            # Tensor inverse normalization must equal the saved inference postprocessor.
            with torch.no_grad():
                parity["inverse_normalization_max_degree_difference"] = float(
                    (geometry.unnormalize(micro["action"]).cpu() - post(micro["action"]).cpu()).abs().max()
                )
            if max(v for v in parity.values() if isinstance(v, (int, float))) != 0:
                raise RuntimeError(f"Native loss/normalization parity failed: {parity}")
        policy.train()
        policy.zero_grad(set_to_none=True)
        fm_metrics = batch_backward(policy, capture, geometry, batch, raw, records, noise, times, 0, "fm")
        fm_norm = grad_norms(policy)
        policy.zero_grad(set_to_none=True)
        aux_metrics = batch_backward(
            policy, capture, geometry, batch, raw, records, noise, times, 1, "position"
        )
        aux_norm = grad_norms(policy)
        if fm_metrics != aux_metrics or not aux_norm["action_expert"] > 0 or not aux_norm["fusion"] > 0:
            raise RuntimeError("Position loss is disconnected or forward changed")
        calibration.append(
            {"step": step, "fm_gradient": fm_norm, "position_gradient": aux_norm, "metrics": aux_metrics}
        )
    ratios = [
        row["fm_gradient"]["action_expert"] / row["position_gradient"]["action_expert"] for row in calibration
    ]
    selected = float(f"{0.05 * float(np.median(ratios)):.2g}")
    if not 1e-5 <= selected <= 10:
        raise RuntimeError(f"Unexpected auxiliary scale {selected}; inspect before training")
    for row in calibration:
        row["selected_peak_expert_gradient_ratio"] = (
            selected * row["position_gradient"]["action_expert"] / row["fm_gradient"]["action_expert"]
        )
    if any(not 0.005 < row["selected_peak_expert_gradient_ratio"] < 0.5 for row in calibration):
        raise RuntimeError("Unstable auxiliary gradient calibration")
    # A geometry-only update must reach actual native inference, not just an auxiliary head.
    policy.zero_grad(set_to_none=True)
    policy.eval()
    micro = slice_batch(batch, 8, 10, 16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        before = policy.predict_action_chunk(micro, noise=noise[8:10]).float().cpu()
    policy.train()
    batch_backward(policy, capture, geometry, batch, raw, records, noise, times, 1, "position")
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=1e-5,
        betas=(0.9, 0.95),
        weight_decay=0,
        foreach=False,
    )
    torch.nn.utils.clip_grad_norm_(
        [p for p in policy.parameters() if p.requires_grad], 10, error_if_nonfinite=True
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    policy.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        after = policy.predict_action_chunk(micro, noise=noise[8:10]).float().cpu()
    parity["position_only_update_native_action_max_change_normalized"] = float((after - before).abs().max())
    if parity["position_only_update_native_action_max_change_normalized"] <= 0:
        raise RuntimeError("Auxiliary update did not affect native generated commands")
    export = out / "native_export"
    policy.save_pretrained(export)
    pre.save_pretrained(export)
    post.save_pretrained(export)
    capture.close()
    del optimizer, policy
    gc.collect()
    torch.cuda.empty_cache()
    sys.path.insert(0, str(lerobot_root() / "project/scripts/tools"))
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

    reloaded = load_policy_preserving_checkpoint_dtype(export, "cuda").float().eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        restored = reloaded.predict_action_chunk(micro, noise=noise[8:10]).float().cpu()
    parity["native_export_reload_max_action_difference"] = float((restored - after).abs().max())
    if parity["native_export_reload_max_action_difference"] != 0:
        raise RuntimeError("Native export/reload failed")
    report = dict(
        **parity,
        calibration=calibration,
        selected_lambda=selected,
        selection="5% median initial action-expert auxiliary/FM gradient norm, three training batches, no evaluation scenes",
        geometry=validate_geometry(plan),
        trainable_core=355428576,
        target="recorded command gripper frame; NOT measured block position",
        proxy="single-time clean estimate using noisyGT, evaluated separately with native pure-noise10step generation",
    )
    write(out / "validation.json", report)
    plan["position_lambda"] = selected
    plan["coefficient_calibration"] = str(out / "validation.json")
    verify_plan(plan)
    write(plan_path, plan)
    (out / "COMPLETE").write_text("Real-data FK/gradient/native-parity/export gates passed.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-plan", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.old_plan:
        build_plan(args.old_plan.resolve(), args.output_dir.resolve())
    elif args.plan:
        run(args.plan.resolve(), args.output_dir.resolve())
    else:
        parser.error("Provide --old-plan to prepare or --plan to validate")


if __name__ == "__main__":
    main()
