"""Real-data gates for context leakage, native parity, gradients and native export."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path

import torch

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.goal_contrast import ContextQuery, PrefixCapture, goal_loss, spatial_goal
from lerobot.grad_project.training.goal_contrast_train import (
    annotations,
    datasets,
    load_policy,
    noise_time,
    prepare,
    query_forward,
    swapped_batch,
    verify_plan,
)
from lerobot.grad_project.training.lora_sp_preflight import fingerprint, sha, write


def grad_norms(policy):
    buckets = {"vision": 0.0, "fusion": 0.0, "action_expert": 0.0, "state": 0.0}
    for name, parameter in policy.named_parameters():
        if parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            raise RuntimeError(f"Nonfinite gradient: {name}")
        group = (
            "vision"
            if ".vision_model." in name
            else "fusion"
            if ".text_model." in name
            else "action_expert"
            if ".lm_expert." in name
            else "state"
        )
        buckets[group] += float(parameter.grad.float().square().sum())
    return {key: math.sqrt(value) for key, value in buckets.items()}


def join(correct, swapped):
    size = len(correct["action"])
    batch = {}
    for key, value in correct.items():
        if isinstance(value, torch.Tensor) and value.ndim and len(value) == size:
            batch[key] = torch.cat([value, swapped[key]], dim=0)
        elif isinstance(value, list) and len(value) == size:
            batch[key] = value + swapped[key]
        else:
            batch[key] = value
    return batch


def teacher_diagnostics(plan, policy, pre, plain, records, out):
    cache = torch.load(Path(plan["cache"]) / "goal_cache.pt", map_location="cpu", weights_only=True)
    selected = [
        next(r for r in records if r["task"] == task and r["color"] == color)
        for color in ("Red", "Yellow", "Wood", "Green", "Blue")
        for task in (0, 1)
    ]
    features = {"full": [], "target_region_only": [], "background_only": []}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row in selected:
            raw = plain[row["offset"] + row["goal"]]
            for variant in features:
                sample = dict(raw)
                image = raw["observation.images.top"].clone()
                # Fixed broad region enclosing all target boxes in review, no episode-specific labels.
                if variant == "target_region_only":
                    saved = image[:, 160:390, 160:460].clone()
                    image.fill_(128)
                    image[:, 160:390, 160:460] = saved
                elif variant == "background_only":
                    image[:, 160:390, 160:460] = 128
                sample["observation.images.top"] = image
                batch = prepare([sample], pre)
                images, _ = policy.prepare_images(batch)
                tokens = policy.model.vlm_with_expert.embed_image(images[0])
                value = spatial_goal(tokens, cache["projection"].cuda()).cpu()[0]
                features[variant].append(value)
    rows = []
    for index in range(0, len(selected), 2):
        item = {"color": selected[index]["color"]}
        for variant, values in features.items():
            item[variant + "_opposite_goal_distance"] = float(1 - values[index] @ values[index + 1])
        rows.append(item)
    # The fixed visual teacher must react to the target-region difference in every color.
    if any(row["target_region_only_opposite_goal_distance"] < 1e-4 for row in rows):
        raise RuntimeError("Target-region goal differences lost by frozen teacher")
    write(
        out / "teacher_region_diagnostic.json",
        {
            "training_only_goal_pairs": rows,
            "region_xyxy": [160, 160, 460, 390],
            "background_shortcut_eliminated": False,
            "interpretation": "Region features distinguish goals; background/arm information remains a confound, not a proven object-only representation",
        },
    )


def run(plan, out):
    out.mkdir(parents=True, exist_ok=False)
    verify_plan(plan)
    torch.set_num_threads(8)
    torch.manual_seed(plan["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    policy, pre, post = load_policy(plan)
    policy.eval()
    _, plain = datasets(plan)
    records = annotations(plan)
    pair = [next(r for r in records if r["task"] == task and r["color"] == "Red") for task in (0, 1)]
    raw = [plain[r["offset"] + r["pre_release"][0]] for r in pair]
    from lerobot.utils.collate import lerobot_collate_fn

    raw = lerobot_collate_fn(raw)
    batch = prepare(raw, pre)
    swapped = swapped_batch(raw, pre, plan["prompts"])
    noise, times = noise_time(plan["seed"], 1, 2)
    chosen = [
        (n, p)
        for n, p in policy.named_parameters()
        if p.requires_grad
        and (
            "action_out_proj.weight" in n
            or "state_proj.weight" in n
            or "text_model.layers.15.input_layernorm.weight" in n
        )
    ]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        native, _ = policy(batch, noise=noise, time=times)
    native_value = float(native.detach())
    native_grad = torch.autograd.grad(native, [p for _, p in chosen], allow_unused=True)
    native_grad = [g.detach().cpu() if g is not None else None for g in native_grad]
    del native
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        before_actions = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(plan["seed"] + 9_000_000)
        head = ContextQuery(policy).cuda()
    wrapper = PrefixCapture(policy, head)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        wrapped, _ = policy(batch, noise=noise, time=times)
    gradient = torch.autograd.grad(wrapped, [p for _, p in chosen], allow_unused=True)
    max_gradient = max(
        float((a - b.cpu()).abs().max()) for a, b in zip(native_grad, gradient, strict=True) if a is not None
    )
    scalar_difference = abs(native_value - float(wrapped.detach()))
    del gradient, wrapped
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        q1 = query_forward(policy, head, batch, noise, times)
        perturbed = dict(batch)
        perturbed["action"] = torch.randn_like(batch["action"]) * 100
        q2 = query_forward(policy, head, perturbed, noise.flip(-1) * 17, 1 - times)
        wrong_q = query_forward(policy, head, swapped, noise, times)
        after_actions = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    leakage = float((q1 - q2).abs().max())
    language_change = float((q1 - wrong_q).abs().max())
    prediction_parity = float((before_actions - after_actions).abs().max())
    if max(scalar_difference, max_gradient, leakage, prediction_parity) != 0 or language_change <= 0:
        raise RuntimeError(
            f"Parity/leakage/language gate failed {scalar_difference, max_gradient, leakage, prediction_parity, language_change}"
        )
    teacher_diagnostics(plan, policy, pre, plain, records, out)
    policy.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fm, _ = policy(batch, noise=noise, time=times)
    fm.backward()
    fm_norms = grad_norms(policy)
    policy.zero_grad(set_to_none=True)
    targets = torch.load(Path(plan["cache"]) / "goal_cache.pt", map_location="cpu", weights_only=True)[
        "targets"
    ]
    own = torch.stack([targets[r["episode"]] for r in pair]).cuda()
    joined = join(batch, swapped)
    initial_fusion = fingerprint(
        (n, p) for n, p in policy.named_parameters() if ".text_model.layers.15." in n
    )
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad] + list(head.parameters()),
        lr=1e-5,
        betas=(0.9, 0.95),
        weight_decay=0,
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        query = query_forward(policy, head, joined, torch.cat([noise] * 2), torch.cat([times] * 2))
        aux, stats = goal_loss(query[:2], query[2:], own, own.flip(0))
        loss = aux.mean()
    loss.backward()
    aux_norms = grad_norms(policy)
    ratio = plan["lambda"] * aux_norms["fusion"] / fm_norms["fusion"]
    if not aux_norms["vision"] > 0 or not aux_norms["fusion"] > 0 or not aux_norms["state"] > 0:
        raise RuntimeError("Auxiliary loss disconnected from actual policy")
    if aux_norms["action_expert"] != 0:
        raise RuntimeError("Context auxiliary unexpectedly depends on action suffix")
    if not 1e-5 < ratio < 1:
        raise RuntimeError(f"Initial weighted fusion gradient ratio needs review: {ratio}")
    torch.nn.utils.clip_grad_norm_(
        [p for p in policy.parameters() if p.requires_grad] + list(head.parameters()),
        10,
        error_if_nonfinite=True,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    changed_fusion = (
        fingerprint((n, p) for n, p in policy.named_parameters() if ".text_model.layers.15." in n)
        != initial_fusion
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        updated = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    action_delta = float((updated - before_actions).abs().max())
    if not changed_fusion or action_delta <= 0:
        raise RuntimeError("Auxiliary-only update did not reach action generation")
    head.clear()
    export = out / "native_export"
    policy.save_pretrained(export)
    pre.save_pretrained(export)
    post.save_pretrained(export)
    wrapper.close()
    head.close()
    del optimizer, policy, head
    gc.collect()
    torch.cuda.empty_cache()
    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

    reloaded = load_policy_preserving_checkpoint_dtype(export, "cuda").float().eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        restored = reloaded.predict_action_chunk(batch, noise=noise).float().cpu()
    reload_error = float((updated - restored).abs().max())
    if reload_error != 0:
        raise RuntimeError("Native export/reload predictions changed")
    verify_plan(plan)
    result = {
        "native_fm_scalar_max_diff": scalar_difference,
        "selected_native_gradient_max_diff": max_gradient,
        "selected_gradient_names": [n for n, _ in chosen],
        "native_forecast_max_diff": prediction_parity,
        "query_change_under_action_noise_time_corruption": leakage,
        "query_change_when_instruction_swapped": language_change,
        "native_fm_grad_norms": fm_norms,
        "unweighted_aux_grad_norms": aux_norms,
        "weighted_aux_to_fm_fusion_gradient_ratio_at_peak_lambda": ratio,
        "auxiliary_updates_actual_fusion": changed_fusion,
        "auxiliary_only_update_normalized_action_max_change": action_delta,
        "native_save_reload_forecast_max_diff": reload_error,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "efficacy_result": False,
        "training_weights_reused": False,
        "plan_sha256": sha(Path(plan["plan_path"])),
        "limits": [
            "Small execution smoke, not proof of reduced placement bias",
            "Full-image targets include arm/background",
            "Pre-release goals do not establish successful block placement",
        ],
    }
    write(out / "validation.json", result)
    (out / "COMPLETE").write_text("Native parity/leakage/policy-gradient/export gates passed.\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.plan.read_text()), args.output_dir)


if __name__ == "__main__":
    main()
