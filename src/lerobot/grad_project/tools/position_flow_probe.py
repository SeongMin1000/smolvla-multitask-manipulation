"""Read-only OFF/ON diagnostic: noisy-ground-truth training proxy versus native flow path.

Denoising iterations below are computation states, NOT time steps of a robot
rollout. No optimizer, checkpoint mutation, deployment or hardware interaction.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.grad_project.inference.tfcag_experiment import source_parts
from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.goal_contrast import PairedBatches
from lerobot.grad_project.training.goal_contrast_train import (
    annotations,
    load_policy,
    train_indices,
    verify_plan,
)
from lerobot.grad_project.training.lora_sp_long_train import prepare
from lerobot.grad_project.training.lora_sp_preflight import sha, write
from lerobot.grad_project.training.position_loss import ActionUnnormalize, VelocityCapture, clean_estimate


class NativeTrace:
    """Observe the stock denoiser and return its unmodified output."""

    def __init__(self, model):
        self.model = model
        self.original = model.denoise_step
        self.records = []
        self.prefix = None

    def __enter__(self):
        def wrapped(**kwargs):
            velocity = self.original(**kwargs)
            x, t = kwargs["x_t"], kwargs["timestep"]
            if self.prefix is None:
                self.prefix = {k: kwargs[k] for k in ("prefix_pad_masks", "past_key_values")}
            # Reproduce stock arithmetic before converting the BF16 velocity to FP32.
            next_x = x + (-1.0 / self.model.config.num_steps) * velocity
            estimate = x.float() - t[:, None, None].float() * velocity.float()
            self.records.append(
                {
                    "x": x.detach().cpu(),
                    "velocity": velocity.detach().float().cpu(),
                    "estimate": estimate.detach().cpu(),
                    "next_x": next_x.detach().cpu(),
                    "time": t.detach().cpu(),
                    "velocity_dtype": str(velocity.dtype),
                }
            )
            return velocity

        self.model.denoise_step = wrapped
        return self

    def __exit__(self, *_args):
        self.model.denoise_step = self.original


def select_cases(plan):
    root = lerobot_root()
    original = json.loads((root / "var/research/task_prompt_conditioning_20261019/manifest.json").read_text())
    flat = [dict(c) for group in original["groups"].values() for c in group]
    selected = []
    for c in flat:
        if c["dataset"] == "original" and c["protocol"] == "release_chunk":
            c["partition"] = "heldout_clean" if c["source"] == "clean" else "heldout_added"
            selected.append(c)
    dense = pd.DataFrame(
        [
            c
            for c in flat
            if c["source"] == "Original865_Task2"
            and c["protocol"] == "full_descent_refresh"
            and c["release_frame"] - c["frame"] + 1 >= 50
        ]
    )
    for _, part in dense.groupby(["episode", "color"]):
        part = part.sort_values("frame")
        for index in sorted({0, len(part) // 2, len(part) - 1}):
            c = part.iloc[index].dropna().to_dict()
            c["partition"] = "heldout_added"
            selected.append(c)
    cases = []
    for c in selected:
        episode = int(c["episode"]) + (625 if c["source"] == "Task1_branch" else 0)
        assert episode in plan["excluded_episodes"]
        frame, release = int(c["frame"]), int(c["release_frame"])
        if c["protocol"] == "release_chunk":
            offset = release - frame
            windows = {
                "release_last15": [offset - 14, offset + 1],
                "pre_trigger_last15": [offset - 15, offset],
            }
        else:
            windows = {"common50_before_release": [0, 50]}
        cases.append(
            {
                "partition": c["partition"],
                "source": c["source"],
                "task": c["task"],
                "color": c["color"],
                "episode": episode,
                "frame": frame,
                "index": int(c["load_index"]),
                "release": release,
                "protocol": c["protocol"],
                "noise_draw": int(c["noise_draw"]),
                "noise_seed": int(c["seed"]),
                "windows": windows,
            }
        )
    records = annotations(plan)
    lookup = {r["episode"]: r for r in records}
    _, eligible = train_indices(plan)
    for requests in PairedBatches(eligible, records, plan["seed"], 5):
        for step, position, index, episode in requests[8:]:
            r = lookup[episode]
            frame = index - r["offset"]
            lo, hi = max(0, r["transport"][0] - frame), min(50, r["release"] - frame)
            assert 0 <= lo < hi <= 50
            cases.append(
                {
                    "partition": "training_pairs",
                    "source": "train_original865",
                    "task": f"Task{r['task'] + 1}",
                    "color": r["color"],
                    "episode": episode,
                    "frame": frame,
                    "index": index,
                    "release": r["release"],
                    "protocol": "reviewed_phase",
                    "noise_draw": 0,
                    "schedule_step": step,
                    "position": position,
                    "windows": {"training_position_band": [lo, hi]},
                }
            )
    for i, case in enumerate(cases):
        case["case_id"] = i
    return cases


def case_noise(case, seed):
    if case["partition"] == "training_pairs":
        generator = torch.Generator().manual_seed(seed + 2_000_000 + case["schedule_step"])
        noise = torch.randn(16, 50, 32, generator=generator)
        times = torch.rand(16, generator=generator).pow(1 / 1.5) * 0.999 + 0.001
        return noise[case["position"]], times[case["position"]]
    noise = torch.randn(50, 32, generator=torch.Generator().manual_seed(case["noise_seed"]))
    generator = torch.Generator().manual_seed(case["noise_seed"] + 9_000_000)
    return noise, torch.rand((), generator=generator).pow(1 / 1.5) * 0.999 + 0.001


def aggregate(frame):
    keys = ["model", "partition", "source", "task", "protocol", "window", "path", "stage"]
    metrics = ["planar_rmse_mm", "planar_mse_mm2", "position_loss", "positive_toward_mm", "signed_toward_mm"]
    episode = frame.groupby(keys + ["color", "episode"], as_index=False)[metrics].mean()
    colors = episode.groupby(keys + ["color"], as_index=False)[metrics].mean()
    macro = colors.groupby(keys, as_index=False)[metrics].mean()
    return episode, colors, macro


def run(plan_path, out):
    import sys

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from analyze_smolvla_descent_slot_direction import URDFFK

    plan = json.loads(plan_path.read_text())
    verify_plan(plan)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    cases = select_cases(plan)
    write(out / "cases.json", cases)
    pd.DataFrame(cases).groupby(["partition", "task", "protocol", "color"]).size().rename("contexts").to_csv(
        out / "coverage.csv"
    )
    noises, times = zip(*(case_noise(c, plan["seed"]) for c in cases), strict=True)
    noises, times = torch.stack(noises), torch.stack(times)
    torch.save({"noise": noises, "random_times": times}, out / "fixed_noise_times.pt")
    policy_paths = {
        "OFF": Path(plan["historical_control"]) / "checkpoints/040000/pretrained_model",
        "ON": plan_path.parent / "ON/checkpoints/040000/pretrained_model",
    }
    weights = {mode: sha(p / "model.safetensors") for mode, p in policy_paths.items()}
    sources = [Path(__file__), root / "src/lerobot/policies/smolvla/modeling_smolvla.py", plan_path]
    write(
        out / "manifest.json",
        {
            "plan": str(plan_path),
            "models": {k: str(v) for k, v in policy_paths.items()},
            "weight_sha256": weights,
            "source_sha256": {str(p): sha(p) for p in sources},
            "cases": len(cases),
            "time_grid": [1 - i / 10 for i in range(10)],
            "microbatch": 8,
            "precision": "FP32weights/BF16compute; nativeEuler dtype preserved",
            "image_augmentation": False,
            "comparison": "Own training-pair and heldout scenes, same inputs/noise/times per OFF/ON",
            "paths": [
                "teacher_full",
                "teacher_cached",
                "generation_estimate",
                "generation_iterate",
                "teacher_random",
                "generation_final",
                "fp32_euler_final",
            ],
            "limits": [
                "No training/physical rollout; denoising iteration is not physical execution time",
                "No claim a proxy gap causes failure; extra paths are diagnostic and do not alter deployed policy",
                "Reused heldout data/one training seed/teacher contains ground-truth interpolation",
                "Probe training frames use unaugmented images, unlike stochastic color augmentation in training",
            ],
        },
    )
    data = LeRobotDataset(
        plan["dataset"],
        root=Path(plan["data_root"]),
        return_uint8=True,
        video_backend="torchcodec",
        delta_timestamps={"action": [i / 30 for i in range(50)]},
    )
    truth = source_parts(
        {"original": Path(plan["data_root"])},
        {"cases": [{"episode": c["episode"], "source": "global", "dataset": "original"} for c in cases]},
    )
    geo_dir = root / "outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation"
    fk = URDFFK(plan["urdf"])
    normal = np.array(plan["table_plane_normal"])
    plane = np.eye(3) - np.outer(normal, normal)
    slots = {
        (r.source, r.color): np.array([r.x_m, r.y_m, r.z_m])
        for r in pd.read_csv(geo_dir / "task1_slot_references.csv").itertuples()
        if r.tcp_local_z_offset_m == 0
    }
    centers = json.loads(
        (root / "var/research/chunk_horizon_async_replay_20261021/task2_center_references.json").read_text()
    )
    transform = ActionUnnormalize(Path(plan["processor"]))
    reference_points, directions = {}, {}
    for c in cases:
        commands = truth["original", c["episode"]]
        target = fk.points(commands[c["release"]])
        family = "clean" if c["source"] == "clean" else "branch"
        if c["task"] == "Task2":
            direction = plane @ (slots[family, c["color"]] - target)
        else:
            family = "clean" if c["source"] == "clean" else "original865"
            direction = plane @ (np.array(centers[str((family, c["color"]))]["position_m"]) - target)
        norm = np.linalg.norm(direction)
        directions[c["case_id"]] = direction / norm if norm > 0.005 else np.full(3, np.nan)
        available = commands[c["frame"] : c["frame"] + 50]
        padded = np.concatenate([available, np.repeat(available[-1:], 50 - len(available), axis=0)])
        reference_points[c["case_id"]] = fk.points(padded)
    rows = []

    def score(mode, subset, normalized, path, stage, times_now):
        physical = transform(normalized.detach().cpu().float()).numpy()
        predicted = fk.points(physical.astype(np.float64))
        for j, c in enumerate(subset):
            for window, (lo, hi) in c["windows"].items():
                error = (predicted[j, lo:hi] - reference_points[c["case_id"]][lo:hi]) @ plane * 1000
                signed = error @ directions[c["case_id"]]
                mse = float(np.square(error).sum(1).mean())
                rows.append(
                    {
                        "model": mode,
                        "case_id": c["case_id"],
                        "partition": c["partition"],
                        "source": c["source"],
                        "task": c["task"],
                        "protocol": c["protocol"],
                        "color": c["color"],
                        "episode": c["episode"],
                        "frame": c["frame"],
                        "noise_draw": c["noise_draw"],
                        "window": window,
                        "path": path,
                        "stage": stage,
                        "time": float(times_now[j]),
                        "scored_frames": hi - lo,
                        "planar_rmse_mm": mse**0.5,
                        "planar_mse_mm2": mse,
                        "position_loss": mse / 100,
                        "positive_toward_mm": float(np.maximum(signed, 0).mean()),
                        "signed_toward_mm": float(signed.mean()),
                    }
                )

    began = time.monotonic()
    validations = []
    for mode, checkpoint in policy_paths.items():
        policy, pre, post = load_policy(dict(plan, parent=str(checkpoint)))
        policy.eval().requires_grad_(False)
        if policy.config.num_steps != 10 or not policy.config.use_cache or policy.config.adapt_to_pi_aloha:
            raise RuntimeError("Unexpected native sampler configuration")
        capture = VelocityCapture(policy)
        arrays = {}
        model_validation = {
            "model": mode,
            "passive_trace_max_abs": 0.0,
            "trace_last_update_max_abs": 0.0,
            "inference_target_independence_max_abs": 0.0,
            "inverse_normalizer_max_abs": 0.0,
            "cached_vs_full_velocity_max_abs": 0.0,
            "last_estimate_vs_native_max_abs": 0.0,
        }
        for first in range(0, len(cases), 8):
            subset = cases[first : first + 8]
            samples = []
            for c in subset:
                sample = data[c["index"]]
                if int(sample["episode_index"]) != c["episode"] or int(sample["frame_index"]) != c["frame"]:
                    raise RuntimeError("Input alignment changed")
                sample["task"] = plan["prompts"][int(c["task"][-1]) - 1]
                samples.append(sample)
            batch = prepare(samples, pre)
            noise = noises[first : first + len(subset)].cuda()
            native_batch = {k: v for k, v in batch.items() if k != "action"}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                if first == 0:
                    policy.reset()
                    baseline = policy.predict_action_chunk(batch, noise=noise).float().cpu()
                policy.reset()
                with NativeTrace(policy.model) as trace:
                    final = policy.predict_action_chunk(native_batch, noise=noise)
                if len(trace.records) != 10:
                    raise RuntimeError("Wrong denoising count")
                if first == 0:
                    model_validation["passive_trace_max_abs"] = float((final.cpu() - baseline).abs().max())
                    model_validation["inference_target_independence_max_abs"] = model_validation[
                        "passive_trace_max_abs"
                    ]
                    model_validation["inverse_normalizer_max_abs"] = float(
                        (transform(final.cpu()) - post(final).cpu()).abs().max()
                    )
                native_update = trace.records[-1]["next_x"][..., :6]
                model_validation["trace_last_update_max_abs"] = max(
                    model_validation["trace_last_update_max_abs"],
                    float((final.cpu() - native_update).abs().max()),
                )
                model_validation["last_estimate_vs_native_max_abs"] = max(
                    model_validation["last_estimate_vs_native_max_abs"],
                    float((final.cpu() - trace.records[-1]["estimate"][..., :6]).abs().max()),
                )
                score(mode, subset, final, "generation_final", 10, torch.zeros(len(subset)))
                clean_target = policy.prepare_action(batch).float()
                for j, record in enumerate(trace.records):
                    times_now = record["time"].cuda()
                    score(mode, subset, record["estimate"], "generation_estimate", j, times_now.cpu())
                    score(mode, subset, record["next_x"], "generation_iterate", j + 1, times_now.cpu())
                    capture.clear()
                    capture.active = True
                    policy(batch, noise=noise, time=times_now, reduction="none")
                    full_velocity = capture.value
                    capture.active = False
                    estimate = clean_estimate(batch["action"], full_velocity, noise, times_now)
                    score(mode, subset, estimate, "teacher_full", j, times_now.cpu())
                    mixed = times_now[:, None, None] * noise + (1 - times_now[:, None, None]) * clean_target
                    cached_velocity = policy.model.denoise_step(x_t=mixed, timestep=times_now, **trace.prefix)
                    model_validation["cached_vs_full_velocity_max_abs"] = max(
                        model_validation["cached_vs_full_velocity_max_abs"],
                        float((cached_velocity.float() - full_velocity.float()).abs().max()),
                    )
                    cached_estimate = mixed.float() - times_now[:, None, None] * cached_velocity.float()
                    score(mode, subset, cached_estimate, "teacher_cached", j, times_now.cpu())
                    capture.clear()
                sampled_times = times[first : first + len(subset)].cuda()
                capture.active = True
                fm, _ = policy(batch, noise=noise, time=sampled_times, reduction="none")
                random_estimate = clean_estimate(batch["action"], capture.value, noise, sampled_times)
                capture.active = False
                capture.clear()
                score(mode, subset, random_estimate, "teacher_random", -1, sampled_times.cpu())
                # Diagnostic arithmetic sensitivity only: keep model, initial noise and prefix fixed.
                x = noise
                for j in range(10):
                    t = torch.full((len(subset),), 1 - j / 10, device="cuda")
                    v = policy.model.denoise_step(x_t=x, timestep=t, **trace.prefix)
                    x = x + (-0.1) * v.float()
                score(mode, subset, x, "fp32_euler_final", 10, torch.zeros(len(subset)))
            arrays[f"batch_{first:04d}_native_final"] = final.float().cpu()
            arrays[f"batch_{first:04d}_teacher_random"] = random_estimate.cpu()
            arrays[f"batch_{first:04d}_fp32_euler_final"] = x.cpu()
            arrays[f"batch_{first:04d}_fm_random"] = fm.cpu()
            arrays[f"batch_{first:04d}_latent"] = torch.stack([r["x"] for r in trace.records])
            arrays[f"batch_{first:04d}_velocity"] = torch.stack([r["velocity"] for r in trace.records])
            arrays[f"batch_{first:04d}_velocity_dtype"] = trace.records[0]["velocity_dtype"]
            write(
                out / "status.json",
                {
                    "state": "running",
                    "model": mode,
                    "done": min(first + 8, len(cases)),
                    "total": len(cases),
                    "elapsed_seconds": time.monotonic() - began,
                },
            )
            print(mode, min(first + 8, len(cases)), "/", len(cases), flush=True)
        if (
            max(
                model_validation[k]
                for k in ["passive_trace_max_abs", "trace_last_update_max_abs", "inverse_normalizer_max_abs"]
            )
            > 1e-5
        ):
            raise RuntimeError(f"Native parity failed: {model_validation}")
        torch.save(arrays, out / (mode + "_trace.pt"))
        validations.append(model_validation)
        pd.DataFrame(rows).to_csv(out / "scene_scores.csv", index=False)
        capture.close()
        del policy, pre, post, trace, batch, noise, arrays, final, full_velocity, cached_velocity, x
        gc.collect()
        torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    episode, colors, macro = aggregate(frame)
    episode.to_csv(out / "episode_scores.csv", index=False)
    colors.to_csv(out / "color_scores.csv", index=False)
    macro.to_csv(out / "macro_scores.csv", index=False)
    keys = ["partition", "source", "task", "protocol", "window", "path", "stage"]
    paired = macro[macro.model == "ON"].merge(
        macro[macro.model == "OFF"].drop(columns="model"),
        on=keys,
        suffixes=("_on", "_off"),
        validate="one_to_one",
    )
    for metric in [
        "planar_rmse_mm",
        "planar_mse_mm2",
        "position_loss",
        "positive_toward_mm",
        "signed_toward_mm",
    ]:
        paired[metric + "_delta"] = paired[metric + "_on"] - paired[metric + "_off"]
    paired.to_csv(out / "paired_macro.csv", index=False)
    unchanged = all(sha(p / "model.safetensors") == weights[mode] for mode, p in policy_paths.items())
    if not unchanged:
        raise RuntimeError("Checkpoint weights changed")
    verify_plan(plan)
    write(
        out / "validation.json",
        {
            "models": validations,
            "all_weights_and_pinned_sources_unchanged": unchanged,
            "contexts": len(cases),
            "no_optimizer_or_backpropagation": True,
            "physical_evaluation": False,
        },
    )
    write(
        out / "status.json",
        {"state": "complete", "elapsed_seconds": time.monotonic() - began, "contexts": len(cases)},
    )
    (out / "COMPLETE").write_text("Read-only training-proxy/native-flow-path diagnostic complete.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
