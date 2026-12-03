"""Frozen575/fullFT/PCGrad/LoRA-SP paired command-FK diagnostics on previously locked scenes.

No physical rollout: each chunk is conditioned on a recorded observation. Long
prefixes are open-loop command forecasts, not generated subsequent observations.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.grad_project.inference.tfcag_experiment import save_arrays, sha, source_parts, write_json
from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.lora_sp import load_checkpoint

METRICS = [
    "planar_rmse_mm",
    "positive_toward_mm",
    "signed_toward_mm",
    "gripper_command_mae",
    "signed_error_growth_mm",
]
MODELS = ["BASE575", "LORASP_001000", "LORASP_005000", "LORASP_010000"]
KEYS = ["model", "source", "task", "protocol", "window", "episode", "color"]


def scoring_windows(context: dict, available: int) -> dict[str, tuple[int, int]]:
    before = min(50, available, context["release_frame"] - context["frame"] + 1)
    if before <= 0:
        return {}
    windows = {f"prefix{h}_clipped": (0, min(h, before)) for h in [5, 15, 30, 40, 50]}
    if before == 50:
        windows.update({f"common{h}_before_release": (0, h) for h in [5, 15, 30, 40, 50]})
    if context["protocol"] == "release_chunk":
        offset = context["release_frame"] - context["frame"]
        if offset < min(50, available):
            windows["release_last15"] = (max(0, offset - 14), offset + 1)
    return windows


def error_metrics(error_mm: np.ndarray, direction: np.ndarray, gripper: np.ndarray) -> dict:
    error_mm, direction = np.asarray(error_mm), np.asarray(direction)
    if error_mm.ndim != 2 or error_mm.shape[1] != 3 or not len(error_mm):
        raise ValueError("Expected nonempty N-by3 positional error")
    if not np.isfinite(error_mm).all() or len(gripper) != len(error_mm):
        raise ValueError("Invalid command errors")
    valid = bool(np.isfinite(direction).all())
    if valid and not np.isclose(np.linalg.norm(direction), 1, atol=1e-6):
        raise ValueError("Direction must have unit norm")
    signed = error_mm @ direction
    return {
        "frames": len(error_mm),
        "squared": float(np.square(error_mm).sum()),
        "positive": float(np.maximum(signed, 0).sum()) if valid else np.nan,
        "signed": float(signed.sum()) if valid else np.nan,
        "peak_planar_mm": float(np.linalg.norm(error_mm, axis=1).max()),
        "peak_toward_mm": float(max(0, signed.max())) if valid else np.nan,
        "gripper_sum": float(np.sum(gripper)),
        "signed_error_growth_mm": float(signed[-1] - signed[0]) if valid else np.nan,
    }


def summarize(out: Path, rows: list[dict]):
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "episode_noise_scores.csv", index=False)
    episode = raw.groupby(KEYS, as_index=False)[METRICS].mean()
    peaks = raw.groupby(KEYS, as_index=False)[["peak_planar_mm", "peak_toward_mm"]].max()
    episode = episode.merge(peaks, on=KEYS, validate="one_to_one")
    episode.to_csv(out / "episode_scores.csv", index=False)
    color_keys = KEYS[:5] + ["color"]
    colors = episode.groupby(color_keys, as_index=False)[METRICS].mean()
    counts = []
    for key, part in episode.groupby(color_keys):
        row = dict(zip(color_keys, key, strict=True)) | {"episodes": len(part)}
        for metric in ["planar", "toward"]:
            values = part[f"peak_{metric}_mm"].dropna()
            row[f"{metric}_max_mm"] = values.max()
            row[f"{metric}_valid_episodes"] = len(values)
            for threshold in [10, 20]:
                row[f"{metric}_ge{threshold}_count"] = int((values >= threshold).sum())
                row[f"{metric}_ge{threshold}_fraction"] = float((values >= threshold).mean())
        counts.append(row)
    colors = colors.merge(pd.DataFrame(counts), on=color_keys, validate="one_to_one")
    colors.to_csv(out / "summary_by_color.csv", index=False)
    macro_metrics = METRICS + [f"{m}_ge{t}_fraction" for m in ["planar", "toward"] for t in [10, 20]]
    macro = colors.groupby(KEYS[:5], as_index=False)[macro_metrics].mean()
    macro.to_csv(out / "summary_macro.csv", index=False)
    pair_keys = KEYS[1:5]
    baseline = macro[macro.model == "BASE575"].drop(columns="model")
    paired = macro.merge(baseline, on=pair_keys, suffixes=("", "_baseline"), validate="many_to_one")
    for metric in macro_metrics:
        paired[metric + "_delta"] = paired[metric] - paired[metric + "_baseline"]
    paired.to_csv(out / "paired_vs_575.csv", index=False)
    primary = paired[
        ((paired.task == "Task2") & (paired.window == "common50_before_release"))
        | (paired.window == "release_last15")
    ]
    primary.to_csv(out / "primary_comparison.csv", index=False)
    color_baseline = colors[colors.model == "BASE575"].drop(columns="model")
    color_pairs = colors.merge(
        color_baseline, on=pair_keys + ["color"], suffixes=("", "_baseline"), validate="many_to_one"
    )
    for metric in METRICS:
        color_pairs[metric + "_delta"] = color_pairs[metric] - color_pairs[metric + "_baseline"]
    color_pairs.to_csv(out / "paired_by_color.csv", index=False)
    # Every tail event remains inspectable, including its episode and actual value.
    for metric in ["planar", "toward"]:
        for threshold in [10, 20]:
            episode[episode[f"peak_{metric}_mm"] >= threshold].to_csv(
                out / f"{metric}_ge{threshold}_episode_values.csv", index=False
            )


def score(root: Path, out: Path, groups: dict, roots: dict, labels: list[str]):
    from analyze_smolvla_descent_slot_direction import URDFFK

    geometry = root / "outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation"
    geo = json.loads((geometry / "validation.json").read_text())
    fk = URDFFK(geo["urdf"])
    fk.validate()
    normal = np.asarray(geo["table_plane_normal"])
    plane = np.eye(3) - np.outer(normal, normal)
    slots = {
        (r.source, r.color): np.array([r.x_m, r.y_m, r.z_m])
        for r in pd.read_csv(geometry / "task1_slot_references.csv").itertuples()
        if r.tcp_local_z_offset_m == 0
    }
    centers = json.loads(
        (root / "var/research/chunk_horizon_async_replay_20261021/task2_center_references.json").read_text()
    )
    actions = source_parts(roots, groups)
    rows = []
    for label in labels:
        accumulated = {}
        with np.load(out / f"{label}_actions.npz") as forecasts:
            for group, contexts in groups.items():
                predictions = forecasts[group]
                points = fk.points(predictions.astype(np.float64))
                for i, c in enumerate(contexts):
                    episode = c["episode"] + (625 if c["source"] == "Task1_branch" else 0)
                    truth = actions[c["dataset"], episode]
                    frame = c["frame"]
                    available = min(50, len(truth) - frame)
                    windows = scoring_windows(c, available)
                    if not windows:
                        continue
                    target = fk.points(truth[c["release_frame"]])
                    if c["task"] == "Task2":
                        family = "clean" if c["source"] == "clean" else "branch"
                        direction = plane @ (slots[family, c["color"]] - target)
                    else:
                        family = "clean" if c["source"] == "clean" else "original865"
                        center = centers[str((family, c["color"]))]["position_m"]
                        direction = plane @ (np.asarray(center) - target)
                    norm = np.linalg.norm(direction)
                    direction = direction / norm if norm > 0.005 else np.full(3, np.nan)
                    errors = (
                        (points[i, :available] - fk.points(truth[frame : frame + available])) @ plane * 1000
                    )
                    gripper = np.abs(predictions[i, :available, 5] - truth[frame : frame + available, 5])
                    for window, (first, last) in windows.items():
                        metrics = error_metrics(errors[first:last], direction, gripper[first:last])
                        key = (
                            label,
                            c["source"],
                            c["task"],
                            c["protocol"],
                            window,
                            episode,
                            c["color"],
                            c["noise_draw"],
                        )
                        values = accumulated.setdefault(key, [])
                        values.append(metrics)
        for key, values in accumulated.items():
            count = sum(v["frames"] for v in values)
            rows.append(
                dict(zip(KEYS + ["noise_draw"], key, strict=True))
                | {
                    "scored_frames": count,
                    "planar_rmse_mm": np.sqrt(sum(v["squared"] for v in values) / count),
                    "positive_toward_mm": sum(v["positive"] for v in values) / count,
                    "signed_toward_mm": sum(v["signed"] for v in values) / count,
                    "peak_planar_mm": max(v["peak_planar_mm"] for v in values),
                    "peak_toward_mm": max(v["peak_toward_mm"] for v in values),
                    "gripper_command_mae": sum(v["gripper_sum"] for v in values) / count,
                    "signed_error_growth_mm": float(np.mean([v["signed_error_growth_mm"] for v in values])),
                }
            )
        logging.info("Scored %s", label)
    summarize(out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--case-plan", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    from analyze_smolvla_gradient_conflict import prepare_torch_batch, resolve_local_path
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    experiment = args.experiment.resolve()
    training = json.loads((experiment / "experiment_manifest.json").read_text())
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=args.score_only)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")],
        force=True,
    )
    original_path = root / "var/research/task_prompt_conditioning_20261019/manifest.json"
    original = json.loads(original_path.read_text())
    groups = original["groups"]
    if args.smoke:
        groups = {key: current[:8] for key, current in groups.items()}
    roots = {
        "original": Path(training["data_root"]),
        "later": resolve_local_path("eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged"),
    }
    if args.score_only:
        saved = json.loads((out / "manifest.json").read_text())
        score(root, out, saved["groups"], roots, saved["models"])
        return
    specifications = json.loads(args.case_plan.read_text())
    cases = {label: Path(spec["path"]) for label, spec in specifications.items()}
    weights = {label: sha(path / "model.safetensors") for label, path in cases.items()}
    assert weights["BASE575"] == training["parent_sha256"]
    excluded = set(training["excluded_episodes"])
    for current in groups.values():
        for c in current:
            if c["dataset"] == "original":
                episode = c["episode"] + (625 if c["source"] == "Task1_branch" else 0)
                assert episode in excluded
    manifest = {
        "experiment": str(experiment),
        "models": {k: str(v) for k, v in cases.items()},
        "model_sha256": weights,
        "specifications": specifications,
        "groups": groups,
        "roots": {k: str(v) for k, v in roots.items()},
        "smoke": args.smoke,
        "precision": "FP32 weights/BF16 compute, batch8",
        "prompts": original["prompts"],
        "source_sha256": {
            str(p): sha(p)
            for p in [Path(__file__), root / "src/lerobot/grad_project/training/lora_sp.py", original_path]
        },
        "limits": [
            "Recorded-scene command FK; not physical robot success or measured block displacement.",
            "Parent865/normalizer saw reserved episodes; not unseen validation.",
            "Later corrected127 data have changed hover targets and recording conditions; report separately.",
            "One training seed and no same-recipe ordinary LoRA/fullFT control.",
            "Tail events are any command exceeding threshold across fixed scenes/noise, not failure probability.",
            "No asynchronous queue replay or generated-observation closed loop in this evaluation.",
        ],
    }
    write_json(out / "manifest.json", manifest)
    identifiers = {
        "original": training["dataset"],
        "later": "eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged",
    }
    datasets = {
        key: LeRobotDataset(identifiers[key], root=value, return_uint8=True) for key, value in roots.items()
    }
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    root / "var/research/task_prompt_conditioning_20261019"
    reference_path = Path(training["old_experiment"]) / "evaluation/BASE575_actions.npz"
    references = {task: np.load(reference_path) for task in ["Task1", "Task2"]}
    started, parity = time.monotonic(), 0.0
    try:
        for label, path in cases.items():
            policy = (
                load_policy_preserving_checkpoint_dtype(path, "cuda").float()
                if specifications[label]["kind"] == "standard"
                else load_checkpoint(path, "cuda")
            )
            policy.eval().requires_grad_(False)
            from lerobot.configs.policies import PreTrainedConfig

            processor_config = PreTrainedConfig.from_pretrained(training["processor"])
            for key in ("input_features", "output_features", "normalization_mapping"):
                setattr(policy.config, key, copy.deepcopy(getattr(processor_config, key)))
            pre, post = make_pre_post_processors(
                policy_cfg=policy.config, pretrained_path=Path(training["processor"])
            )
            forecasts = {}
            for group, current in groups.items():
                predictions = []
                for first in range(0, len(current), 8):
                    selected = current[first : first + 8]
                    raw = []
                    for c in selected:
                        sample = datasets[c["dataset"]][c["load_index"]]
                        episode = c["episode"] + (625 if c["source"] == "Task1_branch" else 0)
                        assert (
                            int(sample["episode_index"]) == episode
                            and int(sample["frame_index"]) == c["frame"]
                        )
                        sample.pop("action", None)
                        sample["task"] = original["prompts"][c["task"]]
                        raw.append(sample)
                    batch = prepare_torch_batch(raw, pre, torch.device("cuda"))
                    noise = torch.stack(
                        [
                            torch.randn(50, 32, generator=torch.Generator().manual_seed(c["seed"]))
                            for c in selected
                        ]
                    ).cuda()
                    policy.reset()
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        values = post(policy.predict_action_chunk(batch, noise=noise)).float().cpu().numpy()
                    assert values.shape == (len(selected), 50, 6) and np.isfinite(values).all()
                    if label == "BASE575":
                        expected = np.stack(
                            [references[c["task"]][group][first + i] for i, c in enumerate(selected)]
                        )
                        discrepancy = float(np.abs(values - expected).max())
                        parity = max(parity, discrepancy)
                        assert discrepancy <= 1e-4, (group, first, discrepancy)
                    predictions.append(values)
                    write_json(
                        out / "status.json",
                        {
                            "stage": "inference",
                            "model": label,
                            "group": group,
                            "done": min(first + 8, len(current)),
                            "group_total": len(current),
                            "elapsed_seconds": time.monotonic() - started,
                        },
                    )
                forecasts[group] = np.concatenate(predictions)
                save_arrays(out / f"{label}_actions.npz", forecasts)
                logging.info("%s %s: %d contexts", label, group, len(current))
            del policy, pre, post, forecasts, batch, noise, values
            gc.collect()
            torch.cuda.empty_cache()
        score(root, out, groups, roots, list(cases))
        macro = pd.read_csv(out / "summary_macro.csv")
        comparisons = []
        for step in [30000, 50000]:
            control = macro[macro.model == f"OFF_{step:06d}"].drop(columns="model")
            for method in ["GLOBAL", "LORASP"]:
                current = macro[macro.model == f"{method}_{step:06d}"]
                paired = current.merge(
                    control,
                    on=["source", "task", "protocol", "window"],
                    suffixes=("", "_off"),
                    validate="one_to_one",
                )
                paired["step"] = step
                for metric in METRICS:
                    paired[metric + "_delta_vs_off"] = paired[metric] - paired[metric + "_off"]
                comparisons.append(paired)
        pd.concat(comparisons, ignore_index=True).to_csv(out / "paired_vs_matched_OFF.csv", index=False)
        unchanged = all(sha(path / "model.safetensors") == weights[label] for label, path in cases.items())
        assert unchanged
        write_json(
            out / "validation.json",
            {
                "baseline_forecast_max_abs_vs_prior": parity,
                "all_weights_unchanged": unchanged,
                "same_contexts_prompts_and_initial_noise": True,
                "contexts_per_model": sum(map(len, groups.values())),
                "models_completed": list(cases),
                "physical_evaluation": False,
            },
        )
        write_json(out / "status.json", {"state": "complete", "elapsed_seconds": time.monotonic() - started})
        (out / "COMPLETE").write_text("All seven frozen-model command-FK comparisons complete.\n")
    except BaseException as error:
        write_json(out / "failure.json", {"error": repr(error)})
        raise
    finally:
        for reference in references.values():
            reference.close()


if __name__ == "__main__":
    main()
