"""Reproducible recorded-observation pilot of action-space TF-CAG on575.

Run with ``python project/scripts/tools/evaluate_smolvla_tfcag.py --help``.
No model training, policy-server connection, motor command or Hub upload occurs.
The null branch is an empty instruction processed by the checkpoint tokenizer;
it is only an approximation to a language-unconditioned policy. Both branches
use the same checkpoint, images, state and initial action noise. Eq.4 is applied
to normalized completed action chunks before the original postprocessor.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.grad_project.inference.tfcag import mix_action_chunks
from lerobot.grad_project.paths import lerobot_root

SCALES = (0.0, 1.0, 1.25, 1.5, 2.0)
PAPER = "https://arxiv.org/abs/2602.17659"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def save_arrays(path: Path, arrays: dict) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def scale_label(scale: float) -> str:
    return f"scale_{scale:g}".replace(".", "p")


def source_parts(roots: dict, groups: dict) -> dict:
    requested = collections.defaultdict(set)
    for items in groups.values():
        for context in items:
            episode = context["episode"] + (625 if context["source"] == "Task1_branch" else 0)
            requested[context["dataset"]].add(episode)
    actions = {}
    for dataset, root in roots.items():
        if not requested[dataset]:
            continue
        tables = []
        for path in sorted(root.glob("data/**/*.parquet")):
            table = pd.read_parquet(path, columns=["episode_index", "frame_index", "action"])
            table = table[table.episode_index.isin(requested[dataset])]
            if len(table):
                tables.append(table)
        table = pd.concat(tables, ignore_index=True)
        for episode, part in table.groupby("episode_index"):
            part = part.sort_values("frame_index")
            assert np.array_equal(part.frame_index.to_numpy(), np.arange(len(part)))
            actions[dataset, int(episode)] = np.stack(part.action).astype(np.float64)
    return actions


def score_forecasts(root: Path, output: Path, groups: dict, roots: dict, scales: list[float]) -> None:
    # Reuse the audited project FK and fixed slot/center definitions.
    from analyze_smolvla_descent_slot_direction import URDFFK

    geometry = root / "outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation"
    geo = json.loads((geometry / "validation.json").read_text())
    fk = URDFFK(geo["urdf"])
    fk.validate()
    normal = np.asarray(geo["table_plane_normal"])
    plane = np.eye(3) - np.outer(normal, normal)
    table = pd.read_csv(geometry / "task1_slot_references.csv")
    slots = {
        (r.source, r.color): np.array([r.x_m, r.y_m, r.z_m])
        for r in table.itertuples()
        if r.tcp_local_z_offset_m == 0
    }
    centers_path = root / "var/research/chunk_horizon_async_replay_20261021/task2_center_references.json"
    center_records = json.loads(centers_path.read_text())
    actions = source_parts(roots, groups)
    task1_episodes = collections.defaultdict(set)
    for items in groups.values():
        for c in items:
            if c["source"] == "Task1_branch":
                task1_episodes[c["color"]].add(c["episode"])
    development = {color: set(sorted(episodes)[:2]) for color, episodes in task1_episodes.items()}
    accumulators = {}
    for scale in scales:
        forecasts = np.load(output / f"{scale_label(scale)}_actions.npz")
        for group, contexts in groups.items():
            predictions = forecasts[group]
            assert predictions.shape == (len(contexts), 50, 6)
            points = fk.points(predictions.astype(np.float64))
            for i, c in enumerate(contexts):
                episode = c["episode"] + (625 if c["source"] == "Task1_branch" else 0)
                truth = actions[c["dataset"], episode]
                frame = c["frame"]
                valid = min(50, len(truth) - frame)
                before_release = min(valid, c["release_frame"] - frame + 1)
                if before_release <= 0:
                    continue
                target = fk.points(truth[c["release_frame"]])
                if c["task"] == "Task1":
                    family = "clean" if c["source"] == "clean" else "original865"
                    center = center_records[str((family, c["color"]))]["position_m"]
                    axis = plane @ (np.asarray(center) - target)
                else:
                    family = "clean" if c["source"] == "clean" else "branch"
                    axis = plane @ (slots[family, c["color"]] - target)
                distance = np.linalg.norm(axis)
                axis = axis / distance if distance > 0.005 else np.full(3, np.nan)
                error = (points[i, :valid] - fk.points(truth[frame : frame + valid])) @ plane * 1000
                gripper = np.abs(predictions[i, :valid, 5] - truth[frame : frame + valid, 5])
                windows = {f"prefix{h}_clipped": (0, min(h, before_release)) for h in [5, 15, 30, 40, 50]}
                if valid == 50:
                    windows["episode_valid50"] = (0, 50)
                if before_release == 50:
                    windows.update({f"common{h}_before_release": (0, h) for h in [5, 15, 30, 40, 50]})
                if c["protocol"] == "release_chunk":
                    offset = c["release_frame"] - frame
                    windows["release_last15"] = (max(0, offset - 14), offset + 1)
                partition = "reference" if c["task"] == "Task1" else "retention"
                if c["source"] == "Task1_branch":
                    partition = (
                        "development" if c["episode"] in development[c["color"]] else "confirmation_reused"
                    )
                for window, (start, stop) in windows.items():
                    e = error[start:stop]
                    assert len(e)
                    magnitude = np.linalg.norm(e, axis=1)
                    signed = e @ axis
                    key = (
                        scale,
                        c["source"],
                        c["task"],
                        c["protocol"],
                        window,
                        partition,
                        episode,
                        c["color"],
                        c.get("noise_draw", c.get("repeat", 0)),
                    )
                    a = accumulators.setdefault(
                        key,
                        {
                            "frames": 0,
                            "squared": 0.0,
                            "positive": 0.0,
                            "signed": 0.0,
                            "gripper": 0.0,
                            "peak": 0.0,
                            "peak_toward": 0.0,
                            "direction_valid": bool(np.isfinite(axis).all()),
                        },
                    )
                    a["frames"] += len(e)
                    a["squared"] += float(np.square(e).sum())
                    a["gripper"] += float(gripper[start:stop].sum())
                    a["peak"] = max(a["peak"], float(magnitude.max()))
                    if a["direction_valid"]:
                        a["positive"] += float(np.maximum(signed, 0).sum())
                        a["signed"] += float(signed.sum())
                        a["peak_toward"] = max(a["peak_toward"], float(max(0, signed.max())))
        forecasts.close()
    keys = ["scale", "source", "task", "protocol", "window", "partition", "episode", "color", "noise_draw"]
    records = []
    for key, a in accumulators.items():
        n = a["frames"]
        records.append(
            dict(zip(keys, key, strict=True))
            | {
                "scored_frames": n,
                "planar_rmse_mm": np.sqrt(a["squared"] / n),
                "positive_toward_mm": a["positive"] / n if a["direction_valid"] else np.nan,
                "signed_toward_mm": a["signed"] / n if a["direction_valid"] else np.nan,
                "peak_planar_mm": a["peak"],
                "peak_toward_mm": a["peak_toward"] if a["direction_valid"] else np.nan,
                "gripper_command_mae": a["gripper"] / n,
            }
        )
    frame = pd.DataFrame(records)
    frame.to_csv(output / "episode_noise_scores.csv", index=False)
    metrics = ["planar_rmse_mm", "positive_toward_mm", "signed_toward_mm", "gripper_command_mae"]
    episode = frame.groupby(keys[:-1], as_index=False)[metrics].mean()
    peaks = frame.groupby(keys[:-1], as_index=False)[["peak_planar_mm", "peak_toward_mm"]].max()
    episode = episode.merge(peaks, on=keys[:-1], validate="one_to_one")
    episode.to_csv(output / "episode_scores.csv", index=False)
    combined = pd.concat([episode, episode.assign(partition="all")], ignore_index=True)
    color_keys = keys[:6] + ["color"]
    colors = combined.groupby(color_keys, as_index=False)[metrics].mean()
    tails = []
    for key, part in combined.groupby(color_keys):
        row = dict(zip(color_keys, key, strict=True)) | {"episodes": len(part)}
        for field, label in [("peak_planar_mm", "planar"), ("peak_toward_mm", "toward")]:
            values = part[field].dropna()
            row[f"{label}_max_mm"] = values.max()
            row[f"{label}_valid_episodes"] = len(values)
            for threshold in [10, 20]:
                row[f"{label}_ge{threshold}_count"] = int((values >= threshold).sum())
                row[f"{label}_ge{threshold}_fraction"] = float((values >= threshold).mean())
        tails.append(row)
    colors = colors.merge(pd.DataFrame(tails), on=color_keys, validate="one_to_one")
    colors.to_csv(output / "summary_by_color.csv", index=False)
    macro_metrics = metrics + [f"{m}_ge{t}_fraction" for m in ["planar", "toward"] for t in [10, 20]]
    macro = colors.groupby(keys[:6], as_index=False)[macro_metrics].mean()
    macro.to_csv(output / "summary_macro.csv", index=False)
    comparison_keys = keys[1:6]
    baseline = macro[macro.scale == 1].drop(columns="scale")
    paired = macro.merge(baseline, on=comparison_keys, suffixes=("", "_baseline"), validate="many_to_one")
    for metric in macro_metrics:
        paired[metric + "_delta"] = paired[metric] - paired[metric + "_baseline"]
    paired.to_csv(output / "paired_vs_original.csv", index=False)
    primary = paired[
        (paired.partition == "all")
        & (
            ((paired.task == "Task1") & (paired.window == "release_last15"))
            | (
                (paired.task == "Task2")
                & (paired.protocol == "full_descent_refresh")
                & (paired.window == "common50_before_release")
            )
        )
    ]
    primary.to_csv(output / "primary_comparison.csv", index=False)
    write_json(
        output / "geometry.json",
        {
            "urdf": str(geo["urdf"]),
            "urdf_sha256": sha(Path(geo["urdf"])),
            "centers": str(centers_path),
            "centers_sha256": sha(centers_path),
            "axis": "Task1: demo release toward same-color Task2 center; Task2: demo release toward Task1 slot",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scales", type=float, nargs="+", default=list(SCALES))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--smoke", action="store_true", help="Only the original first batch of each saved group"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size != 8:
        parser.error("This parity-controlled pilot requires the prior evaluation batch size8")
    if sorted(set(args.scales)) != args.scales or not {0.0, 1.0, 1.5}.issubset(args.scales):
        parser.error("Provide sorted unique scales including0 (null),1 (original),1.5 (prespecified primary)")
    if any(not math.isfinite(scale) or scale < 0 for scale in args.scales):
        parser.error("Scales must be finite and nonnegative")
    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    from analyze_smolvla_gradient_conflict import prepare_torch_batch, resolve_local_path
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=args.resume or args.score_only)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        force=True,
        handlers=[logging.StreamHandler(), logging.FileHandler(output / "run.log")],
    )
    prior = root / "var/research/task_prompt_conditioning_20261019"
    old = json.loads((prior / "manifest.json").read_text())
    parent = root / "outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019"
    historical = json.loads((parent / "experiment_manifest.json").read_text())
    roots = {
        "original": Path(historical["data_root"]),
        "later": resolve_local_path("eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged"),
    }
    groups = old["groups"]
    if args.smoke:
        groups = {key: value[: args.batch_size] for key, value in groups.items()}
    if args.score_only:
        saved = json.loads((output / "manifest.json").read_text())
        score_forecasts(root, output, saved["groups"], roots, saved["scales"])
        return
    checkpoint = Path(old["models"]["BASE575"])
    weight_sha = sha(checkpoint / "model.safetensors")
    assert weight_sha == old["model_sha256"]["BASE575"]
    sources = [
        Path(__file__),
        root / "src/lerobot/grad_project/inference/tfcag.py",
        root / "project/scripts/tools/evaluate_smolvla_tfcag.py",
    ]
    provenance = {str(p): sha(p) for p in sources}
    manifest = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": weight_sha,
        "source_sha256": provenance,
        "groups": groups,
        "scales": args.scales,
        "primary_scale": 1.5,
        "smoke": args.smoke,
        "batch_size": args.batch_size,
        "null_instruction": "",
        "precision": "FP32 weights;BF16 autocast",
        "paper": PAPER,
        "implementation": "Action-chunk-space Eq.4 adaptation; not velocity-field CFG",
        "formula": "a_guided = a_null + omega * (a_conditional - a_null); omega1=original",
        "observations": "All1515 previously locked contexts;70 Task1,1445 Task2 (unless smoke)",
        "limits": [
            "Not physical rollout, block positions or task success.",
            "Empty instruction was not trained as a calibrated unconditional policy.",
            "Previously examined diagnostic scenes; confirmation_reused is not untouched validation.",
            "Different original/later targets remain separate; no PCGrad or causality conclusion.",
            "Action extrapolation can amplify gripper or joint commands; no clipping or actuator model.",
        ],
    }
    if args.resume:
        previous = json.loads((output / "manifest.json").read_text())
        assert previous == manifest, "Resume requires unchanged source, scales, plan and model"
    else:
        write_json(output / "manifest.json", manifest)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; this experiment has not started inference")
    policy = load_policy_preserving_checkpoint_dtype(checkpoint, args.device).float().eval()
    policy.requires_grad_(False)
    processor, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=checkpoint)
    identifiers = {
        "original": historical["dataset"],
        "later": "eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged",
    }
    datasets = {
        key: LeRobotDataset(identifiers[key], root=value, return_uint8=True) for key, value in roots.items()
    }
    device = torch.device(args.device)
    arrays = {scale: {} for scale in args.scales}
    if args.resume:
        for scale in args.scales:
            path = output / f"{scale_label(scale)}_actions.npz"
            if path.exists():
                with np.load(path) as loaded:
                    arrays[scale] = {key: loaded[key] for key in loaded.files}
    saved_prior = {
        task: np.load(prior / f"fp32_bf16_BASE575_{task}_actions.npz") for task in ["Task1", "Task2"]
    }
    max_parity = 0.0
    audits = []
    started = time.monotonic()
    try:
        for group, contexts in groups.items():
            if all(group in arrays[scale] for scale in args.scales):
                continue
            storage = {scale: [] for scale in args.scales}
            for first in range(0, len(contexts), args.batch_size):
                current = contexts[first : first + args.batch_size]
                raw = []
                for c in current:
                    sample = datasets[c["dataset"]][c["load_index"]]
                    expected_episode = c["episode"] + (625 if c["source"] == "Task1_branch" else 0)
                    assert int(sample["episode_index"]) == expected_episode
                    assert int(sample["frame_index"]) == c["frame"]
                    sample.pop("action", None)
                    sample["task"] = old["prompts"][c["task"]]
                    raw.append(sample)
                cond = prepare_torch_batch(raw, processor, device)
                null = prepare_torch_batch([dict(s, task="") for s in raw], processor, device)
                sensor_keys = [
                    k for k in cond if k.startswith("observation.images.") or k == "observation.state"
                ]
                assert sensor_keys and all(torch.equal(cond[k], null[k]) for k in sensor_keys)
                tokens = "observation.language.tokens"
                assert not torch.equal(cond[tokens], null[tokens])
                noise = torch.stack(
                    [torch.randn(50, 32, generator=torch.Generator().manual_seed(c["seed"])) for c in current]
                ).to(device)
                predictions = []
                for batch in [cond, null]:
                    policy.reset()
                    with (
                        torch.inference_mode(),
                        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
                    ):
                        predictions.append(policy.predict_action_chunk(batch, noise=noise.clone()).float())
                for scale in args.scales:
                    with torch.inference_mode():
                        guided = mix_action_chunks(predictions[0], predictions[1], scale)
                        values = post(guided).float().cpu().numpy()
                    assert np.isfinite(values).all()
                    storage[scale].append(values)
                baseline = storage[1.0][-1]
                reference = np.stack(
                    [saved_prior[c["task"]][group][first + i] for i, c in enumerate(current)]
                )
                parity = float(np.abs(baseline - reference).max())
                max_parity = max(max_parity, parity)
                assert parity <= 1e-4, f"Original575 forecast parity failed: {group}/{first}: {parity}"
                audits.append(
                    {
                        "group": group,
                        "first": first,
                        "size": len(current),
                        "original_parity_max": parity,
                        "null_language_valid_tokens": null["observation.language.attention_mask"]
                        .sum(1)
                        .cpu()
                        .tolist(),
                    }
                )
                write_json(
                    output / "status.json",
                    {
                        "stage": "inference",
                        "group": group,
                        "group_done": min(first + args.batch_size, len(contexts)),
                        "group_total": len(contexts),
                        "elapsed_seconds": time.monotonic() - started,
                    },
                )
            for scale in args.scales:
                arrays[scale][group] = np.concatenate(storage[scale])
                save_arrays(output / f"{scale_label(scale)}_actions.npz", arrays[scale])
            logging.info("Completed %s: %d contexts, all%d scales", group, len(contexts), len(args.scales))
        write_json(
            output / "inference_audits.json",
            {
                "original_parity_max": max_parity,
                "batches": audits,
                "same_sensor_inputs": True,
                "same_noise": True,
            },
        )
        score_forecasts(root, output, groups, roots, args.scales)
        assert sha(checkpoint / "model.safetensors") == weight_sha
        assert all(sha(Path(path)) == digest for path, digest in provenance.items())
        write_json(
            output / "status.json",
            {
                "stage": "complete",
                "elapsed_seconds": time.monotonic() - started,
                "contexts": sum(map(len, groups.values())),
                "original_parity_max": max_parity,
            },
        )
        (output / "COMPLETE").write_text(
            "Frozen575 action-space TF-CAG pilot complete; no physical rollout.\n"
        )
    except Exception as error:
        write_json(output / "status.json", {"stage": "failed", "error": repr(error)})
        raise
    finally:
        for values in saved_prior.values():
            values.close()


if __name__ == "__main__":
    main()
