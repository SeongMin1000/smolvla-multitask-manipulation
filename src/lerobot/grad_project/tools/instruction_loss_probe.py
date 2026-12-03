"""Compare correct/swapped-instruction SmolVLA FM loss on recorded placements.

Frozen-checkpoint diagnostic only. FM velocity MSE is not action likelihood,
physical task accuracy, or proof of harmful training-gradient interference.
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from lerobot.grad_project.paths import lerobot_root


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def unique_contexts(groups: dict) -> list[dict]:
    """Deduplicate generation-noise repeats, preserving the locked scene cohort."""
    contexts = {}
    for group in groups.values():
        for original in group:
            c = dict(original)
            key = tuple(c[k] for k in ["dataset", "source", "task", "protocol", "episode", "color", "frame"])
            if c["frame"] > c["release_frame"]:
                continue
            for field in ["noise_draw", "seed", "repeat"]:
                c.pop(field, None)
            if key in contexts:
                assert contexts[key] == c, f"Inconsistent repeated context: {key}"
            contexts[key] = c
    return [dict(c, context=i) for i, c in enumerate(contexts.values())]


def comparison(correct: np.ndarray, wrong: np.ndarray) -> dict:
    correct, wrong = np.asarray(correct), np.asarray(wrong)
    if correct.shape != wrong.shape or not np.isfinite(correct).all() or not np.isfinite(wrong).all():
        raise ValueError("Losses must have matching shapes and finite values")
    if (correct < 0).any() or (wrong < 0).any():
        raise ValueError("Squared losses must be nonnegative")
    return {
        "loss_delta": wrong - correct,
        "relative_increase_pct": 100 * (wrong - correct) / np.maximum(correct, 1e-12),
        "normalized_margin": (wrong - correct) / np.maximum(wrong + correct, 1e-12),
    }


def windows(context: dict, valid: np.ndarray) -> dict[str, np.ndarray]:
    """Masks end at the recorded opening; all horizons share common50 anchors."""
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != (50,):
        raise ValueError("Expected the50-step episode-valid mask")
    offsets = np.arange(50)
    absolute = context["frame"] + offsets
    before = valid & (absolute <= context["release_frame"])
    if not before.any():
        raise ValueError("Context has no pre-opening actions")
    result = {"all_valid50_diagnostic": valid}
    for horizon in [5, 15, 30, 40, 50]:
        result[f"prefix{horizon}_clipped"] = before & (offsets < horizon)
        if before.all():
            result[f"common50_prefix{horizon}"] = offsets < horizon
    if context["protocol"] == "release_chunk":
        focus = before & (absolute >= context["release_frame"] - 14)
        assert focus.sum() == 15, context
        result["placement_focus"] = focus
    else:
        focus = before & (offsets < min(5, context["horizon"]))
        result["placement_focus"] = focus
        duration = context["release_frame"] - context["start_frame"] + 1
        phase = np.minimum(2, 3 * (absolute - context["start_frame"]) // duration)
        for i, name in enumerate(["early", "middle", "late"]):
            result[f"focus_{name}"] = focus & (phase == i)
        result["focus_opening15"] = focus & (absolute >= context["release_frame"] - 14)
    return {name: mask for name, mask in result.items() if mask.any()}


def summarize(output: Path, contexts: list[dict], labels: list[str]) -> None:
    import pandas as pd

    records, samples = [], []
    axes = {"arm5": slice(0, 5), "gripper": slice(5, 6), "all6": slice(0, 6)}
    keys = ["model", "source", "task", "protocol", "window", "draw_set", "axis", "episode", "color"]
    for label in labels:
        accumulated = {}
        with np.load(output / f"{label}_losses.npz") as data:
            for protocol in ["beta", "fixed_time"]:
                values, context_ids, times = (
                    data[f"{protocol}_{s}"] for s in ["losses", "contexts", "times"]
                )
                for local, cid in enumerate(context_ids):
                    c = contexts[int(cid)]
                    masks = windows(c, data["valid"][int(cid)])
                    # shape: draws, correct/wrong,50,6. Float64 reduction is independent of GPU scalar reduction.
                    raw = values[local].astype(np.float64)
                    for name, mask in masks.items():
                        for axis, selected_axes in axes.items():
                            reduced = raw[:, :, mask, selected_axes].mean(axis=(2, 3))
                            for draw, (correct, wrong) in enumerate(reduced):
                                draw_set = "beta4" if protocol == "beta" else f"fixed_t{times[local, draw]:g}"
                                key = (
                                    label,
                                    c["source"],
                                    c["task"],
                                    c["protocol"],
                                    name,
                                    draw_set,
                                    axis,
                                    c["episode"],
                                    c["color"],
                                )
                                count = int(mask.sum())
                                a = accumulated.setdefault(key, [0.0, 0.0, 0, 0, 0, set()])
                                a[0] += correct * count
                                a[1] += wrong * count
                                a[2] += count
                                a[3] += int(wrong <= correct)
                                a[4] += 1
                                a[5].add(int(cid))
                                if name == "placement_focus":
                                    samples.append(
                                        dict(
                                            model=label,
                                            context=int(cid),
                                            source=c["source"],
                                            task=c["task"],
                                            protocol=c["protocol"],
                                            episode=c["episode"],
                                            color=c["color"],
                                            axis=axis,
                                            draw_set=draw_set,
                                            draw=draw,
                                            time=float(times[local, draw]),
                                            correct_loss=correct,
                                            wrong_loss=wrong,
                                            **{k: float(v) for k, v in comparison(correct, wrong).items()},
                                        )
                                    )
        for key, a in accumulated.items():
            correct, wrong = a[0] / a[2], a[1] / a[2]
            records.append(
                dict(zip(keys, key, strict=True))
                | dict(
                    correct_loss=correct,
                    wrong_loss=wrong,
                    scored_frames_noise=a[2],
                    contexts=len(a[5]),
                    context_noise_draws=a[4],
                    wrong_not_worse_draw_fraction=a[3] / a[4],
                    wrong_not_worse_episode=float(wrong <= correct),
                    **{k: float(v) for k, v in comparison(correct, wrong).items()},
                )
            )
    frame = pd.DataFrame(records)
    frame.to_csv(output / "episode_scores.csv", index=False)
    pd.DataFrame(samples).to_csv(output / "placement_context_draw_scores.csv", index=False)
    metrics = [
        "correct_loss",
        "wrong_loss",
        "loss_delta",
        "relative_increase_pct",
        "normalized_margin",
        "wrong_not_worse_draw_fraction",
        "wrong_not_worse_episode",
    ]
    colors = frame.groupby(keys[:7] + ["color"], as_index=False)[metrics].mean()
    counts = frame.groupby(keys[:7] + ["color"], as_index=False).agg(
        episode_color_units=("episode", "size"), physical_episodes=("episode", "nunique")
    )
    colors = colors.merge(counts, validate="one_to_one", on=keys[:7] + ["color"])
    colors.to_csv(output / "summary_by_color.csv", index=False)
    macro = colors.groupby(keys[:7], as_index=False)[metrics].mean()
    macro.to_csv(output / "summary_macro.csv", index=False)
    primary = macro[(macro.window == "placement_focus") & (macro.axis == "arm5")]
    primary.to_csv(output / "primary_arm_comparison.csv", index=False)
    write_json(
        output / "conclusion.json",
        {
            "completed": True,
            "sign": "Positive wrong-minus-correct margin favors the recorded correct instruction.",
            "primary": primary.to_dict(orient="records"),
            "limitations": [
                "FM velocity MSE is not action likelihood or physical task success.",
                "Wrong instructions on task-specific recorded states may be out of distribution.",
                "No margin threshold establishes harmful task confusion or its historical cause.",
                "Models have different normalizers; compare paired instruction effects within each model.",
                "Fixed-time controls expose dependence on the noise level and teacher-forced action input.",
                "Repeatedly inspected scenes and parent-training exposure; no new untouched test data.",
                "Four noise draws and five colors of one Clean episode are not independent physical trials.",
            ],
        },
    )


def main() -> None:
    import torch

    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from analyze_smolvla_gradient_conflict import prepare_torch_batch, resolve_local_path
    from evaluate_smolvla_575_validation_loss import fixed_draw
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["BASE575", "BASE865", "BASE822", "OFF10K", "ON10K"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    output = args.output_dir.resolve()
    if args.score_only:
        manifest = json.loads((output / "manifest.json").read_text())
        summarize(output, manifest["contexts"], list(manifest["models"]))
        return
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger().addHandler(logging.FileHandler(output / "run.log"))
    prior = root / "var/research/task_prompt_conditioning_20261019/manifest.json"
    old = json.loads(prior.read_text())
    pair = root / "outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019"
    historical = json.loads((pair / "experiment_manifest.json").read_text())
    roots = {
        "original": Path(historical["data_root"]),
        "later": resolve_local_path("eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged"),
    }
    identifiers = {
        "original": historical["dataset"],
        "later": "eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged",
    }
    contexts = unique_contexts(old["groups"])
    if args.smoke:
        groups = collections.defaultdict(list)
        for c in contexts:
            groups[c["source"], c["task"], c["protocol"]].append(c)
        contexts = [dict(c, context=i) for i, c in enumerate(c for g in groups.values() for c in g[:2])]
    models = {name: Path(old["models"][name]) for name in args.models}
    sources = [
        Path(__file__),
        root / "project/scripts/tools/probe_smolvla_instruction_loss.py",
        root / "project/scripts/tools/evaluate_smolvla_575_validation_loss.py",
        root / "project/scripts/tools/analyze_smolvla_gradient_conflict.py",
        root / "src/lerobot/policies/smolvla/modeling_smolvla.py",
    ]
    manifest = {
        "contexts": contexts,
        "models": {k: str(v) for k, v in models.items()},
        "weight_sha256": {k: sha(v / "model.safetensors") for k, v in models.items()},
        "source_sha256": {str(p): sha(p) for p in sources},
        "parent_plan_sha256": sha(prior),
        "roots": {k: str(v) for k, v in roots.items()},
        "identifiers": identifiers,
        "prompts": old["prompts"],
        "smoke": args.smoke,
        "beta_draws": 4,
        "batch_size": args.batch_size,
        "precision": "FP32 weights;BF16 autocast",
        "seed_rule": "Existing fixed_draw(global_index +10000000 for later,draw). Same noise/time for both prompts.",
        "fixed_time_sensitivity": "Every release anchor: same4 noises, each at t=0.1,0.5,0.9; no shared-prefix training.",
        "primary": "Wrong-minus-correct arm5 FM MSE: Task1 last15 ending at recorded opening; Task2 dense pre-opening first5, release-last15 separately.",
        "windows": "5/15/30/40/50 prefix and common50 panels retained; post-opening commands excluded except explicitly labeled all_valid50_diagnostic.",
        "normalization": "Each checkpoint own locked processor; numerical raw losses across models are not on a common coordinate scale.",
        "statistics": "Average valid frames/noise within episode/color, equal episodes within color, equal colors. Descriptive diagnostic, no learned classifier accuracy.",
        "training": False,
        "physical_rollout": False,
    }
    assert manifest["weight_sha256"] == {k: old["model_sha256"][k] for k in models}
    write_json(output / "manifest.json", manifest)
    (output / "source.py").write_bytes(Path(__file__).read_bytes())
    write_json(output / "status.json", {"stage": "decoding", "contexts": len(contexts)})
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no evaluation performed")
    cache = {}
    datasets = {
        key: LeRobotDataset(
            identifiers[key],
            root=value,
            return_uint8=True,
            video_backend="torchcodec",
            delta_timestamps={"action": [i / 30 for i in range(50)]},
        )
        for key, value in roots.items()
    }
    valid = np.empty((len(contexts), 50), dtype=bool)
    data_hashes = {
        str(path): sha(path)
        for dataset_root in roots.values()
        for path in sorted(dataset_root.glob("meta/*.json"))
    }
    for c in contexts:
        key = c["dataset"], c["load_index"]
        if key not in cache:
            sample = datasets[c["dataset"]][c["load_index"]]
            expected = c["episode"] + (625 if c["source"] == "Task1_branch" else 0)
            assert int(sample["episode_index"]) == expected and int(sample["frame_index"]) == c["frame"]
            assert sample["task"] == old["prompts"][c["task"]]
            assert sample["action"].shape == (50, 6)
            cache[key] = sample
        valid[c["context"]] = ~cache[key]["action_is_pad"].numpy()
        windows(c, valid[c["context"]])
    del datasets
    gc.collect()
    # Dataset arrays/metadata are immutable inputs; retain full file provenance without image re-encoding.
    write_json(output / "input_metadata_sha256.json", data_hashes)
    audits = {}
    started = time.monotonic()
    for label, path in models.items():
        tick = time.monotonic()
        write_json(
            output / "status.json", {"stage": "evaluating", "model": label, "models_done": len(audits)}
        )
        policy = load_policy_preserving_checkpoint_dtype(path, "cuda").float().eval()
        policy.requires_grad_(False)
        assert not policy.config.adapt_to_pi_aloha and policy.config.action_feature.shape == (6,)
        processor, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=path)
        plans = {
            "beta": [(c["context"], draw, None) for c in contexts for draw in range(4)],
            "fixed_time": [
                (c["context"], draw, t)
                for c in contexts
                if c["protocol"] == "release_chunk"
                for t in [0.1, 0.5, 0.9]
                for draw in range(4)
            ],
        }
        arrays = {"valid": valid}
        native_max = repeat_max = identity_max = 0.0
        checks = 0
        for name, expanded in plans.items():
            selected = list(dict.fromkeys(i for i, _, _ in expanded))
            positions = {cid: i for i, cid in enumerate(selected)}
            draws_per_context = 4 if name == "beta" else 12
            storage = np.full((len(selected), draws_per_context, 2, 50, 6), np.nan, dtype=np.float32)
            times_array = np.full((len(selected), draws_per_context), np.nan, dtype=np.float32)
            for first in range(0, len(expanded), args.batch_size):
                chunk = expanded[first : first + args.batch_size]
                raw = [cache[contexts[cid]["dataset"], contexts[cid]["load_index"]] for cid, _, _ in chunk]
                correct = prepare_torch_batch([dict(s) for s in raw], processor, torch.device("cuda"))
                wrong = prepare_torch_batch(
                    [
                        dict(s, task=old["prompts"]["Task2" if contexts[cid]["task"] == "Task1" else "Task1"])
                        for s, (cid, _, _) in zip(raw, chunk, strict=True)
                    ],
                    processor,
                    torch.device("cuda"),
                )
                sensors = [
                    k
                    for k in correct
                    if k.startswith("observation.images.")
                    or k in ["observation.state", "action", "action_is_pad"]
                ]
                assert all(torch.equal(correct[k], wrong[k]) for k in sensors)
                assert not torch.equal(
                    correct["observation.language.tokens"], wrong["observation.language.tokens"]
                )
                explicit = [
                    fixed_draw(
                        contexts[cid]["load_index"]
                        + (10_000_000 if contexts[cid]["dataset"] == "later" else 0),
                        draw,
                    )
                    for cid, draw, _ in chunk
                ]
                noise = torch.stack([v[0] for v in explicit]).cuda()
                times = torch.stack(
                    [
                        v[1] if t is None else torch.tensor(t)
                        for v, (_, _, t) in zip(explicit, chunk, strict=True)
                    ]
                ).cuda()
                predictions = []
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for batch in [correct, wrong]:
                        images, masks = policy.prepare_images(batch)
                        result = policy.model(
                            images,
                            masks,
                            batch["observation.language.tokens"],
                            batch["observation.language.attention_mask"],
                            policy.prepare_state(batch),
                            policy.prepare_action(batch),
                            noise=noise,
                            time=times,
                        )
                        predictions.append(result[:, :, :6].float())
                    if first == 0:
                        native, _ = policy(correct, noise=noise, time=times, reduction="none")
                        valid_gpu = ~correct["action_is_pad"]
                        manual = (predictions[0] * valid_gpu.unsqueeze(-1)).sum((1, 2)) / (
                            valid_gpu.sum(1) * 6
                        )
                        native_max = max(native_max, float((native - manual).abs().max()))
                        repeated = policy.model(
                            *policy.prepare_images(wrong),
                            wrong["observation.language.tokens"],
                            wrong["observation.language.attention_mask"],
                            policy.prepare_state(wrong),
                            policy.prepare_action(wrong),
                            noise=noise,
                            time=times,
                        )[:, :, :6].float()
                        repeat_max = max(repeat_max, float((repeated - predictions[1]).abs().max()))
                        identity = policy.model(
                            *policy.prepare_images(wrong),
                            correct["observation.language.tokens"],
                            correct["observation.language.attention_mask"],
                            policy.prepare_state(wrong),
                            policy.prepare_action(wrong),
                            noise=noise,
                            time=times,
                        )[:, :, :6].float()
                        identity_max = max(identity_max, float((identity - predictions[0]).abs().max()))
                        assert native_max < 1e-6 and repeat_max == 0 and identity_max == 0
                values = torch.stack(predictions, dim=1).cpu().numpy()
                assert np.isfinite(values).all() and (values >= 0).all()
                for j, (cid, draw, t) in enumerate(chunk):
                    offset = draw if t is None else [0.1, 0.5, 0.9].index(t) * 4 + draw
                    storage[positions[cid], offset] = values[j]
                    times_array[positions[cid], offset] = float(times[j])
                checks += 1
                if (first // args.batch_size) % 20 == 0:
                    write_json(
                        output / "status.json",
                        {
                            "stage": "evaluating",
                            "model": label,
                            "draw_set": name,
                            "samples_done": min(first + args.batch_size, len(expanded)),
                            "samples_total": len(expanded),
                            "models_done": len(audits),
                            "elapsed_seconds": time.monotonic() - started,
                        },
                    )
                    logging.info("%s %s %d/%d", label, name, first + len(chunk), len(expanded))
            assert np.isfinite(storage).all() and np.isfinite(times_array).all()
            arrays.update(
                {
                    f"{name}_losses": storage,
                    f"{name}_contexts": np.array(selected),
                    f"{name}_times": times_array,
                }
            )
        np.savez_compressed(output / f"{label}_losses.npz", **arrays)
        assert sha(path / "model.safetensors") == manifest["weight_sha256"][label]
        audits[label] = {
            "unchanged_weights": True,
            "native_scalar_max": native_max,
            "repeat_max": repeat_max,
            "identical_prompt_control_max": identity_max,
            "paired_sensor_action_noise_checks": checks,
            "seconds": time.monotonic() - tick,
        }
        write_json(output / "validation.json", audits)
        logging.info("Finished %s in %.1fs", label, time.monotonic() - tick)
        del (
            policy,
            processor,
            post,
            correct,
            wrong,
            predictions,
            result,
            values,
            images,
            masks,
            arrays,
            storage,
        )
        gc.collect()
        torch.cuda.empty_cache()
    assert all(sha(Path(p)) == digest for p, digest in manifest["source_sha256"].items())
    assert all(sha(Path(p)) == digest for p, digest in data_hashes.items())
    summarize(output, contexts, list(models))
    write_json(
        output / "status.json",
        {
            "stage": "complete",
            "models_done": len(models),
            "contexts": len(contexts),
            "seconds": time.monotonic() - started,
        },
    )
    (output / "COMPLETE").write_text(
        "Correct/swapped instruction FM diagnostic complete; no training/physical rollout.\n"
    )


if __name__ == "__main__":
    main()
