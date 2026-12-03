"""Matched dense-FT OFF/ON with post-grasp same-color future-keyframe contrast.

Local offline experiment only. Native policy weights/processors export normally;
auxiliary projection and optimizer state are separate training-only artifacts.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.goal_contrast import (
    EMBEDDING,
    ContextQuery,
    PairedBatches,
    PrefixCapture,
    freeze_embeddings,
    goal_loss,
    mask_goal_background,
    spatial_goal,
)
from lerobot.grad_project.training.lora_sp_long_train import (
    data_fingerprint,
    fixed_probes,
    learning_rate,
    prepare,
    slice_batch,
)
from lerobot.grad_project.training.lora_sp_preflight import fingerprint, sha, write


class GoalFrames(Dataset):
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, request):
        step, position, index, episode = request
        seed = self.seed + step * 16 + position
        torch.manual_seed(seed)
        np.random.seed(seed % 2**32)
        random.seed(seed)
        sample = self.dataset[index]
        if int(sample["index"]) != index or (episode >= 0 and int(sample["episode_index"]) != episode):
            raise RuntimeError("Sample/frame alignment changed")
        sample["aux_episode"] = torch.tensor(episode)
        return sample


def load_policy(plan, device="cuda"):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

    policy = load_policy_preserving_checkpoint_dtype(Path(plan["parent"]), device).float()
    config = PreTrainedConfig.from_pretrained(plan["processor"])
    for key in ("input_features", "output_features", "normalization_mapping"):
        setattr(policy.config, key, copy.deepcopy(getattr(config, key)))
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=plan["processor"])
    trainable = freeze_embeddings(policy)
    if trainable != 355428576:
        raise ValueError(f"Unexpected trainability: {trainable}")
    return policy, pre, post


def datasets(plan):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig

    config = ImageTransformsConfig(enable=True, max_num_transforms=3, random_order=False)
    if any("affine" in key.lower() for key in config.tfs):
        raise ValueError("No geometric augmentation permitted")
    common = {
        "repo_id": plan["dataset"],
        "root": Path(plan["data_root"]),
        "return_uint8": True,
        "video_backend": "torchcodec",
        "delta_timestamps": {"action": [i / 30 for i in range(50)]},
    }
    augmented = LeRobotDataset(**common, image_transforms=ImageTransforms(config))
    plain = LeRobotDataset(**common)
    if len(plain) != 982236 or plain.num_episodes != 865:
        raise ValueError("Dataset identity changed")
    return augmented, plain


def train_indices(plan):
    episodes = pd.read_parquet(
        Path(plan["data_root"]) / "meta/episodes/chunk-000/file-000.parquet"
    ).set_index("episode_index")
    excluded = set(plan["excluded_episodes"])
    train = sorted(set(episodes.index) - excluded)
    if len(train) != 809 or len(excluded) != 56:
        raise ValueError("Locked split changed")
    eligible = np.concatenate(
        [
            np.arange(int(episodes.loc[e].dataset_from_index), int(episodes.loc[e].dataset_to_index))
            for e in train
        ]
    )
    return episodes, eligible


def annotations(plan):
    rows = json.loads(Path(plan["annotations"]).read_text())["records"]
    excluded = set(plan["excluded_episodes"])
    if len({r["episode"] for r in rows}) != len(rows):
        raise ValueError("Duplicate auxiliary episode")
    for row in rows:
        if row["episode"] in excluded or not 625 <= row["episode"] <= 864:
            raise ValueError("Auxiliary/evaluation split leak")
        for band in ("transport", "pre_release"):
            if not 0 <= row[band][0] <= row[band][1] < row["goal"] < row["length"]:
                raise ValueError("Future goal must follow every current observation")
    return rows


def noise_time(seed, step, batch=16):
    generator = torch.Generator().manual_seed(seed + 2_000_000 + step)
    noise = torch.randn(batch, 50, 32, generator=generator).cuda()
    times = (torch.rand(batch, generator=generator).pow(1 / 1.5) * 0.999 + 0.001).cuda()
    return noise, times


def swapped_batch(raw, pre, prompts):
    raw = dict(raw)
    tasks = raw["task_index"].flatten()
    raw["task"] = [prompts[1 - int(t)] for t in tasks]
    raw["task_index"] = 1 - raw["task_index"]
    return prepare(raw, pre)


def query_forward(policy, head, batch, noise, times):
    head.active = True
    head.indices, head.hidden = None, None
    # Native FM forward supplies the exact context path used by the action expert.
    # The prefix attention mask excludes every action token. Loss is discarded.
    policy(batch, noise=noise, time=times, reduction="none")
    result = head.query()
    head.clear()
    return result


def build_cache(plan, out):
    out.mkdir(parents=True, exist_ok=False)
    policy, pre, _ = load_policy(plan)
    policy.eval().requires_grad_(False)
    _, plain = datasets(plan)
    rows = annotations(plan)
    targets, original, goal_images = {}, {}, {}
    projection = None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row in rows:
            sample = plain[row["offset"] + row["goal"]]
            if int(sample["episode_index"]) != row["episode"] or int(sample["frame_index"]) != row["goal"]:
                raise RuntimeError("Goal video alignment changed")
            raw_top_hash = data_fingerprint([sample["observation.images.top"]])
            sample["observation.images.top"] = mask_goal_background(sample["observation.images.top"])
            batch = prepare([sample], pre)
            images, _ = policy.prepare_images(batch)
            tokens = policy.model.vlm_with_expert.embed_image(images[0])
            if projection is None:
                generator = torch.Generator().manual_seed(71_026)
                matrix = torch.randn(16 * tokens.shape[-1], 256, generator=generator)
                projection = torch.linalg.qr(matrix, mode="reduced").Q.cuda()
            target = spatial_goal(tokens, projection).float().cpu()
            targets[row["episode"]] = target[0]
            original[row["episode"]] = {
                "raw_top": raw_top_hash,
                "target_region_only": data_fingerprint([sample["observation.images.top"]]),
            }
            goal_images[row["episode"]] = sample["observation.images.top"].cpu()
    # Diagnostics use only training goals. No held-out episodes enter this cache.
    features = torch.stack([targets[r["episode"]] for r in rows])
    similarities = features @ features.T
    stats = []
    for color in sorted({r["color"] for r in rows}):
        a = [i for i, r in enumerate(rows) if r["color"] == color and r["task"] == 0]
        b = [i for i, r in enumerate(rows) if r["color"] == color and r["task"] == 1]
        cross = similarities[a][:, b]
        within = torch.cat(
            [
                similarities[a][:, a][~torch.eye(len(a), dtype=torch.bool)],
                similarities[b][:, b][~torch.eye(len(b), dtype=torch.bool)],
            ]
        )
        stats.append(
            {
                "color": color,
                "between_task_cosine": float(cross.mean()),
                "within_task_cosine": float(within.mean()),
                "minimum_cross_distance": float((1 - cross).min()),
            }
        )
        if not bool(torch.isfinite(cross).all()) or float((1 - cross).min()) < 1e-5:
            raise RuntimeError("Goal teacher cannot distinguish opposite-task goals")
    torch.save(
        {"targets": targets, "projection": projection.cpu(), "images": goal_images}, out / "goal_cache.pt"
    )
    write(
        out / "manifest.json",
        {
            "plan_sha256": sha(Path(plan["plan_path"])),
            "parent_sha256": sha(Path(plan["parent"]) / "model.safetensors"),
            "annotations_sha256": sha(Path(plan["annotations"])),
            "goal_image_fingerprints": original,
            "teacher": "frozen575 Top, fixed target ROI[160,160,460,390] with gray exterior, connector spatial4x4 -> fixed orthogonal256projection",
            "target_keyframe": "pre-release arrival; NOT completed placement or stable stack",
            "targets": len(rows),
            "train_only": True,
            "features": stats,
            "limitations": "Target ROI retains gripper/previous blocks; language-swap loss and actual action evaluation remain necessary",
        },
    )
    pd.DataFrame(stats).to_csv(out / "feature_separation.csv", index=False)
    (out / "COMPLETE").write_text("Frozen train-only goal cache generated.\n")


def auxiliary_backward(policy, head, pre, raw, cache, prompts, noise, times, coefficient):
    total, margins = 0.0, []
    for first in range(8, 16, 2):
        samples = slice_batch(raw, first, first + 2, 16)
        correct = prepare(samples, pre)
        wrong = swapped_batch(samples, pre, prompts)
        joined = {}
        for key, value in correct.items():
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 2:
                joined[key] = torch.cat([value, wrong[key]], dim=0)
            elif isinstance(value, list) and len(value) == 2:
                joined[key] = value + wrong[key]
            else:
                joined[key] = value
        own = torch.stack([cache[int(e)] for e in samples["aux_episode"]]).cuda()
        # Both directions share only a same-color, opposite-task distractor.
        other = own.flip(0)
        grad_context = torch.enable_grad() if coefficient else torch.no_grad()
        with grad_context, torch.autocast("cuda", dtype=torch.bfloat16):
            query = query_forward(
                policy,
                head,
                joined,
                torch.cat([noise[first : first + 2]] * 2),
                torch.cat([times[first : first + 2]] * 2),
            )
            loss, stats = goal_loss(query[:2], query[2:], own, other)
            value = loss.mean() / 4
        if coefficient:
            (coefficient * value).backward()
        total += float(value.detach())
        margins.append({key: float(t.mean()) for key, t in stats.items()})
    return total, {key: float(np.mean([r[key] for r in margins])) for key in margins[0]}


def evaluate_fm(policy, pre, plain, probes, out, step):
    rows = []
    policy.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for first in range(0, len(probes), 4):
            subset = probes[first : first + 4]
            batch = prepare([plain[r["index"]] for r in subset], pre)
            for draw in range(2):
                noises, times = [], []
                for row in subset:
                    generator = torch.Generator().manual_seed(90_000_000 + 2 * row["index"] + draw)
                    noises.append(torch.randn(50, 32, generator=generator))
                    times.append(torch.rand((), generator=generator).pow(1 / 1.5) * 0.999 + 0.001)
                losses, _ = policy(
                    batch, noise=torch.stack(noises).cuda(), time=torch.stack(times).cuda(), reduction="none"
                )
                for j, row in enumerate(subset):
                    rows.append(
                        dict(**row, task=int(batch["task_index"][j]), draw=draw, loss=float(losses[j]))
                    )
    directory = out / "diagnostics"
    directory.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / f"step_{step:06d}_probes.csv", index=False)
    means = frame.groupby(["task", "episode"]).loss.mean().groupby("task").mean()
    write(
        directory / f"step_{step:06d}.json",
        {"step": step, "task1_fm": float(means[0]), "task2_fm": float(means[1]), "unseen": False},
    )
    policy.train()


def save(out, step, policy, head, optimizer, pre, post, generator, manifest_hash):
    folder = out / "checkpoints" / f"{step:06d}"
    pending = folder.with_name(folder.name + ".writing")
    directory = pending / "pretrained_model"
    directory.mkdir(parents=True, exist_ok=False)
    policy.save_pretrained(directory)
    pre.save_pretrained(directory)
    post.save_pretrained(directory)
    shutil.copy2(out / "experiment_manifest.json", directory / "goal_contrast_training.json")
    torch.save(
        {
            "step": step,
            "head": head.state_dict(),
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


def verify_plan(plan):
    for path, expected in plan["input_hashes"].items():
        if sha(Path(path)) != expected:
            raise RuntimeError(f"Pinned input/source changed: {path}")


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
    # The head initializer is identical in both arms and independent of data RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(plan["seed"] + 9_000_000)
        head = ContextQuery(policy).cuda()
    wrapper = PrefixCapture(policy, head)
    parameters = [p for p in policy.parameters() if p.requires_grad] + list(head.parameters())
    augmented, plain = datasets(plan)
    episodes, eligible = train_indices(plan)
    records = annotations(plan)
    targets = torch.load(Path(plan["cache"]) / "goal_cache.pt", map_location="cpu", weights_only=True)[
        "targets"
    ]
    probes = fixed_probes(episodes, plan["excluded_episodes"])
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    manifest = {
        "plan": plan,
        "mode": args.mode,
        "steps": args.steps,
        "smoke": args.smoke,
        "trainable_core": sum(p.numel() for p in policy.parameters() if p.requires_grad),
        "head_parameters": sum(p.numel() for p in head.parameters()),
        "frozen_embedding": EMBEDDING,
        "precision": "FP32weights/moments,BF16compute",
        "microbatch": 4,
        "sampling": "8uniform+4samecolor/task/eventpairs; all16nativeFM",
        "actual_lambda_peak": plan["lambda"] if args.mode == "ON" else 0,
        "goal_target": "observed pre-release arrival keyframe, not stable placement",
        "source_sha256": plan["source_sha256"],
        "pcgrad": False,
        "rwfm": False,
        "lora": False,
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
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        generator.set_state(state["loader_rng"])
    else:
        write(
            out / "initial_probe.json",
            {"core": fingerprint(policy.named_parameters()), "head": fingerprint(head.named_parameters())},
        )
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
        "goal_loss",
        "lambda",
        "lr",
        "grad_norm",
        "step_seconds",
        "peak_vram_gib",
        "batch_fingerprint",
        "input_fingerprint",
        "fm_fingerprint",
        "positive",
        "goal_margin",
        "language_margin",
    ]
    began = time.monotonic()
    with (out / "training_metrics.csv").open("a" if args.resume else "w", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not args.resume:
            writer.writeheader()
        for step, raw in enumerate(loader, start + 1):
            tick = time.monotonic()
            policy.train()
            head.train()
            optimizer.zero_grad(set_to_none=True)
            head.clear()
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
            valid = (~batch["action_is_pad"]).sum(1).float()
            total = 0.0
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
                total += float(loss.detach())
                del loss, losses, current
            coefficient = (plan["lambda"] * min(1.0, step / plan["aux_warmup"])) if args.mode == "ON" else 0.0
            auxiliary, stats = auxiliary_backward(
                policy, head, pre, raw, targets, plan["prompts"], noise, times, coefficient
            )
            grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=True))
            lr = learning_rate(step, 150000, 1500, 1e-5, 1e-6)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            if not np.isfinite(total + auxiliary):
                raise RuntimeError("Nonfinite loss")
            row = dict(
                step=step,
                fm_loss=total,
                goal_loss=auxiliary,
                **{"lambda": coefficient},
                lr=lr,
                grad_norm=grad_norm,
                step_seconds=time.monotonic() - tick,
                peak_vram_gib=torch.cuda.max_memory_allocated() / 1024**3,
                batch_fingerprint=batch_hash,
                input_fingerprint=input_hash,
                fm_fingerprint=data_fingerprint([noise, times]),
                **stats,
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
                        **{k: row[k] for k in ["fm_loss", "goal_loss", "peak_vram_gib"]},
                    ),
                )
                logging.info(
                    "%s %d/%d FM%.6f goal%.6f %.2fs/update",
                    args.mode,
                    step,
                    args.steps,
                    total,
                    auxiliary,
                    elapsed / (step - start),
                )
            if step in ({args.steps} if args.smoke else {1000, 5000, 10000, 20000, 30000, 40000}):
                optimizer.zero_grad(set_to_none=True)
                head.clear()
                save(out, step, policy, head, optimizer, pre, post, generator, manifest_hash)
                if not args.smoke:
                    evaluate_fm(policy, pre, plain, probes, out, step)
            del batch, raw, noise, times
    if fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad) != frozen:
        raise RuntimeError("Frozen embeddings/native frozen parameters changed")
    verify_plan(plan)
    wrapper.close()
    head.close()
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
        "Bounded offline goal-contrast training complete; no physical success claim.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["OFF", "ON"], default="ON")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps > 40000 or args.steps < 1 or (args.smoke and args.steps > 20):
        parser.error("Maximum40k main updates or20 smoke updates")
    plan = json.loads(args.plan.read_text())
    if args.cache_only:
        verify_plan(plan)
        build_cache(plan, args.output_dir)
    else:
        train(args, plan)


if __name__ == "__main__":
    main()
