"""Bounded LoRA-SP continuation pilot with fixed diagnostic probes and resumable state.

The575 parent may have seen Clean probes;865 normalizer statistics include these data. Reserved episodes are excluded
from this continuation, not claimed to be unseen by the parent or normalizer.
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.lora_sp import (
    LoRASPConfig,
    auxiliary_loss,
    collect_auxiliary,
    inject,
    load_checkpoint,
    save_checkpoint,
)
from lerobot.grad_project.training.lora_sp_preflight import fingerprint, sha, write


class SeededFrames(Dataset):
    """Deterministic image augmentation keyed by optimizer step and sample position."""

    def __init__(self, dataset, seed: int, batch_size: int):
        self.dataset, self.seed, self.batch_size = dataset, seed, batch_size

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, request):
        step, position, index = request
        value = self.seed + step * self.batch_size + position
        torch.manual_seed(value)
        np.random.seed(value % 2**32)
        random.seed(value)
        sample = self.dataset[index]
        if int(sample["index"]) != index:
            raise ValueError("Dataset index changed")
        return sample


class FrameBatches(Sampler):
    def __init__(self, eligible, seed: int, steps: int, batch_size: int, start: int = 0):
        self.eligible, self.seed = np.asarray(eligible), seed
        self.steps, self.batch_size, self.start = steps, batch_size, start
        if len(self.eligible) < batch_size or not 0 <= start <= steps:
            raise ValueError("Invalid eligible frames or resume step")

    def __len__(self):
        return self.steps - self.start

    def __iter__(self):
        for step in range(self.start + 1, self.steps + 1):
            indices = np.random.default_rng(self.seed + step).choice(
                self.eligible, self.batch_size, replace=False
            )
            yield [(step, position, int(index)) for position, index in enumerate(indices)]


def microbatch_weights(valid_counts: torch.Tensor, first: int, last: int):
    """Native valid-action FM weighting; sample weighting for the separate router loss."""
    total = valid_counts.sum()
    if not bool(total > 0):
        raise ValueError("No valid actions in batch")
    return valid_counts[first:last] / total, (last - first) / len(valid_counts)


def learning_rate(step: int, steps: int, warmup: int, peak: float, floor: float) -> float:
    if step <= warmup:
        return peak * step / max(1, warmup)
    fraction = min(1.0, (step - warmup) / max(1, steps - warmup))
    return floor + (peak - floor) * (1 + math.cos(math.pi * fraction)) / 2


def data_fingerprint(values):
    digest = hashlib.blake2b(digest_size=16)
    for value in values:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous().view(torch.uint8).numpy()
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def prepare(samples, processor):
    from lerobot.utils.collate import lerobot_collate_fn

    batch = lerobot_collate_fn(samples) if isinstance(samples, list) else dict(samples)
    for key in ("observation.images.top", "observation.images.wrist"):
        if batch[key].dtype == torch.uint8:
            batch[key] = batch[key].float() / 255
    batch = processor(batch)
    return {key: value.cuda() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def slice_batch(batch: dict, first: int, last: int, size: int) -> dict:
    return {
        key: value[first:last]
        if (isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == size)
        or (isinstance(value, list) and len(value) == size)
        else value
        for key, value in batch.items()
    }


def fixed_probes(episodes, excluded: list[int]) -> list[dict]:
    probes = []
    for episode in sorted(excluded):
        row = episodes.loc[episode]
        length = int(row.dataset_to_index - row.dataset_from_index)
        for frame in sorted({int(0.25 * max(0, length - 50)), int(0.75 * max(0, length - 50))}):
            probes.append({"episode": episode, "frame": frame, "index": int(row.dataset_from_index) + frame})
    return probes


def evaluate(policy, processor, dataset, probes: list[dict], out: Path, step: int, micro: int):
    """Two fixed FM draws per recorded probe; episode then task macro average."""
    import pandas as pd

    collect_auxiliary(policy, False)
    policy.eval()
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for first in range(0, len(probes), micro):
            selected = probes[first : first + micro]
            raw = [dataset[p["index"]] for p in selected]
            batch = prepare(raw, processor)
            for sample, probe in zip(raw, selected, strict=True):
                if int(sample["episode_index"]) != probe["episode"]:
                    raise ValueError("Diagnostic episode changed")
            for draw in range(2):
                noises, times = [], []
                for p in selected:
                    generator = torch.Generator().manual_seed(90_000_000 + 2 * p["index"] + draw)
                    noises.append(torch.randn(50, 32, generator=generator))
                    # Native SmolVLA uses a scaled Beta(1.5,1.0) draw.
                    value = torch.rand((), generator=generator).pow(1 / 1.5) * 0.999 + 0.001
                    times.append(value)
                noise, fm_time = torch.stack(noises).cuda(), torch.stack(times).cuda()
                losses, _ = policy(batch, noise=noise, time=fm_time, reduction="none")
                if not bool(torch.isfinite(losses).all()):
                    raise RuntimeError("Nonfinite diagnostic loss")
                for j, probe in enumerate(selected):
                    rows.append(
                        dict(**probe, task=int(batch["task_index"][j]), draw=draw, loss=float(losses[j]))
                    )
    frame = pd.DataFrame(rows)
    directory = out / "diagnostics"
    directory.mkdir(exist_ok=True)
    frame.to_csv(directory / f"step_{step:06d}_probes.csv", index=False)
    means = frame.groupby(["task", "episode"]).loss.mean().groupby("task").mean()
    summary = {
        "step": step,
        "task1_fm": float(means.loc[0]),
        "task2_fm": float(means.loc[1]),
        "probes": len(probes),
        "draws": 2,
        "metric": "6-axis valid-action FM; per-episode then per-task mean",
        "unseen_data": False,
        "physical_success_or_slot_bias": False,
    }
    write(directory / f"step_{step:06d}.json", summary)
    logging.info("Diagnostic step%d: Task1 FM %.6f; Task2 FM %.6f", step, means.loc[0], means.loc[1])
    policy.train()
    return summary


def checkpoint(out, step, policy, optimizer, config, pre, post, loader_generator, manifest_sha):
    folder = out / "checkpoints" / f"{step:06d}"
    pending = folder.with_name(folder.name + ".writing")
    pending.mkdir(parents=True, exist_ok=False)
    save_checkpoint(policy, pending / "pretrained_model", config, pre, post)
    torch.save(
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "loader_rng": loader_generator.get_state(),
            "manifest_sha256": manifest_sha,
        },
        pending / "training_state.pt",
    )
    folder = pending.rename(folder)
    last = out / "checkpoints/last"
    if last.is_symlink():
        last.unlink()
    last.symlink_to(folder.name, target_is_directory=True)
    logging.info("Checkpoint saved: %s", folder)


def run(args):
    import pandas as pd

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig
    from lerobot.utils.collate import lerobot_collate_fn

    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

    plan = json.loads(args.plan.read_text())
    parent, processor_parent, data = Path(plan["parent"]), Path(plan["processor"]), Path(plan["data_root"])
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=bool(args.resume))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger().addHandler(logging.FileHandler(out / "train.log"))
    logging.info("LoRA-SP pilot PID=%d output=%s", os.getpid(), out)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if shutil.disk_usage(out).free < 25 * 1024**3:
        raise RuntimeError("At least25GiB free required")
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    config = LoRASPConfig(rank=128, alpha=256, routing_rule="paper")
    policy = (
        load_checkpoint(args.resume / "pretrained_model", "cuda")
        if args.resume
        else load_policy_preserving_checkpoint_dtype(parent, "cuda").float()
    )
    if args.resume:
        saved = json.loads((args.resume / "pretrained_model/lora_sp.json").read_text())
        if saved["config"] != json.loads(json.dumps(dataclasses.asdict(config))):
            raise ValueError("Resume adapter configuration differs")
        layout = json.loads((out / "module_layout.json").read_text())
    else:
        layout = inject(policy, config)
        write(out / "module_layout.json", layout)
    from lerobot.configs.policies import PreTrainedConfig

    processor_config = PreTrainedConfig.from_pretrained(processor_parent)
    for key in ("input_features", "output_features", "normalization_mapping"):
        setattr(policy.config, key, copy.deepcopy(getattr(processor_config, key)))
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=processor_parent)
    transform_config = ImageTransformsConfig(enable=True, max_num_transforms=3, random_order=False)
    if any("affine" in key.lower() for key in transform_config.tfs):
        raise ValueError("Geometric augmentation is forbidden")
    common = {
        "repo_id": plan["dataset"],
        "root": data,
        "return_uint8": True,
        "video_backend": "torchcodec",
        "delta_timestamps": {"action": [i / 30 for i in range(50)]},
    }
    dataset = LeRobotDataset(**common, image_transforms=ImageTransforms(transform_config))
    diagnostic_dataset = LeRobotDataset(**common)
    if dataset.num_episodes != 865 or len(dataset) != 982236:
        raise ValueError("Original865 dataset identity changed")
    episodes = pd.read_parquet(data / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
    excluded = sorted(plan["excluded_episodes"])
    training = sorted(set(episodes.index) - set(excluded))
    if len(training) != 809 or len(set(excluded)) != 56:
        raise ValueError("Locked episode split differs")
    eligible = np.concatenate(
        [
            np.arange(int(episodes.loc[e].dataset_from_index), int(episodes.loc[e].dataset_to_index))
            for e in training
        ]
    )
    probes = fixed_probes(episodes, excluded)
    manifest_path = out / "experiment_manifest.json"
    parameters = [p for p in policy.parameters() if p.requires_grad]
    current_sources = [Path(__file__), root / "src/lerobot/grad_project/training/lora_sp.py"]
    identity = {
        "parent": str(parent),
        "parent_sha256": sha(parent / "model.safetensors"),
        "data_root": str(data),
        "dataset": plan["dataset"],
        "data_revision": plan["data_revision"],
        "training_episodes": training,
        "excluded_episodes": excluded,
        "eligible_frames": len(eligible),
        "adapter_config": dataclasses.asdict(config),
        "steps": args.steps,
        "schedule_steps": args.schedule_steps,
        "processor": str(processor_parent),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "microbatch": args.microbatch,
        "learning_rate": args.lr,
        "final_lr": args.lr / 10,
        "warmup_steps": args.warmup,
        "weight_decay": 0.01,
        "betas": [0.9, 0.95],
        "grad_clip": 10,
        "auxiliary": "0.01*spectral + 0.001*(balance+z), sample-weighted across microbatches",
        "augmentation": dataclasses.asdict(transform_config),
        "precision": "FP32 weights and AdamW moments; BF16 autocast",
        "sampling": "Uniform eligible frames; independently seeded per step, without replacement within batch",
        "save_steps": sorted(
            {s for s in [1000, 5000, 10000, 20000, 30000, 40000, 50000, args.steps] if s <= args.steps}
        ),
        "probes": probes,
        "source_sha256": {str(p.relative_to(root)): sha(p) for p in current_sources},
        "profile_only": args.profile,
        "processor_files_sha256": {
            p.name: sha(p)
            for p in processor_parent.iterdir()
            if p.is_file() and p.suffix in {".json", ".safetensors"} and p.name != "model.safetensors"
        },
        "baseline": "Frozen575 parent and fixed865 processors; paired fullFT comparison uses the same data/input schedule",
        "pcgrad": False,
        "rwfm": False,
        "later_corrected127_data": False,
        "hil": "Original865 includes50 HIL episodes; no expert-only filtering or reward masking",
        "unseen_validation": False,
        "limitations": [
            "Parent575 may have seen Clean probes;865 normalizer includes reserved episode statistics.",
            "Single-seed continuation pilot; not a LoRA-SP versus ordinary LoRA controlled comparison.",
            "Fixed FM probes are not robot success or FK slot-bias evaluation.",
            "Independent paper-rule port, not reproduction of author results.",
        ],
        "upload": False,
    }
    identity = json.loads(json.dumps(identity))
    if args.resume:
        if json.loads(manifest_path.read_text()) != identity:
            raise ValueError("Resume manifest/recipe/source differs")
    else:
        write(manifest_path, identity)
        source = out / "source"
        source.mkdir()
        for path in current_sources:
            shutil.copy2(path, source / path.name)
        pre.save_pretrained(out / "processors")
        post.save_pretrained(out / "processors")
    manifest_sha = sha(manifest_path)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    generator = torch.Generator().manual_seed(args.seed)
    start = 0
    if args.resume:
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != manifest_sha:
            raise ValueError("Resume state belongs to another manifest")
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        generator.set_state(state["loader_rng"])
    else:
        write(
            out / "status.json",
            {"state": "baseline_diagnostics", "pid": os.getpid(), "step": 0, "total": args.steps},
        )
        evaluate(policy, pre, diagnostic_dataset, probes, out, 0, args.microbatch)
    frozen_before = fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad)
    loader = DataLoader(
        SeededFrames(dataset, args.seed, args.batch_size),
        batch_sampler=FrameBatches(eligible, args.seed, args.steps, args.batch_size, start),
        num_workers=args.workers,
        prefetch_factor=2 if args.workers else None,
        multiprocessing_context="spawn" if args.workers else None,
        pin_memory=True,
        collate_fn=lerobot_collate_fn,
        generator=generator,
    )
    logging.info(
        "Starting%d steps; batch%d/micro%d; trainable%d; train episodes%d",
        args.steps,
        args.batch_size,
        args.microbatch,
        sum(p.numel() for p in parameters),
        len(training),
    )
    fields = [
        "step",
        "fm_loss",
        "aux_loss",
        "task1_fm",
        "task2_fm",
        "n_task1",
        "n_task2",
        "lr",
        "grad_norm",
        "active_rank",
        "retained_score_energy",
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
            batch_hash = data_fingerprint([raw["index"]])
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
            valid = (~batch["action_is_pad"]).sum(1).float()
            tasks = batch["task_index"].flatten()
            if not bool(((tasks == 0) | (tasks == 1)).all()):
                raise ValueError("Unexpected task ID")
            torch.manual_seed(args.seed + 2_000_000 + step)
            torch.cuda.manual_seed_all(args.seed + 2_000_000 + step)
            noise = policy.model.sample_noise((args.batch_size, 50, 32), "cuda")
            fm_time = policy.model.sample_time(args.batch_size, "cuda")
            fm_hash = data_fingerprint([noise, fm_time])
            total_fm, total_aux, rank, retained = 0.0, 0.0, 0.0, 0.0
            task_sums, task_weights = [0.0, 0.0], [0.0, 0.0]
            for first in range(0, args.batch_size, args.microbatch):
                last = min(first + args.microbatch, args.batch_size)
                current = slice_batch(batch, first, last, args.batch_size)
                weights, fraction = microbatch_weights(valid, first, last)
                collect_auxiliary(policy, True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses, _ = policy(
                        current, noise=noise[first:last], time=fm_time[first:last], reduction="none"
                    )
                    fm = (losses * weights).sum()
                    aux, stats = auxiliary_loss(policy)
                    loss = fm + fraction * aux
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                total_fm += float(fm.detach())
                total_aux += fraction * float(aux.detach())
                rank += fraction * stats["active_rank"]
                retained += fraction * stats["retained_score_energy"]
                for task in (0, 1):
                    mask = tasks[first:last] == task
                    task_sums[task] += float((losses.detach()[mask] * valid[first:last][mask]).sum())
                    task_weights[task] += float(valid[first:last][mask].sum())
                collect_auxiliary(policy, False)
                del losses, fm, aux, loss, current
            grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=True))
            lr = learning_rate(step, args.schedule_steps, args.warmup, args.lr, args.lr / 10)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            row = {
                "step": step,
                "batch_fingerprint": batch_hash,
                "input_fingerprint": input_hash,
                "fm_fingerprint": fm_hash,
                "fm_loss": total_fm,
                "aux_loss": total_aux,
                "task1_fm": task_sums[0] / max(1, task_weights[0]),
                "task2_fm": task_sums[1] / max(1, task_weights[1]),
                "n_task1": int((tasks == 0).sum()),
                "n_task2": int((tasks == 1).sum()),
                "lr": lr,
                "grad_norm": grad_norm,
                "active_rank": rank,
                "retained_score_energy": retained,
                "step_seconds": time.monotonic() - tick,
                "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
            }
            writer.writerow(row)
            if step == 1 or step % 10 == 0:
                elapsed = time.monotonic() - began
                mean = elapsed / (step - start)
                write(
                    out / "status.json",
                    dict(
                        state="training",
                        pid=os.getpid(),
                        step=step,
                        total=args.steps,
                        elapsed_seconds=elapsed,
                        mean_step_seconds=mean,
                        remaining_seconds=mean * (args.steps - step),
                        updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        **{k: row[k] for k in ("fm_loss", "aux_loss", "lr", "peak_vram_gib")},
                    ),
                )
                logging.info(
                    "%d/%d FM=%.6f aux=%.6f lr=%.3g %.2fs/update peakVRAM=%.2fGiB",
                    step,
                    args.steps,
                    total_fm,
                    total_aux,
                    lr,
                    mean,
                    row["peak_vram_gib"],
                )
            if not args.profile and step in identity["save_steps"]:
                optimizer.zero_grad(set_to_none=True)
                checkpoint(out, step, policy, optimizer, config, pre, post, generator, manifest_sha)
                evaluate(policy, pre, diagnostic_dataset, probes, out, step, args.microbatch)
            del raw, batch, noise, fm_time
    write(
        out / "memory_profile.json",
        {
            "max_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "max_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "steps_run": args.steps - start,
            "microbatch": args.microbatch,
        },
    )
    if fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad) != frozen_before:
        raise RuntimeError("Frozen base changed")
    if sha(parent / "model.safetensors") != identity["parent_sha256"]:
        raise RuntimeError("Original checkpoint changed")
    write(
        out / "status.json",
        {
            "state": "complete",
            "step": args.steps,
            "total": args.steps,
            "elapsed_seconds": time.monotonic() - began,
        },
    )
    (out / "COMPLETE").write_text("Bounded LoRA-SP pilot completed; no physical test or external upload.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--schedule-steps", type=int, default=150000)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not 1 <= args.steps <= 50000 or not 1 <= args.microbatch <= args.batch_size:
        parser.error("Authorized pilot permits1..50000 steps with positive microbatch <= batch")
    if (
        args.workers < 0
        or not 0 <= args.warmup < args.schedule_steps
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        parser.error("Invalid workers, warmup or learning rate")
    try:
        run(args)
    except BaseException as error:
        if args.output_dir.is_dir():
            write(args.output_dir / "failure.json", {"error": repr(error), "pid": os.getpid()})
        logging.exception("LoRA-SP pilot failed")
        raise


if __name__ == "__main__":
    main()
