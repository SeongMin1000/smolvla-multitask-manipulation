#!/usr/bin/env python3
"""Matched full-FT task-gradient experiment from575, on original865 data.

OFF sums task contributions to the ordinary valid-action mean. GLOBAL applies
two-task symmetric PCGrad to shared gradients, retaining the same contributions
and one AdamW step. This is a new controlled recipe, not historical replay.
"""

import argparse
import collections
import copy
import csv
import hashlib
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from lerobot.grad_project.paths import lerobot_root

ROOT = lerobot_root()
sys.path.insert(0, str(ROOT / "project/scripts/tools"))
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig
from lerobot.utils.collate import lerobot_collate_fn

REPO = "eslab1234/multitask_5blocks_v3_865ep_trimmed_merged"


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def fingerprint(values):
    digest = hashlib.blake2b(digest_size=16)
    for value in values:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous().view(torch.uint8).numpy()
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


class SeededDataset(Dataset):
    """Sample augmentation depends on step/position, never on model RNG."""

    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, request):
        step, position, index = request
        seed = self.seed + step * 16 + position
        torch.manual_seed(seed)
        np.random.seed(seed % 2**32)
        random.seed(seed)
        sample = self.dataset[index]
        assert int(sample["index"]) == index
        return sample


class FixedBatches(Sampler):
    def __init__(self, eligible, seed, steps, start=0):
        self.eligible, self.seed, self.steps, self.start = eligible, seed, steps, start

    def __len__(self):
        return self.steps - self.start

    def __iter__(self):
        for step in range(self.start + 1, self.steps + 1):
            rng = np.random.default_rng(self.seed + step)
            indices = rng.choice(self.eligible, 16, replace=False)
            yield [(step, position, int(index)) for position, index in enumerate(indices)]


def prepare(raw, processor):
    batch = dict(raw)
    for key in ("observation.images.top", "observation.images.wrist"):
        if batch[key].dtype == torch.uint8:
            batch[key] = batch[key].float() / 255
    return processor(batch)


def slice_batch(batch, first, last, batch_size):
    return {
        k: v[first:last]
        if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == batch_size
        else v[first:last]
        if isinstance(v, list) and len(v) == batch_size
        else v
        for k, v in batch.items()
    }


def task_gradients(policy, params, batch, noise, times, micro, check=False, autocast_enabled=True):
    """Both tasks share each forward; valid-action weights preserve mixed loss."""
    count = batch["action"].shape[0]
    valid = (~batch["action_is_pad"]).sum(1).float()
    denominator = valid.sum()
    assert denominator > 0
    accum = [[None] * len(params) for _ in range(2)]
    losses = [0.0, 0.0]
    parity_num = torch.zeros((), device="cuda", dtype=torch.float64)
    parity_den = parity_num.clone()
    parity_max = 0.0
    for first in range(0, count, micro):
        last = min(first + micro, count)
        current = slice_batch(batch, first, last, count)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            per_sample, _ = policy(current, noise=noise[first:last], time=times[first:last], reduction="none")
            weighted = per_sample * valid[first:last] / denominator
            terms = [weighted[current["task_index"].flatten() == task].sum() for task in (0, 1)]
        active = [task for task in (0, 1) if bool((current["task_index"] == task).any())]
        pieces = [None, None]
        for j, task in enumerate(active):
            pieces[task] = torch.autograd.grad(
                terms[task], params, allow_unused=True, retain_graph=check or j < len(active) - 1
            )
            losses[task] += float(terms[task].detach())
        if check:
            reference = torch.autograd.grad(weighted.sum(), params, allow_unused=True)
            for index, ref in enumerate(reference):
                if ref is None:
                    assert all(pieces[t] is None or pieces[t][index] is None for t in active)
                    continue
                summed = torch.zeros_like(ref)
                for task in active:
                    if pieces[task][index] is not None:
                        summed.add_(pieces[task][index])
                diff = (summed - ref).float()
                parity_num += diff.double().square().sum()
                parity_den += ref.double().square().sum()
                parity_max = max(parity_max, float(diff.abs().max()))
            del reference, summed, diff
        for task in active:
            for index, grad in enumerate(pieces[task]):
                if grad is not None:
                    if accum[task][index] is None:
                        accum[task][index] = grad.detach()
                    else:
                        accum[task][index].add_(grad.detach())
        del pieces, terms, weighted, per_sample
    parity = {
        "relative_l2": math.sqrt(float(parity_num) / (float(parity_den) + 1e-30)),
        "max_abs": parity_max,
    }
    if check:
        # BF16 backward accumulation differs slightly when task VJPs are separate.
        assert parity["relative_l2"] < (0.02 if autocast_enabled else 2e-5), parity
    return accum[0], accum[1], losses, parity


def geometry(g1, g2):
    shared = [(a, b) for a, b in zip(g1, g2, strict=True) if a is not None and b is not None]
    if not shared:
        return 0.0, 0.0, 0.0, 0.0
    quantities = torch.stack(
        [torch.stack([(a * b).sum(), a.square().sum(), b.square().sum()]) for a, b in shared]
    ).sum(0)
    dot, n1, n2 = quantities.double().tolist()
    return dot, n1, n2, dot / (math.sqrt(n1 * n2) + 1e-30)


def assign_gradient(params, g1, g2, mode):
    dot, n1, n2, cosine = geometry(g1, g2)
    projected = mode == "GLOBAL" and dot < 0 and n1 > 0 and n2 > 0
    c1, c2 = (dot / n2, dot / n1) if projected else (0.0, 0.0)
    change2, original2 = 0.0, 0.0
    for param, a, b in zip(params, g1, g2, strict=True):
        if a is None or b is None:
            param.grad = a if b is None else b
        else:
            param.grad = a.mul(1 - c2).add_(b, alpha=1 - c1)
            if projected:
                change2 += float((a * c2 + b * c1).square().sum())
                original2 += float((a + b).square().sum())
    return {
        "cosine": cosine,
        "dot": dot,
        "norm_t1": math.sqrt(n1),
        "norm_t2": math.sqrt(n2),
        "projected": int(projected),
        "gradient_relative_change": math.sqrt(change2 / (original2 + 1e-30)),
    }


def save_checkpoint(out, step, policy, optimizer, scheduler, pre, post, args, loader_generator):
    folder = out / "checkpoints" / f"{step:06d}"
    temporary = folder.with_name(folder.name + ".writing")
    model_dir = temporary / "pretrained_model"
    model_dir.mkdir(parents=True, exist_ok=False)
    policy.save_pretrained(model_dir)
    pre.save_pretrained(model_dir)
    post.save_pretrained(model_dir)
    actual = json.loads((out / "actual_training_args.json").read_text())
    write(model_dir / "actual_training_args.json", actual)
    template = json.loads((Path(args.processor_path) / "train_config.json").read_text())
    template.update(
        output_dir=str(out), job_name=out.name, steps=150000, batch_size=16, seed=args.seed, resume=False
    )
    template["policy"].update(
        train_expert_only=False,
        freeze_vision_encoder=False,
        train_state_proj=True,
        pretrained_path=str(args.policy_path),
        push_to_hub=False,
    )
    template["wandb"]["enable"] = False
    template["dataset"].update(root=str(args.data_root), episodes=actual["training_episodes"])
    write(model_dir / "train_config.json", template)
    write(
        model_dir / "train_config_origin.json",
        {
            "note": "Custom task-gradient trainer. actual_training_args.json is authoritative; use this experiment trainer to resume, not ordinary lerobot-train."
        },
    )
    torch.save(
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "loader_rng": loader_generator.get_state(),
        },
        temporary / "training_state.pt",
    )
    temporary.rename(folder)
    last = out / "checkpoints/last"
    if last.is_symlink():
        last.unlink()
    last.symlink_to(folder.name, target_is_directory=True)
    logging.info("Checkpoint saved: %s", folder)
    diagnose(policy, pre, args, out, step)


def diagnose(policy, pre, args, out, step):
    import pandas as pd

    from lerobot.grad_project.training.lora_sp_train import evaluate, fixed_probes

    metadata = pd.read_parquet(args.data_root / "meta/episodes/chunk-000/file-000.parquet").set_index(
        "episode_index"
    )
    excluded = json.loads(args.manifest.read_text())["excluded_episodes"]
    dataset = LeRobotDataset(
        REPO,
        root=args.data_root,
        return_uint8=True,
        video_backend="torchcodec",
        delta_timestamps={"action": [i / 30 for i in range(50)]},
    )
    evaluate(policy, pre, dataset, fixed_probes(metadata, excluded), out, step, args.microbatch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["OFF", "GLOBAL"], required=True)
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--processor-path", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 50000:
        parser.error("Authorized maximum is50000 total steps")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=bool(args.resume))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger().addHandler(logging.FileHandler(out / "train.log"))
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    plan = json.loads(args.manifest.read_text())
    policy = load_policy_preserving_checkpoint_dtype(
        args.resume / "pretrained_model" if args.resume else args.policy_path, "cuda"
    )
    cfg = PreTrainedConfig.from_pretrained(args.processor_path)
    for key in ("input_features", "output_features", "normalization_mapping"):
        setattr(policy.config, key, copy.deepcopy(getattr(cfg, key)))
    assert (
        not policy.config.train_expert_only
        and not policy.config.freeze_vision_encoder
        and policy.config.train_state_proj
    )
    policy.float()
    named = [(name, p) for name, p in policy.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    assert any(".vision_model." in n for n, _ in named)
    assert any(".lm_expert." in n for n, _ in named)
    assert any(".vlm." in n and ".vision_model." not in n for n, _ in named)
    processor, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=args.processor_path)
    # Save exact input/output processing before the first optimizer step.
    processor.save_pretrained(out / "processors")
    post.save_pretrained(out / "processors")
    image_cfg = ImageTransformsConfig(enable=True, max_num_transforms=3, random_order=False)
    assert not any("affine" in key.lower() for key in image_cfg.tfs)
    ds = LeRobotDataset(
        REPO,
        root=args.data_root,
        return_uint8=True,
        video_backend="torchcodec",
        image_transforms=ImageTransforms(image_cfg),
        delta_timestamps={"action": [i / 30 for i in range(50)]},
    )
    assert len(ds) == 982236 and ds.num_episodes == 865
    import pandas as pd

    episodes = pd.read_parquet(args.data_root / "meta/episodes/chunk-000/file-000.parquet")
    excluded = set(plan["excluded_episodes"])
    eligible = np.concatenate(
        [
            np.arange(int(r.dataset_from_index), int(r.dataset_to_index), dtype=np.int64)
            for r in episodes.itertuples()
            if int(r.episode_index) not in excluded
        ]
    )
    training_episodes = sorted(set(range(865)) - excluded)
    write(
        out / "actual_training_args.json",
        dict(
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            dataset=REPO,
            data_revision=plan["data_revision"],
            training_episodes=training_episodes,
            excluded_episodes=sorted(excluded),
            sampling="Uniform original frames without replacement within batch; fixed independent per-step seed",
            batch_size=16,
            learning_rate=1e-5,
            final_lr=1e-6,
            warmup_steps=1500,
            schedule_steps=150000,
            trainable_tensors=len(named),
            trainable_elements=sum(p.numel() for p in params),
            precision="All model weights FP32, AdamW moments FP32; forward/backward BF16 autocast",
            normalizer="Fixed historical865 normalizer; includes statistics of reserved episodes, so validation is not a strict statistics-held-out test",
            task_weighting="Each task contributes its valid-action sum divided by full batch valid-action count",
            note="New matched recipe, not exact historical replay; frozen historical architecture parameters remain frozen.",
            upload=False,
            wandb=False,
        ),
    )
    optimizer = torch.optim.AdamW(
        params, lr=1e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10, foreach=False
    )
    scheduler = CosineDecayWithWarmupSchedulerConfig(
        num_warmup_steps=1500, num_decay_steps=150000, peak_lr=1e-5, decay_lr=1e-6
    ).build(optimizer, num_training_steps=150000)
    generator = torch.Generator().manual_seed(args.seed)
    start = 0
    if args.resume:
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["step"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        generator.set_state(state["loader_rng"])
    loader = DataLoader(
        SeededDataset(ds, args.seed),
        batch_sampler=FixedBatches(eligible, args.seed, args.steps, start),
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        collate_fn=lerobot_collate_fn,
        generator=generator,
        prefetch_factor=2 if args.workers else None,
        pin_memory=False,
    )
    fields = [
        "step",
        "loss_t1_contribution",
        "loss_t2_contribution",
        "loss",
        "n_task1",
        "n_task2",
        "lr",
        "cosine",
        "dot",
        "norm_t1",
        "norm_t2",
        "projected",
        "gradient_relative_change",
        "grad_norm",
        "batch_fingerprint",
        "input_fingerprint",
        "fm_fingerprint",
        "step_seconds",
        "peak_vram_gb",
    ]
    parity_checks = []
    first_probe = None
    started = time.monotonic()
    policy.train()
    with (out / "training_metrics.csv").open("a" if args.resume else "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell() == 0:
            writer.writeheader()
        for step, raw in enumerate(loader, start + 1):
            tick = time.monotonic()
            assert not (set(raw["episode_index"].tolist()) & excluded)
            input_hash = fingerprint(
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
            batch_hash = fingerprint([raw["index"]])
            batch = prepare(raw, processor)
            # Model randomness is also stateless per step and identical across arms.
            torch.manual_seed(args.seed + 2_000_000 + step)
            torch.cuda.manual_seed_all(args.seed + 2_000_000 + step)
            noise = policy.model.sample_noise((16, 50, 32), "cuda")
            times = policy.model.sample_time(16, "cuda")
            fm_hash = fingerprint([noise, times])
            check = args.smoke and step == 1
            g1, g2, losses, parity = task_gradients(
                policy, params, batch, noise, times, args.microbatch, check=check
            )
            if check:
                parity_checks.append(parity)
            info = assign_gradient(params, g1, g2, args.mode)
            del g1, g2
            norm = float(torch.nn.utils.clip_grad_norm_(params, 10.0))
            if not math.isfinite(norm):
                raise RuntimeError("Nonfinite gradient")
            if first_probe is None:
                first_probe = {
                    n: p.detach().cpu().clone()
                    for n, p in named
                    if n.endswith(
                        (
                            "vision_model.encoder.layers.0.self_attn.q_proj.weight",
                            "lm_expert.layers.0.self_attn.q_proj.weight",
                            "action_out_proj.weight",
                        )
                    )
                }
                assert len(first_probe) == 3, len(first_probe)
                write(out / "initial_probe.json", {n: fingerprint([v]) for n, v in first_probe.items()})
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if step == 1:
                assert {
                    v.dtype
                    for s in optimizer.state.values()
                    for k, v in s.items()
                    if k in ["exp_avg", "exp_avg_sq"]
                } == {torch.float32}
                write(
                    out / "precision_contract.json",
                    {
                        "trainable_tensors": len(named),
                        "trainable_elements": sum(p.numel() for p in params),
                        "trainable_dtype": "float32",
                        "optimizer_moments": "float32",
                        "autocast": "bfloat16",
                        "trainable_groups": dict(
                            collections.Counter(
                                "vision"
                                if ".vision_model." in n
                                else "expert"
                                if ".lm_expert." in n
                                else "vlm"
                                if ".vlm." in n
                                else "io"
                                for n, _ in named
                            )
                        ),
                    },
                )
            row = dict(
                step=step,
                loss_t1_contribution=losses[0],
                loss_t2_contribution=losses[1],
                loss=sum(losses),
                n_task1=int((batch["task_index"] == 0).sum()),
                n_task2=int((batch["task_index"] == 1).sum()),
                lr=lr,
                **info,
                grad_norm=norm,
                batch_fingerprint=batch_hash,
                input_fingerprint=input_hash,
                fm_fingerprint=fm_hash,
                step_seconds=time.monotonic() - tick,
                peak_vram_gb=torch.cuda.max_memory_allocated() / 1024**3,
            )
            writer.writerow(row)
            if step % 10 == 0 or step == 1:
                stream.flush()
                status = dict(
                    mode=args.mode,
                    step=step,
                    total=args.steps,
                    elapsed_seconds=time.monotonic() - started,
                    mean_step_seconds=(time.monotonic() - started) / (step - start),
                    updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    **info,
                )
                write(out / "status.json", status)
                logging.info(
                    "%s %d/%d loss=%.6f cos=%+.4f projection=%d lr=%.3g %.2fs VRAM=%.2fGB",
                    args.mode,
                    step,
                    args.steps,
                    sum(losses),
                    info["cosine"],
                    info["projected"],
                    lr,
                    row["step_seconds"],
                    row["peak_vram_gb"],
                )
            if not args.profile and (
                (not args.smoke and step in [1000, 5000, 10000, 20000, 30000, 40000, 50000])
                or step == args.steps
            ):
                save_checkpoint(out, step, policy, optimizer, scheduler, processor, post, args, generator)
            del batch, raw, noise, times
    if args.smoke:
        assert parity_checks
        write(
            out / "off_equivalence.json",
            {
                "method": "Task contributions versus ordinary mixed valid-action mean on the same forward graphs",
                "bf16_backward_tolerance_relative_l2": 0.02,
                "checks": parity_checks,
            },
        )
        changed = {
            n: float((dict(named)[n].detach().cpu() - old).abs().max()) for n, old in first_probe.items()
        }
        assert all(value > 0 for value in changed.values()), changed
        write(out / "updated_parameter_probes.json", changed)
    write(out / "final_parameter_probe.json", {n: fingerprint([dict(named)[n]]) for n in first_probe})
    write(
        out / "memory_profile.json",
        {
            "max_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "max_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "steps_run": args.steps - start,
            "microbatch": args.microbatch,
        },
    )
    (out / "COMPLETE").write_text(f"{args.mode} completed {args.steps} steps; no external upload.\n")
    write(
        out / "status.json",
        {
            "mode": args.mode,
            "step": args.steps,
            "total": args.steps,
            "state": "complete",
            "elapsed_seconds": time.monotonic() - started,
        },
    )


if __name__ == "__main__":
    main()
