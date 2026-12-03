#!/usr/bin/env python3
"""Compare fixed checkpoints on paired, in-sample placement gradient diagnostics.

No optimizer is created and no checkpoint is modified. Repeats are paired
batch/noise draws, not independent training runs or held-out episodes.
"""

import argparse
import csv
import gc
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from analyze_smolvla_gradient_conflict import (
    COLOR_NAMES,
    TASK1_EPISODE_RANGES,
    TASK2_EPISODE_RANGES,
    build_phase_episode_frame_dict,
    compute_gradient_cosine_and_norms,
    extract_parameter_groups,
    load_model_exact_stats,
    prepare_torch_batch,
    resolve_local_path,
    sample_balanced_batch_indices,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def gradient_and_loss(policy, params, raw, processor, noise, times, microbatch, device):
    """Mean per-sample valid-action FM loss and its gradient, accumulated exactly."""
    accum = None
    mean_loss = 0.0
    for start in range(0, len(raw), microbatch):
        stop = min(start + microbatch, len(raw))
        batch = prepare_torch_batch(raw[start:stop], processor, device)
        losses, _ = policy.forward(
            batch, noise=noise[start:stop], time=times[start:stop], reduction="none"
        )
        loss = losses.sum() / len(raw)
        grads = torch.autograd.grad(loss, params)
        mean_loss += loss.detach().item()
        if accum is None:
            accum = [g.detach().clone() for g in grads]
        else:
            for old, new in zip(accum, grads, strict=True):
                old.add_(new.detach())
        del batch, losses, loss, grads
    return tuple(accum), mean_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="LABEL=local_checkpoint")
    parser.add_argument("--task1-dataset", default="eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged")
    parser.add_argument("--task2-dataset", default="eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged")
    parser.add_argument("--colors", nargs="+", choices=COLOR_NAMES, default=COLOR_NAMES)
    parser.add_argument("--phases", nargs="+", choices=["EARLY", "MID", "LATE", "WHOLE"], default=["MID"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.repeats, args.batch_size, args.micro_batch_size, args.threads) < 1:
        parser.error("Repeat, batch and thread counts must be positive.")
    models = [value.split("=", 1) for value in args.model]
    if any(len(value) != 2 for value in models):
        parser.error("Models must use LABEL=local_checkpoint.")
    if len({label for label, _ in models}) != len(models):
        parser.error("Model labels must be unique.")
    for _, checkpoint in models:
        if not (Path(checkpoint) / "model.safetensors").is_file():
            parser.error(f"Missing local weights: {checkpoint}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logger = logging.getLogger("checkpoint-comparison")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    datasets = {}
    pools = {}
    for task, identifier, ranges in [
        ("Task1", args.task1_dataset, TASK1_EPISODE_RANGES),
        ("Task2", args.task2_dataset, TASK2_EPISODE_RANGES),
    ]:
        root = resolve_local_path(identifier)
        datasets[task] = LeRobotDataset(
            identifier, root=root, delta_timestamps={"action": [i / 30 for i in range(50)]},
            return_uint8=True,
        )
        pools[task] = {
            phase: build_phase_episode_frame_dict(
                root / "meta/episodes/chunk-000/file-000.parquet", ranges, phase
            ) for phase in args.phases
        }
    plan = []
    for phase_index, phase in enumerate(args.phases):
        for color_index, color in enumerate(args.colors):
            for comparison_index, (comparison, ta, tb) in enumerate([
                ("cross_task", "Task1", "Task2"),
                ("within_t1", "Task1", "Task1"),
                ("within_t2", "Task2", "Task2"),
            ]):
                for repeat in range(args.repeats):
                    seed = args.seed + phase_index * 100000 + color_index * 10000 + comparison_index * 1000 + repeat
                    rng = np.random.default_rng(seed)
                    ia = sample_balanced_batch_indices(pools[ta][phase][color], args.batch_size, rng)
                    ib = sample_balanced_batch_indices(
                        pools[tb][phase][color], args.batch_size, rng,
                        exclude_indices=set(ia) if ta == tb else None,
                    )
                    plan.append(dict(phase=phase, color=color, comparison=comparison, repeat=repeat,
                                     seed=seed, task_a=ta, task_b=tb, indices_a=ia, indices_b=ib))
    config = vars(args).copy()
    config["output_dir"] = str(args.output_dir)
    manifest = dict(config=config, evaluation_scope="in-sample placement diagnostic", plan=plan)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    fields = ["model", "phase", "color", "comparison", "repeat", "seed", "cosine",
              "negative", "loss_a", "loss_b", "grad_norm_a", "grad_norm_b", "seconds"]
    with (args.output_dir / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        stream.flush()
        for label, checkpoint in models:
            logger.info("Loading %s: %s", label, checkpoint)
            policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()
            params = extract_parameter_groups(policy)["expert_all"]
            if len(params) != 153:
                raise ValueError(f"Expected 153 Action Expert tensors, found {len(params)}")
            # The 865 parent was saved as Full FT. Use the same derivative target
            # for every checkpoint and avoid retaining a backbone backward graph.
            for parameter in policy.parameters():
                parameter.requires_grad_(False)
            for parameter in params:
                parameter.requires_grad_(True)
            processor, _ = make_pre_post_processors(
                policy_cfg=policy.config, dataset_stats=load_model_exact_stats(checkpoint, logger)
            )
            for index, item in enumerate(plan):
                started = time.monotonic()
                raw_a = [datasets[item["task_a"]][i] for i in item["indices_a"]]
                raw_b = [datasets[item["task_b"]][i] for i in item["indices_b"]]
                # Recreate the same CPU tensors for both checkpoints and task batches.
                torch.manual_seed(item["seed"])
                times = torch.distributions.Beta(1.5, 1.0).sample((args.batch_size,)) * 0.999 + 0.001
                noise = torch.randn(args.batch_size, 50, 32)
                times, noise = times.to(device), noise.to(device)
                ga, la = gradient_and_loss(policy, params, raw_a, processor, noise, times, args.micro_batch_size, device)
                gb, lb = gradient_and_loss(policy, params, raw_b, processor, noise, times, args.micro_batch_size, device)
                cosine, na, nb, _ = compute_gradient_cosine_and_norms(ga, gb)
                if not all(np.isfinite(value) for value in [cosine, na, nb, la, lb]):
                    raise ValueError("Non-finite evaluation result")
                row = {key: item[key] for key in ["phase", "color", "comparison", "repeat", "seed"]}
                row.update(model=label, cosine=cosine, negative=int(cosine < 0), loss_a=la,
                           loss_b=lb, grad_norm_a=na, grad_norm_b=nb, seconds=time.monotonic()-started)
                writer.writerow(row)
                stream.flush()
                logger.info("%s %d/%d %s %s %s rep=%d cos=%+.4f loss=%.5f/%.5f %.1fs",
                            label, index+1, len(plan), item["color"], item["phase"], item["comparison"],
                            item["repeat"], cosine, la, lb, row["seconds"])
                del ga, gb, raw_a, raw_b, noise, times
            del policy, params, processor
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    (args.output_dir / "COMPLETE").write_text("No optimizer updates; paired diagnostics completed.\n")


if __name__ == "__main__":
    main()
